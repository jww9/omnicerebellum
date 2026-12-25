"""Disjoint calibration split, Platt outcome calibration + clean-anchored sharpening, R4 sampling, and 7-D token MIL."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from src.coordination.reliability import (
    DescriptorStandardizer,
    NON_TUNABLE_NUMERICAL_SAFETY_EPS,
    compute_outcome_contrastive_reliability_target,
    extract_2d_token_reliability_descriptors,
    extract_aligned_patch_physics_descriptors,
    populate_peer_agreement_features,
    validate_token_grid_thw,
)
from src.extensions.dormancy import DormantShellRouter, compute_fault_safe_utility

RGB_KEYS = ("rgb_clean", "rgb_dark", "rgb_glare", "rgb_local_glare")
AUX_KEYS = ("aux_clean", "aux_raw_fault", "aux_fault")
CONCORDANT_REGIME_NAMES = (
    "clean_concordant",
    "dark_low_light_rgb",
    "whiteout_glare_fog_rgb",
    "local_glare_rgb",
)
REGIME_NAMES = (
    *CONCORDANT_REGIME_NAMES,
    "raw_sensor_fault_aux",
    "aux_sensor_fault_shuffle",
    "cross_modal_conflict",
)


def _avail_keys(record: dict, candidates: tuple[str, ...]) -> tuple[str, ...]:
    found = tuple(k for k in candidates if k in record)
    if not found:
        raise ValueError(f"Record missing all expected keys from {candidates}")
    return found


def descriptor(bundle, peer, extra_peers=(), *, eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS):
    return populate_peer_agreement_features(
        bundle["desc"], bundle["summary"], [peer["summary"], *extra_peers], eps=eps
    )


def effective_token_descriptors(
    bundle: dict,
    *,
    modality: str,
    use_patch_physics: bool,
    base_dim: int,
    phys_dim: int,
) -> np.ndarray:
    """
    Return modality-explicit 4-D post-ViT token descriptors or 7-D (4-D post-ViT + 3-D pre-ViT physics) descriptors.
    Fail-closed on unknown modality, missing/misaligned `token_grid_thw`, wrong descriptor dimensionality,
    non-finite values, or missing `patch_phys_desc` when `use_patch_physics=True`.
    When `use_patch_physics=False`, `patch_phys_desc` is NEVER read even if cached.
    """
    if modality not in ("rgb", "aux", "depth", "thermal"):
        raise ValueError(f"Unsupported token descriptor modality {modality!r}")
    if "token_desc" not in bundle or "token_grid_thw" not in bundle:
        raise ValueError(f"Bundle for modality {modality!r} missing required token_desc or token_grid_thw")
    base = np.asarray(bundle["token_desc"], dtype=np.float32)
    if base.ndim != 2 or base.shape[1] != int(base_dim) or not np.isfinite(base).all():
        raise ValueError(
            f"Invalid post-ViT token_desc shape={base.shape} for modality {modality!r} (expected [N, {base_dim}])"
        )
    validate_token_grid_thw(base.shape[0], bundle["token_grid_thw"])
    if not use_patch_physics:
        return base
    if "patch_phys_desc" not in bundle:
        raise ValueError(
            f"use_patch_physics=True on modality {modality!r} requires 'patch_phys_desc' in visual bundle (fail-closed)"
        )
    phys = np.asarray(bundle["patch_phys_desc"], dtype=np.float32)
    if (
        phys.ndim != 2
        or phys.shape != (base.shape[0], int(phys_dim))
        or not np.isfinite(phys).all()
    ):
        raise ValueError(
            f"patch_phys_desc shape {phys.shape} mismatches expected {(base.shape[0], int(phys_dim))} on {modality!r}"
        )
    return np.concatenate([base, phys], axis=-1)


def _row_group_tokens(row: dict) -> set[str]:
    sid = str(row["sample_id"])
    tokens: set[str] = set()
    gid = row.get("group_id")
    if gid is not None and str(gid):
        tokens.add(f"gid:{gid}")
    gdict = row.get("group_ids")
    if isinstance(gdict, dict):
        for k, v in sorted(gdict.items()):
            if v is not None and str(v):
                tokens.add(f"gkv:{k}:{v}")
    if not tokens:
        tokens.add(f"sid:{sid}")
    return tokens


def _partition_connected_groups(ordered_rows: list[dict]) -> list[list[dict]]:
    """Group canonical rows into connected scene/acquisition components across `group_id` and `group_ids`."""
    n = len(ordered_rows)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for idx, row in enumerate(ordered_rows):
        for tok in sorted(_row_group_tokens(row)):
            prev = owner.get(tok)
            if prev is None:
                owner[tok] = idx
            else:
                r_a, r_b = find(prev), find(idx)
                if r_a != r_b:
                    if r_a < r_b:
                        parent[r_b] = r_a
                    else:
                        parent[r_a] = r_b

    buckets: dict[int, list[dict]] = {}
    for idx, row in enumerate(ordered_rows):
        buckets.setdefault(find(idx), []).append(row)
    return [buckets[k] for k in sorted(buckets, key=lambda r_idx: str(buckets[r_idx][0]["sample_id"]))]


DEFAULT_MIN_MANDATORY_GROUP_DISJOINT_SAMPLES: int = 16


def split_stage_train_and_calibration(
    canonical_rows: list,
    *,
    enabled: bool,
    split_fraction: float,
    min_samples: int,
    seed: int,
    stage: int,
    require_group_disjoint: bool = False,
    min_mandatory_group_samples: int = DEFAULT_MIN_MANDATORY_GROUP_DISJOINT_SAMPLES,
) -> tuple[list, list, bool]:
    """
    Deterministic, loader-order-invariant, scene/group-disjoint partition of a stage's training split
    into `(adapt_rows, calib_rows)` when `enabled=True` (zero test leakage, zero sample overlap, and
    mandatory connected-group disjointness whenever `n_total >= min_mandatory_group_samples` or `require_group_disjoint=True`).
    """
    ordered = sorted(canonical_rows, key=lambda r: str(r["sample_id"]))
    if not enabled:
        return ordered, ordered, False
    min_s = max(2, int(min_samples))
    n_total = len(ordered)
    if n_total < 2 * min_s:
        raise ValueError(
            f"Disjoint adaptation/calibration split requires at least {2 * min_s} stage training samples, got {n_total}"
        )
    eff_require_group = bool(require_group_disjoint or n_total >= int(min_mandatory_group_samples))
    target_cal = min(max(min_s, int(round(n_total * float(split_fraction)))), n_total - min_s)
    groups = _partition_connected_groups(ordered)
    g_idxs = list(range(len(groups)))
    random.Random(f"{seed}:stage_calib_split:{stage}").shuffle(g_idxs)

    cal_group_set: set[int] = set()
    cal_count = 0
    for g_idx in g_idxs:
        g_len = len(groups[g_idx])
        if cal_count >= target_cal:
            break
        if n_total - (cal_count + g_len) >= min_s:
            cal_group_set.add(g_idx)
            cal_count += g_len

    if len(groups) >= 2 and cal_count >= min_s and (n_total - cal_count) >= min_s:
        adapt_rows = [r for gi, g in enumerate(groups) if gi not in cal_group_set for r in g]
        calib_rows = [r for gi, g in enumerate(groups) if gi in cal_group_set for r in g]
        adapt_rows.sort(key=lambda r: str(r["sample_id"]))
        calib_rows.sort(key=lambda r: str(r["sample_id"]))
        adapt_gtoks = {tok for r in adapt_rows for tok in _row_group_tokens(r)}
        calib_gtoks = {tok for r in calib_rows for tok in _row_group_tokens(r)}
        if not adapt_gtoks.isdisjoint(calib_gtoks):
            raise RuntimeError("Invalid adaptation/calibration partition: group overlap detected")
    else:
        if eff_require_group:
            raise ValueError(
                f"Scene/group-disjoint adaptation/calibration split failed: connected group sizes "
                f"{[len(g) for g in groups]} cannot satisfy min_samples={min_s} (n_total={n_total})"
            )
        idxs = list(range(n_total))
        random.Random(f"{seed}:stage_calib_split_row:{stage}").shuffle(idxs)
        cal_set = set(idxs[:target_cal])
        adapt_rows = [ordered[i] for i in range(n_total) if i not in cal_set]
        calib_rows = [ordered[i] for i in range(n_total) if i in cal_set]

    adapt_ids = {str(r["sample_id"]) for r in adapt_rows}
    calib_ids = {str(r["sample_id"]) for r in calib_rows}
    if not adapt_ids.isdisjoint(calib_ids) or len(adapt_rows) < min_s or len(calib_rows) < min_s:
        raise RuntimeError("Invalid adaptation/calibration partition: sample overlap or size underflow")
    return adapt_rows, calib_rows, True


def split_stage_train_calibration_and_eval(
    canonical_rows: list,
    *,
    enabled: bool,
    split_fraction: float,
    eval_split_fraction: float,
    min_samples: int,
    seed: int,
    stage: int,
    require_group_disjoint: bool = False,
    min_mandatory_group_samples: int = DEFAULT_MIN_MANDATORY_GROUP_DISJOINT_SAMPLES,
) -> tuple[list, list, list, bool]:
    """
    3-way connected-group-disjoint partition `(adapt_rows, calib_fit_rows, calib_eval_rows, is_disjoint)`.
    When `eval_split_fraction <= 0.0` (2B protocol), delegates directly to `split_stage_train_and_calibration`
    and returns `(adapt_rows, calib_rows, [], is_disjoint)` with 100% backward-identical assignment.
    When `eval_split_fraction > 0.0` (OctoSense protocol), partitions the `split_fraction` calibration pool along
    connected recording-bag boundaries into strictly disjoint `calib_fit_rows` (used to fit Platt/sharpening/wake)
    and `calib_eval_rows`.
    """
    efrac = float(eval_split_fraction)
    if not enabled or efrac <= 0.0:
        adapt_r, calib_r, disj = split_stage_train_and_calibration(
            canonical_rows,
            enabled=enabled,
            split_fraction=split_fraction,
            min_samples=min_samples,
            seed=seed,
            stage=stage,
            require_group_disjoint=require_group_disjoint,
            min_mandatory_group_samples=min_mandatory_group_samples,
        )
        return adapt_r, calib_r, [], disj

    sfrac = float(split_fraction)
    if not (0.0 < efrac < sfrac <= 0.5):
        raise ValueError(f"Expected 0 < eval_split_fraction ({efrac}) < split_fraction ({sfrac}) <= 0.5")
    ordered = sorted(canonical_rows, key=lambda r: str(r["sample_id"]))
    min_s = max(2, int(min_samples))
    n_total = len(ordered)
    if n_total < 3 * min_s:
        raise ValueError(
            f"3-way disjoint adapt/calib_fit/calib_eval split requires >= {3 * min_s} stage samples, got {n_total}"
        )
    eff_require_group = bool(require_group_disjoint or n_total >= int(min_mandatory_group_samples))
    fit_frac = sfrac - efrac
    target_fit = max(min_s, int(round(n_total * fit_frac)))
    target_eval = max(min_s, int(round(n_total * efrac)))
    groups = _partition_connected_groups(ordered)
    g_idxs = list(range(len(groups)))
    random.Random(f"{seed}:stage_calib_split_3way:{stage}").shuffle(g_idxs)

    fit_g: set[int] = set()
    eval_g: set[int] = set()
    fit_cnt = 0
    eval_cnt = 0
    for g_idx in g_idxs:
        g_len = len(groups[g_idx])
        rem_after = n_total - (fit_cnt + eval_cnt + g_len)
        if fit_cnt < target_fit and rem_after >= (min_s + max(0, min_s - eval_cnt)):
            fit_g.add(g_idx)
            fit_cnt += g_len
        elif eval_cnt < target_eval and rem_after >= (min_s + max(0, min_s - fit_cnt)):
            eval_g.add(g_idx)
            eval_cnt += g_len

    if len(groups) >= 3 and fit_cnt >= min_s and eval_cnt >= min_s and (n_total - fit_cnt - eval_cnt) >= min_s:
        adapt_rows = sorted([r for gi, g in enumerate(groups) if gi not in fit_g and gi not in eval_g for r in g], key=lambda r: str(r["sample_id"]))
        fit_rows = sorted([r for gi, g in enumerate(groups) if gi in fit_g for r in g], key=lambda r: str(r["sample_id"]))
        eval_rows = sorted([r for gi, g in enumerate(groups) if gi in eval_g for r in g], key=lambda r: str(r["sample_id"]))
        ga = {tok for r in adapt_rows for tok in _row_group_tokens(r)}
        gf = {tok for r in fit_rows for tok in _row_group_tokens(r)}
        ge = {tok for r in eval_rows for tok in _row_group_tokens(r)}
        if not (ga.isdisjoint(gf) and ga.isdisjoint(ge) and gf.isdisjoint(ge)):
            raise RuntimeError("Invalid 3-way adaptation/calib_fit/calib_eval partition: group overlap detected")
    else:
        if eff_require_group:
            raise ValueError(
                f"Scene/group-disjoint 3-way split failed: group sizes {[len(g) for g in groups]} "
                f"cannot satisfy min_samples={min_s} across adapt/calib_fit/calib_eval (n_total={n_total})"
            )
        idxs = list(range(n_total))
        random.Random(f"{seed}:stage_calib_split_3way_row:{stage}").shuffle(idxs)
        n_fit = min(target_fit, n_total - 2 * min_s)
        n_ev = min(target_eval, n_total - n_fit - min_s)
        fit_set = set(idxs[:n_fit])
        eval_set = set(idxs[n_fit:n_fit + n_ev])
        adapt_rows = [ordered[i] for i in range(n_total) if i not in fit_set and i not in eval_set]
        fit_rows = [ordered[i] for i in range(n_total) if i in fit_set]
        eval_rows = [ordered[i] for i in range(n_total) if i in eval_set]

    ia = {str(r["sample_id"]) for r in adapt_rows}
    if_ = {str(r["sample_id"]) for r in fit_rows}
    ie = {str(r["sample_id"]) for r in eval_rows}
    if (not (ia.isdisjoint(if_) and ia.isdisjoint(ie) and if_.isdisjoint(ie))
            or min(len(adapt_rows), len(fit_rows), len(eval_rows)) < min_s):
        raise RuntimeError("Invalid 3-way partition: sample overlap or size underflow")
    return adapt_rows, fit_rows, eval_rows, True


def compute_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    n_bins: int,
    eps: float,
) -> dict[str, float]:
    """Compute proper scoring & calibration diagnostics (`ECE`, `Brier`, `NLL`) on soft/binary outcome targets."""
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    y = np.clip(np.asarray(targets, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if p.size == 0 or p.size != y.size:
        raise ValueError("Mismatched or empty calibration arrays")
    brier = float(np.mean(np.square(p - y)))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    for b_idx in range(len(edges) - 1):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        if b_idx == len(edges) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / p.size) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return {
        "ece": round(float(ece), 6),
        "brier": round(brier, 6),
        "nll": round(nll, 6),
    }


def _logit_np(p: np.ndarray | float, eps: float) -> np.ndarray | float:
    c = np.clip(p, eps, 1.0 - eps)
    return np.log(c / (1.0 - c))


def _theoretical_routed_bounds(
    *,
    clean_anchor: float,
    max_logit_shift: float,
    min_precision_eps: float,
    numerical_eps: float,
    sharpen_enabled: bool,
) -> tuple[float, float]:
    if not sharpen_enabled:
        return float(min_precision_eps), 1.0
    anc_c = min(1.0 - numerical_eps, max(numerical_eps, float(clean_anchor)))
    anc_logit = math.log(anc_c / (1.0 - anc_c))
    lo = max(float(min_precision_eps), 1.0 / (1.0 + math.exp(-(anc_logit - float(max_logit_shift)))))
    hi = min(1.0, 1.0 / (1.0 + math.exp(-(anc_logit + float(max_logit_shift)))))
    return float(lo), float(hi)


@dataclass
class PlattOutcomeCalibrator:
    """
    Monotone order-preserving Platt outcome calibrator + optional clean-anchored bounded log-odds routing sharpening:
      1. `q(s) = sigmoid(slope * logit(clip(s, eps, 1-eps)) + intercept)` with `slope in [min_slope, max_slope] > 0`
         fitted strictly on `calib_rows` (stream-level BCE for scalar heads; token-level bag-mean BCE for token heads).
      2. When `sharpen_enabled=True` (intrinsic & token heads only; disabled on `peer_head`):
         `delta = clip(sharpen_alpha * (logit(q) - logit(clean_ref_q)), -max_logit_shift, +max_logit_shift)`
         `p_route = clamp(sigmoid(logit(clean_anchor) + delta), min_precision_eps, 1.0)`
         Theoretical envelope for `clean_anchor=0.88, max_logit_shift=4.5` is `[0.075327, 0.998487]`.
    """

    active: bool
    slope: float
    intercept: float
    sharpen_enabled: bool
    sharpen_alpha: float
    clean_ref_q: float
    clean_anchor: float
    max_logit_shift: float
    min_precision_eps: float
    numerical_eps: float
    theoretical_routed_bounds: tuple[float, float]
    report: dict = field(default_factory=dict)

    @classmethod
    def identity(cls, *, min_precision_eps: float, numerical_eps: float) -> "PlattOutcomeCalibrator":
        min_eps = float(min_precision_eps)
        eps = float(numerical_eps)
        return cls(
            active=False,
            slope=1.0,
            intercept=0.0,
            sharpen_enabled=False,
            sharpen_alpha=1.0,
            clean_ref_q=1.0 - eps,
            clean_anchor=1.0 - eps,
            max_logit_shift=0.0,
            min_precision_eps=min_eps,
            numerical_eps=eps,
            theoretical_routed_bounds=(min_eps, 1.0),
            report={"active": False, "sharpen_enabled": False},
        )

    @classmethod
    def fit(
        cls,
        raw_scores: np.ndarray,
        targets: np.ndarray,
        *,
        clean_raw_scores: np.ndarray | None,
        cal_cfg: dict,
        min_precision_eps: float,
        numerical_eps: float,
        fit_platt: bool,
        sharpen_enabled: bool,
        anchor_mode: str = "fixed_clean_anchor",
        calibration_scope: str = "in_sample_calib_split_fit_diagnostic",
        layer_gamma: float = 1.0,
        score_semantics: str = "outcome_proxy_routing_score",
        input_descriptor_dim: int | None = None,
    ) -> "PlattOutcomeCalibrator":
        if anchor_mode not in ("fixed_clean_anchor", "self_clean_ref"):
            raise ValueError(f"Unsupported calibration anchor_mode: {anchor_mode!r}")
        eps = float(numerical_eps)
        min_eps = float(min_precision_eps)
        s_np = np.clip(np.asarray(raw_scores, dtype=np.float32).reshape(-1), eps, 1.0 - eps)
        y_np = np.clip(np.asarray(targets, dtype=np.float32).reshape(-1), 0.0, 1.0)
        if s_np.size < 2 or s_np.size != y_np.size:
            raise ValueError("Need at least 2 paired calibration scores and targets")
        ece_bins = int(cal_cfg["ece_bins"])
        before_metrics = compute_calibration_metrics(s_np, y_np, n_bins=ece_bins, eps=eps)

        slope_val = 1.0
        intercept_val = 0.0
        if fit_platt:
            min_sl = float(cal_cfg["platt_min_slope"])
            max_sl = float(cal_cfg["platt_max_slope"])
            init_frac = min(1.0 - 1e-4, max(1e-4, (1.0 - min_sl) / max(eps, max_sl - min_sl)))
            theta = torch.tensor(math.log(init_frac / (1.0 - init_frac)), dtype=torch.float32, requires_grad=True)
            bias = torch.zeros((), dtype=torch.float32, requires_grad=True)
            logit_t = torch.from_numpy(_logit_np(s_np, eps).astype(np.float32))
            target_t = torch.from_numpy(y_np)
            l2_reg = float(cal_cfg["platt_l2_reg"])
            opt = torch.optim.Adam([theta, bias], lr=float(cal_cfg["platt_lr"]))
            for _ in range(int(cal_cfg["platt_steps"])):
                opt.zero_grad()
                sl = min_sl + (max_sl - min_sl) * torch.sigmoid(theta)
                logits = sl * logit_t + bias
                bce = F.binary_cross_entropy_with_logits(logits, target_t)
                reg = l2_reg * ((sl - 1.0).square() + bias.square())
                (bce + reg).backward()
                opt.step()
            with torch.no_grad():
                slope_val = float((min_sl + (max_sl - min_sl) * torch.sigmoid(theta)).item())
                intercept_val = float(bias.item())

        q_np = 1.0 / (1.0 + np.exp(-np.clip(slope_val * _logit_np(s_np, eps) + intercept_val, -30.0, 30.0)))
        platt_metrics = compute_calibration_metrics(q_np, y_np, n_bins=ece_bins, eps=eps)

        has_clean_ref = clean_raw_scores is not None and np.asarray(clean_raw_scores).size > 0
        if has_clean_ref:
            c_raw = np.clip(np.asarray(clean_raw_scores, dtype=np.float32).reshape(-1), eps, 1.0 - eps)
            c_q = 1.0 / (1.0 + np.exp(-np.clip(slope_val * _logit_np(c_raw, eps) + intercept_val, -30.0, 30.0)))
            clean_ref_q = float(np.clip(np.median(c_q), eps, 1.0 - eps))
        else:
            clean_ref_q = float(cal_cfg["clean_anchor"])

        if not sharpen_enabled:
            eff_clean_anchor = float(cal_cfg["clean_anchor"])
            anchor_source = "unsharpened_platt_only"
        elif anchor_mode == "self_clean_ref" and has_clean_ref:
            eff_clean_anchor = clean_ref_q
            anchor_source = "self_clean_ref_median"
        else:
            eff_clean_anchor = float(cal_cfg["clean_anchor"])
            anchor_source = "configured_fixed_clean_anchor"

        bounds = _theoretical_routed_bounds(
            clean_anchor=eff_clean_anchor,
            max_logit_shift=float(cal_cfg["max_logit_shift"]),
            min_precision_eps=min_eps,
            numerical_eps=eps,
            sharpen_enabled=bool(sharpen_enabled),
        )
        inst = cls(
            active=bool(fit_platt or sharpen_enabled),
            slope=slope_val,
            intercept=intercept_val,
            sharpen_enabled=bool(sharpen_enabled),
            sharpen_alpha=float(cal_cfg["sharpen_alpha"]),
            clean_ref_q=clean_ref_q,
            clean_anchor=eff_clean_anchor,
            max_logit_shift=float(cal_cfg["max_logit_shift"]),
            min_precision_eps=min_eps,
            numerical_eps=eps,
            theoretical_routed_bounds=bounds,
        )
        with torch.no_grad():
            routed_np = inst.apply_torch(torch.from_numpy(s_np)).numpy()
        routed_metrics = compute_calibration_metrics(routed_np, y_np, n_bins=ece_bins, eps=eps)
        r_q05 = float(np.quantile(routed_np, 0.05))
        r_q95 = float(np.quantile(routed_np, 0.95))
        sdpa_span = float(layer_gamma) * math.log(max(min_eps, r_q95) / max(min_eps, r_q05))
        inst.report = {
            "active": inst.active,
            "granularity": "stream_scalar",
            "score_semantics": score_semantics,
            "calibration_scope": calibration_scope,
            "routed_metrics_semantics": "routing_strength_diagnostic_not_probability_calibrated",
            "input_descriptor_dim": int(input_descriptor_dim) if input_descriptor_dim is not None else None,
            "n_calib_points": int(s_np.size),
            "fit_platt": bool(fit_platt),
            "sharpen_enabled": bool(sharpen_enabled),
            "anchor_mode": anchor_mode if sharpen_enabled else "none",
            "clean_anchor_source": anchor_source,
            "effective_clean_anchor": round(eff_clean_anchor, 6),
            "slope": round(slope_val, 6),
            "intercept": round(intercept_val, 6),
            "clean_ref_q": round(clean_ref_q, 6),
            "theoretical_routed_bounds": [round(bounds[0], 6), round(bounds[1], 6)],
            "raw_q05_q95": [round(float(np.quantile(s_np, 0.05)), 6), round(float(np.quantile(s_np, 0.95)), 6)],
            "platt_q05_q95": [round(float(np.quantile(q_np, 0.05)), 6), round(float(np.quantile(q_np, 0.95)), 6)],
            "routed_q05_q95": [round(r_q05, 6), round(r_q95, 6)],
            "sdpa_log_bias_q05_q95_span_nats": round(sdpa_span, 6),
            "raw_before": before_metrics,
            "platt_after": platt_metrics,
            "routed_after": routed_metrics,
            "before": before_metrics,
            "after": platt_metrics,
        }
        return inst

    @classmethod
    def fit_token_bags(
        cls,
        raw_token_bags: list[np.ndarray],
        bag_targets: np.ndarray,
        *,
        clean_raw_token_bags: list[np.ndarray] | None,
        cal_cfg: dict,
        min_precision_eps: float,
        numerical_eps: float,
        fit_platt: bool,
        sharpen_enabled: bool,
        anchor_mode: str = "fixed_clean_anchor",
        calibration_scope: str = "in_sample_calib_split_fit_diagnostic",
        layer_gamma: float = 1.0,
        input_descriptor_dim: int | None = None,
    ) -> "PlattOutcomeCalibrator":
        """
        Bag-consistent token-granularity Platt fitting:
        Evaluates `q(s_{b,i}) = sigmoid(a * logit(s_{b,i}) + b)` on EACH individual token `i` first
        and minimizes BCE of the bag mean `mean_i q(s_{b,i})` against `y_b`, eliminating the Jensen gap
        `g(mean(s_i)) != mean(g(s_i))` between fitting and per-token inference / `q25` routing.
        """
        if anchor_mode not in ("fixed_clean_anchor", "self_clean_ref"):
            raise ValueError(f"Unsupported calibration anchor_mode: {anchor_mode!r}")
        eps = float(numerical_eps)
        min_eps = float(min_precision_eps)
        y_np = np.clip(np.asarray(bag_targets, dtype=np.float32).reshape(-1), 0.0, 1.0)
        if len(raw_token_bags) < 2 or len(raw_token_bags) != y_np.size:
            raise ValueError("Need at least 2 paired calibration token bags and bag targets")
        clipped_bags = [np.clip(np.asarray(b, dtype=np.float32).reshape(-1), eps, 1.0 - eps) for b in raw_token_bags]
        if any(b.size < 1 for b in clipped_bags):
            raise ValueError("Empty token bag in calibration split")
        lengths = [int(b.size) for b in clipped_bags]
        all_raw = np.concatenate(clipped_bags, axis=0)
        raw_bag_means = np.asarray([float(np.mean(b)) for b in clipped_bags], dtype=np.float32)

        ece_bins = int(cal_cfg["ece_bins"])
        before_metrics = compute_calibration_metrics(raw_bag_means, y_np, n_bins=ece_bins, eps=eps)

        slope_val = 1.0
        intercept_val = 0.0
        if fit_platt:
            min_sl = float(cal_cfg["platt_min_slope"])
            max_sl = float(cal_cfg["platt_max_slope"])
            init_frac = min(1.0 - 1e-4, max(1e-4, (1.0 - min_sl) / max(eps, max_sl - min_sl)))
            theta = torch.tensor(math.log(init_frac / (1.0 - init_frac)), dtype=torch.float32, requires_grad=True)
            bias = torch.zeros((), dtype=torch.float32, requires_grad=True)
            logit_all_t = torch.from_numpy(_logit_np(all_raw, eps).astype(np.float32))
            target_t = torch.from_numpy(y_np)
            l2_reg = float(cal_cfg["platt_l2_reg"])
            opt = torch.optim.Adam([theta, bias], lr=float(cal_cfg["platt_lr"]))
            for _ in range(int(cal_cfg["platt_steps"])):
                opt.zero_grad()
                sl = min_sl + (max_sl - min_sl) * torch.sigmoid(theta)
                q_tok = torch.sigmoid(sl * logit_all_t + bias)
                q_splits = torch.split(q_tok, lengths)
                q_bag_means = torch.clamp(torch.stack([seg.mean() for seg in q_splits]), min=eps, max=1.0 - eps)
                bce = F.binary_cross_entropy(q_bag_means, target_t)
                reg = l2_reg * ((sl - 1.0).square() + bias.square())
                (bce + reg).backward()
                opt.step()
            with torch.no_grad():
                slope_val = float((min_sl + (max_sl - min_sl) * torch.sigmoid(theta)).item())
                intercept_val = float(bias.item())

        q_all = 1.0 / (1.0 + np.exp(-np.clip(slope_val * _logit_np(all_raw, eps) + intercept_val, -30.0, 30.0)))
        offsets = np.cumsum([0, *lengths])
        q_bag_means_np = np.asarray(
            [float(np.mean(q_all[offsets[i] : offsets[i + 1]])) for i in range(len(lengths))],
            dtype=np.float32,
        )
        platt_metrics = compute_calibration_metrics(q_bag_means_np, y_np, n_bins=ece_bins, eps=eps)

        has_clean_tok_ref = bool(clean_raw_token_bags)
        if has_clean_tok_ref:
            c_all = np.clip(
                np.concatenate([np.asarray(b, dtype=np.float32).reshape(-1) for b in clean_raw_token_bags], axis=0),
                eps,
                1.0 - eps,
            )
            c_q = 1.0 / (1.0 + np.exp(-np.clip(slope_val * _logit_np(c_all, eps) + intercept_val, -30.0, 30.0)))
            clean_ref_q = float(np.clip(np.median(c_q), eps, 1.0 - eps))
        else:
            clean_ref_q = float(cal_cfg["clean_anchor"])

        if not sharpen_enabled:
            eff_clean_anchor = float(cal_cfg["clean_anchor"])
            anchor_source = "unsharpened_platt_only"
        elif anchor_mode == "self_clean_ref" and has_clean_tok_ref:
            eff_clean_anchor = clean_ref_q
            anchor_source = "self_clean_ref_median"
        else:
            eff_clean_anchor = float(cal_cfg["clean_anchor"])
            anchor_source = "configured_fixed_clean_anchor"

        bounds = _theoretical_routed_bounds(
            clean_anchor=eff_clean_anchor,
            max_logit_shift=float(cal_cfg["max_logit_shift"]),
            min_precision_eps=min_eps,
            numerical_eps=eps,
            sharpen_enabled=bool(sharpen_enabled),
        )
        inst = cls(
            active=bool(fit_platt or sharpen_enabled),
            slope=slope_val,
            intercept=intercept_val,
            sharpen_enabled=bool(sharpen_enabled),
            sharpen_alpha=float(cal_cfg["sharpen_alpha"]),
            clean_ref_q=clean_ref_q,
            clean_anchor=eff_clean_anchor,
            max_logit_shift=float(cal_cfg["max_logit_shift"]),
            min_precision_eps=min_eps,
            numerical_eps=eps,
            theoretical_routed_bounds=bounds,
        )
        with torch.no_grad():
            routed_all = inst.apply_torch(torch.from_numpy(all_raw)).numpy()
        routed_bag_means_np = np.asarray(
            [float(np.mean(routed_all[offsets[i] : offsets[i + 1]])) for i in range(len(lengths))],
            dtype=np.float32,
        )
        routed_metrics = compute_calibration_metrics(routed_bag_means_np, y_np, n_bins=ece_bins, eps=eps)
        r_q05 = float(np.quantile(routed_all, 0.05))
        r_q95 = float(np.quantile(routed_all, 0.95))
        sdpa_span = float(layer_gamma) * math.log(max(min_eps, r_q95) / max(min_eps, r_q05))
        inst.report = {
            "active": inst.active,
            "granularity": "token_via_bag_mean_bce",
            "score_semantics": "bag_calibrated_token_routing_score",
            "calibration_scope": calibration_scope,
            "routed_metrics_semantics": "routing_strength_diagnostic_not_probability_calibrated",
            "input_descriptor_dim": int(input_descriptor_dim) if input_descriptor_dim is not None else None,
            "n_calib_bags": int(len(lengths)),
            "n_eval_tokens": int(all_raw.size),
            "fit_platt": bool(fit_platt),
            "sharpen_enabled": bool(sharpen_enabled),
            "anchor_mode": anchor_mode if sharpen_enabled else "none",
            "clean_anchor_source": anchor_source,
            "effective_clean_anchor": round(eff_clean_anchor, 6),
            "slope": round(slope_val, 6),
            "intercept": round(intercept_val, 6),
            "clean_ref_q": round(clean_ref_q, 6),
            "theoretical_routed_bounds": [round(bounds[0], 6), round(bounds[1], 6)],
            "raw_q05_q95": [round(float(np.quantile(all_raw, 0.05)), 6), round(float(np.quantile(all_raw, 0.95)), 6)],
            "platt_q05_q95": [round(float(np.quantile(q_all, 0.05)), 6), round(float(np.quantile(q_all, 0.95)), 6)],
            "routed_q05_q95": [round(r_q05, 6), round(r_q95, 6)],
            "sdpa_log_bias_q05_q95_span_nats": round(sdpa_span, 6),
            "raw_before": before_metrics,
            "platt_after": platt_metrics,
            "routed_after": routed_metrics,
            "before": before_metrics,
            "after": platt_metrics,
        }
        return inst

    def apply_torch(self, raw_score: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return torch.clamp(raw_score, min=self.min_precision_eps, max=1.0)
        eps = self.numerical_eps
        s_c = torch.clamp(raw_score.float(), min=eps, max=1.0 - eps)
        logit_s = torch.log(s_c) - torch.log1p(-s_c)
        q = torch.sigmoid(self.slope * logit_s + self.intercept)
        if not self.sharpen_enabled:
            return torch.clamp(q, min=self.min_precision_eps, max=1.0).to(dtype=raw_score.dtype)
        q_c = torch.clamp(q, min=eps, max=1.0 - eps)
        logit_q = torch.log(q_c) - torch.log1p(-q_c)
        ref_c = min(1.0 - eps, max(eps, self.clean_ref_q))
        ref_logit = math.log(ref_c / (1.0 - ref_c))
        anc_c = min(1.0 - eps, max(eps, self.clean_anchor))
        anc_logit = math.log(anc_c / (1.0 - anc_c))
        delta = torch.clamp(
            self.sharpen_alpha * (logit_q - ref_logit),
            min=-self.max_logit_shift,
            max=self.max_logit_shift,
        )
        out = torch.clamp(torch.sigmoid(anc_logit + delta), min=self.min_precision_eps, max=1.0)
        lo_b, hi_b = self.theoretical_routed_bounds
        if bool((out < lo_b - 1e-4).any() or (out > hi_b + 1e-4).any()):
            raise RuntimeError(f"Routed scores escaped theoretical bounds {self.theoretical_routed_bounds}")
        return out.to(dtype=raw_score.dtype)


def _antipodal_clean_peer(clean_bundle: dict) -> dict:
    """Self-supervised unit-sphere antipodal reflection of a clean view summary (zero fault-field labels!)."""
    return {
        "desc": clean_bundle["desc"],
        "summary": (-np.asarray(clean_bundle["summary"], dtype=np.float32)),
    }


def fit_standardizer(train_data, reliability_cfg, conflict_offset: int):
    """Calibrate global 6-D Z-score statistics on the current stage's adaptation split ONLY (zero fault-key labels)."""
    if not reliability_cfg["standardize_descriptors"]:
        raise ValueError("Pairwise calibration requires constant-feature masking")
    eps = float(reliability_cfg["numerical_eps"])
    count = len(train_data)
    offset = (conflict_offset % count) or 1 if count > 1 else 0
    descriptors = []
    for index, record in enumerate(train_data):
        rgb_keys = _avail_keys(record, RGB_KEYS)
        aux_keys = _avail_keys(record, AUX_KEYS)
        conflict_aux = train_data[(index + offset) % count]["aux_clean"] if count > 1 else record["aux_clean"]
        antipodal_aux = _antipodal_clean_peer(record["aux_clean"])
        for rgb_key in rgb_keys:
            rgb = record[rgb_key]
            for aux_key in aux_keys:
                aux = record[aux_key]
                descriptors.extend((descriptor(rgb, aux, eps=eps), descriptor(aux, rgb, eps=eps)))
            descriptors.extend((
                descriptor(rgb, record["aux_clean"], (antipodal_aux["summary"],), eps=eps),
                descriptor(rgb, record["aux_clean"], (conflict_aux["summary"],), eps=eps),
                descriptor(record["aux_clean"], rgb, (antipodal_aux["summary"],), eps=eps),
                descriptor(antipodal_aux, rgb, (record["aux_clean"]["summary"],), eps=eps),
                descriptor(record["aux_clean"], rgb, (conflict_aux["summary"],), eps=eps),
            ))
    return DescriptorStandardizer.fit(
        np.stack(descriptors), min_std=reliability_cfg["min_descriptor_std"]
    )


def fit_token_standardizers(
    train_data,
    reliability_cfg,
    *,
    use_patch_physics_rgb: bool,
    use_patch_physics_aux: bool,
) -> tuple[DescriptorStandardizer, DescriptorStandardizer]:
    """Calibrate modality-specific 4-D or 7-D 2D-neighborhood token descriptor standardizers on adaptation split."""
    min_std = float(reliability_cfg["min_descriptor_std"])
    base_dim = int(reliability_cfg["token_descriptor_dim"])
    phys_dim = int(reliability_cfg["patch_physics_descriptor_dim"])
    rgb_rows, aux_rows = [], []
    for record in train_data:
        for rk in _avail_keys(record, RGB_KEYS):
            rgb_rows.append(
                effective_token_descriptors(
                    record[rk],
                    modality="rgb",
                    use_patch_physics=use_patch_physics_rgb,
                    base_dim=base_dim,
                    phys_dim=phys_dim,
                )
            )
        for ak in _avail_keys(record, AUX_KEYS):
            aux_rows.append(
                effective_token_descriptors(
                    record[ak],
                    modality="aux",
                    use_patch_physics=use_patch_physics_aux,
                    base_dim=base_dim,
                    phys_dim=phys_dim,
                )
            )
    return (
        DescriptorStandardizer.fit(np.concatenate(rgb_rows, axis=0), min_std=min_std),
        DescriptorStandardizer.fit(np.concatenate(aux_rows, axis=0), min_std=min_std),
    )


def fit_router(
    calib_data,
    dormancy_cfg,
    *,
    numerical_eps: float,
    project_summary_fn=None,
    score_components_fn=None,
    rgb_token_quantile_fn=None,
):
    """Calibrate surprise and fault-safe utility thresholds strictly on clean concordant calibration data."""
    router = DormantShellRouter.from_config(dormancy_cfg, numerical_eps=numerical_eps)
    surprises = []
    utilities = []
    for row in calib_data:
        rgb_b = row["rgb_clean"]
        aux_b = row["aux_clean"]
        proj_sum = aux_b["summary"] if project_summary_fn is None else project_summary_fn(aux_b)
        u = router.compute_cross_modal_surprise(rgb_b["summary"], proj_sum)
        surprises.append(u)
        if score_components_fn is not None:
            _, _, pr_t, pa_t, aa_t = score_components_fn(rgb_b, aux_b)
            p_rgb_int, p_aux_int, a_aux = float(pr_t), float(pa_t), float(aa_t)
        else:
            p_rgb_int, p_aux_int, a_aux = 1.0, 1.0, 1.0
        q_rgb_low = None
        if router.wake_need_mode == "min_global_q_low":
            if rgb_token_quantile_fn is None:
                raise ValueError("min_global_q_low requires rgb_token_quantile_fn during router calibration")
            q_rgb_low = float(rgb_token_quantile_fn(rgb_b))
        _, _, util = compute_fault_safe_utility(
            p_rgb_int,
            p_aux_int,
            a_aux,
            u,
            router.utility_surprise_beta,
            q_rgb_low=q_rgb_low,
            wake_need_mode=router.wake_need_mode,
        )
        utilities.append(util)

    s_arr = np.asarray(surprises, dtype=np.float32)
    u_arr = np.asarray(utilities, dtype=np.float32)
    if not (np.isfinite(s_arr).all() and np.isfinite(u_arr).all()):
        raise ValueError("Invalid summaries or utilities for dormancy calibration")
    router.calibrate_quantile_threshold(s_arr)
    router.calibrate_utility_threshold(u_arr)
    return router


def sample_regime_blind_reliability_weights(
    train_cfg: dict,
    u_drop: float,
    u_cont_r: float,
    u_cont_a: float,
    *,
    learned: bool,
    gate_ds_cfg: bool,
    device,
    n_rgb_tokens: int = 0,
    n_aux_tokens: int = 0,
    u_spatial: float = 1.0,
    u_side: float = 0.0,
    u_spatial_aux: float = 1.0,
    u_side_aux: float = 0.0,
    token_spatial: bool = False,
):
    """
    regime-blind continuous reliability dropout prior:
      - Zero `regime` input or corruption-type conditional branching!
      - Identical prior across all training steps so no privileged routing teacher leaks which stream was corrupted.
    """
    one = torch.ones((), device=device)
    if not learned:
        return one, one, False, None, None

    low_max = float(train_cfg["blind_low_precision_max"])
    high_min = float(train_cfg["blind_high_precision_min"])
    low_r = float(train_cfg["blind_rgb_precision"]) + (low_max - float(train_cfg["blind_rgb_precision"])) * u_cont_r
    low_a = float(train_cfg["blind_aux_precision"]) + (low_max - float(train_cfg["blind_aux_precision"])) * u_cont_a
    high_r = high_min + (1.0 - high_min) * u_cont_r
    high_a = high_min + (1.0 - high_min) * u_cont_a

    cut_r = float(train_cfg["blind_drop_rgb"])
    cut_a = float(train_cfg["blind_drop_aux"])
    if u_drop < cut_r:
        pi_rgb, pi_aux = one * low_r, one * high_a
    elif u_drop < cut_r + cut_a:
        pi_rgb, pi_aux = one * high_r, one * low_a
    else:
        pi_rgb, pi_aux = one * high_r, one * high_a

    spatial_prob = float(train_cfg["spatial_blind_drop_prob"])
    rgb_tok = None
    if token_spatial and n_rgb_tokens >= 2 and u_spatial < spatial_prob:
        half = n_rgb_tokens // 2
        first, second = (low_r, high_r) if u_side < 0.5 else (high_r, low_r)
        rgb_tok = torch.empty(n_rgb_tokens, device=device, dtype=torch.float32)
        rgb_tok[:half] = first
        rgb_tok[half:] = second
        pi_rgb = rgb_tok.mean()

    aux_tok = None
    if token_spatial and n_aux_tokens >= 2 and u_spatial_aux < spatial_prob:
        half_a = n_aux_tokens // 2
        first_a, second_a = (low_a, high_a) if u_side_aux < 0.5 else (high_a, low_a)
        aux_tok = torch.empty(n_aux_tokens, device=device, dtype=torch.float32)
        aux_tok[:half_a] = first_a
        aux_tok[half_a:] = second_a
        pi_aux = aux_tok.mean()

    return pi_rgb, pi_aux, bool(gate_ds_cfg), rgb_tok, aux_tok


def combine_intrinsic_and_peer_score(
    intrinsic_pi: torch.Tensor,
    peer_agree: torch.Tensor,
    rel_cfg: dict,
) -> torch.Tensor:
    """Combine single-sensor intrinsic proxy score with bounded cross-modal peer agreement."""
    w = float(rel_cfg["peer_agreement_weight"])
    factor = (1.0 - w) + w * peer_agree
    return torch.clamp(intrinsic_pi * factor, min=float(rel_cfg["min_precision_eps"]), max=1.0)


def score_decoupled_components(
    standardizer: DescriptorStandardizer,
    intrinsic_head,
    peer_head,
    source_bundle: dict,
    peer_bundle: dict,
    rel_cfg: dict,
    device,
    extra_peers=(),
    *,
    intrinsic_calibrator: PlattOutcomeCalibrator | None = None,
    peer_calibrator: PlattOutcomeCalibrator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(fused_pi, pure_intrinsic_pi, pure_peer_agreement)` without cross-contaminating intrinsic heads."""
    eps = float(rel_cfg["numerical_eps"])
    z = standardizer.transform(descriptor(source_bundle, peer_bundle, extra_peers, eps=eps))
    n_int = rel_cfg["intrinsic_descriptor_dim"]
    z_int = torch.from_numpy(z[:n_int]).to(device)
    z_peer = torch.from_numpy(z[n_int:]).to(device)
    p_int = intrinsic_head(z_int)
    p_peer = peer_head(z_peer)
    if intrinsic_calibrator is not None:
        p_int = intrinsic_calibrator.apply_torch(p_int)
    if peer_calibrator is not None:
        p_peer = peer_calibrator.apply_torch(p_peer)
    fused = combine_intrinsic_and_peer_score(p_int, p_peer, rel_cfg)
    return fused, p_int, p_peer


def score_decoupled_head(
    standardizer: DescriptorStandardizer,
    intrinsic_head,
    peer_head,
    source_bundle: dict,
    peer_bundle: dict,
    rel_cfg: dict,
    device,
    extra_peers=(),
    *,
    intrinsic_calibrator: PlattOutcomeCalibrator | None = None,
    peer_calibrator: PlattOutcomeCalibrator | None = None,
) -> torch.Tensor:
    return score_decoupled_components(
        standardizer,
        intrinsic_head,
        peer_head,
        source_bundle,
        peer_bundle,
        rel_cfg,
        device,
        extra_peers,
        intrinsic_calibrator=intrinsic_calibrator,
        peer_calibrator=peer_calibrator,
    )[0]


def score_token_intrinsic_head(
    token_standardizer: DescriptorStandardizer,
    token_head,
    bundle: dict,
    device,
    *,
    modality: str,
    use_patch_physics: bool,
    base_dim: int,
    phys_dim: int,
    token_calibrator: PlattOutcomeCalibrator | None = None,
) -> torch.Tensor:
    raw_desc = effective_token_descriptors(
        bundle,
        modality=modality,
        use_patch_physics=use_patch_physics,
        base_dim=base_dim,
        phys_dim=phys_dim,
    )
    if token_standardizer.mean.size != raw_desc.shape[1]:
        raise ValueError(
            f"Token standardizer dim {token_standardizer.mean.size} != descriptor dim {raw_desc.shape[1]} on {modality!r}"
        )
    z_tok = token_standardizer.transform(raw_desc)
    out = token_head(torch.from_numpy(z_tok).to(device=device, dtype=torch.float32))
    if token_calibrator is not None:
        out = token_calibrator.apply_torch(out)
    return out


def _target(prob, cfg):
    if not math.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError("Unimodal target must be a finite probability")
    return compute_outcome_contrastive_reliability_target(prob, **cfg["outcome"])


def _optimize_head(head, features, targets, cfg):
    device = next(head.parameters()).device
    x = torch.as_tensor(np.stack(features), device=device, dtype=torch.float32)
    y = torch.tensor(targets, device=device, dtype=torch.float32)
    train = cfg["training"]
    weight = cfg["method"]["counterfactual_dream"]["rel_loss_weight"]
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=train["reliability_lr"], weight_decay=train["reliability_weight_decay"]
    )
    for _ in range(train["reliability_steps"]):
        optimizer.zero_grad()
        loss = 2 * weight * F.mse_loss(head(x), y)
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()


def _build_self_collapsed_2d_token_pairs(
    bundle: dict,
    patch_key: str,
    tok_std: DescriptorStandardizer,
    *,
    modality: str,
    seed_tag: str,
    noise_std: float,
    min_scale: float,
    eps: float,
    use_patch_physics: bool,
    base_dim: int,
    phys_dim: int,
    phys_cfg: dict | None = None,
    phys_high_q: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    self-supervised 2D local patch collapse contrast (zero privileged masks or regime labels!):
    Given a high-outcome training view, deterministically collapse one 2D half-plane in feature space
    (and, ONLY when `use_patch_physics=True` for that modality, synchronously wash out that exact same
    2D half-plane of `token_pixel_blocks` using only the image's internal pixel quantile / spatial mean;
    when `use_patch_physics=False`, `token_pixel_blocks` and `patch_phys_desc` are never touched),
    recompute descriptors, and pair intact vs collapsed tokens.
    """
    if modality not in ("rgb", "aux", "depth", "thermal"):
        raise ValueError(f"Unsupported self-collapse modality: {modality!r}")
    if patch_key not in bundle or "token_grid_thw" not in bundle:
        return None
    t_grid, h, w = validate_token_grid_thw(
        bundle[patch_key].shape[0], bundle["token_grid_thw"]
    )
    if t_grid != 1 or (h < 2 and w < 2):
        return None
    raw_tensor = bundle[patch_key]
    patches = (
        raw_tensor.detach().float().cpu().numpy()
        if torch.is_tensor(raw_tensor)
        else np.asarray(raw_tensor, dtype=np.float32)
    )
    dim = patches.shape[-1]
    grid = patches.reshape(h, w, dim).copy()

    digest = hashlib.sha256(seed_tag.encode("utf-8")).digest()
    rng = np.random.default_rng(np.frombuffer(digest[:16], dtype=np.uint32))
    mode = int(digest[0]) % 4
    collapsed_mask = np.zeros((h, w), dtype=bool)
    if mode in (0, 1) and w >= 2:
        mid = w // 2
        if mode == 0:
            collapsed_mask[:, :mid] = True
        else:
            collapsed_mask[:, mid:] = True
    else:
        mid = max(1, h // 2)
        if mode % 2 == 0:
            collapsed_mask[:mid, :] = True
        else:
            collapsed_mask[mid:, :] = True

    if not np.any(collapsed_mask) or np.all(collapsed_mask):
        return None

    block_mean = np.mean(grid[collapsed_mask], axis=0, keepdims=True)
    block_scale = max(float(np.std(grid)), float(min_scale))
    jitter = rng.normal(0.0, float(noise_std) * block_scale, size=grid[collapsed_mask].shape).astype(np.float32)
    grid[collapsed_mask] = block_mean + jitter

    pert_desc = extract_2d_token_reliability_descriptors(grid.reshape(-1, dim), (1, h, w), eps=eps)
    if use_patch_physics:
        if "token_pixel_blocks" not in bundle:
            raise ValueError(f"use_patch_physics=True on {modality!r} requires 'token_pixel_blocks' for self-collapse")
        if phys_cfg is None or phys_high_q is None:
            raise ValueError("use_patch_physics=True requires explicit phys_cfg and phys_high_q from config")
        pix = np.asarray(bundle["token_pixel_blocks"], dtype=np.float32)
        if pix.ndim != 4 or pix.shape[0] != h * w or not np.isfinite(pix).all():
            raise ValueError(f"Invalid token_pixel_blocks shape={pix.shape} for grid={(1, h, w)} on {modality!r}")
        _, p_h, p_w, ch = pix.shape
        pix_grid = pix.reshape(h, w, p_h, p_w, ch).copy()
        # Self-supervised image-internal washout: alternate image-internal high quantile saturation vs constant blur
        if int(digest[1]) % 2 == 0:
            fill_val = float(np.quantile(pix_grid, float(phys_high_q)))
        else:
            fill_val = float(np.mean(pix_grid[collapsed_mask]))
        pix_jitter = rng.normal(0.0, float(noise_std), size=pix_grid[collapsed_mask].shape).astype(np.float32)
        pix_grid[collapsed_mask] = np.clip(fill_val + pix_jitter, 0.0, 1.0)
        pert_phys = extract_aligned_patch_physics_descriptors(
            pix_grid.reshape(-1, p_h, p_w, ch),
            (1, h, w),
            eps=eps,
            **phys_cfg,
        )
        pert_desc = np.concatenate([pert_desc, pert_phys], axis=-1)

    orig_full = effective_token_descriptors(
        bundle,
        modality=modality,
        use_patch_physics=use_patch_physics,
        base_dim=base_dim,
        phys_dim=phys_dim,
    )
    z_orig = tok_std.transform(orig_full)
    z_pert = tok_std.transform(pert_desc)
    flat_mask = collapsed_mask.reshape(-1)
    return z_orig[flat_mask], z_pert[flat_mask]


def _optimize_token_head_mil(
    head,
    bag_features: list[np.ndarray],
    bag_targets: list[float],
    cfg: dict,
    *,
    contrast_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    """
    Dispersion-Preserving Outcome-Proxy MIL + Self-Supervised Local Collapse Ranking:
      1. Bag-mean outcome MSE: `MSE(mean_i pi_{m,i}, t_m)`
      2. Certainty-weighted extreme anchor: `w_anchor * mean((2*t_m - 1)^2 * (pi_{m,i} - t_m)^2)`
      3. Self-supervised local collapse margin ranking: `w_contrast * mean(relu(margin - (pi_intact - pi_collapsed)))`
    """
    device = next(head.parameters()).device
    train = cfg["training"]
    dream = cfg["method"]["counterfactual_dream"]
    weight = float(dream["rel_loss_weight"])
    w_anchor = float(dream["token_uniform_anchor_weight"])
    w_contrast = float(dream["token_self_contrast_weight"])
    margin = float(dream["token_self_contrast_margin"])

    flat_x = np.concatenate(bag_features, axis=0)
    lengths = [len(b) for b in bag_features]
    x_t = torch.as_tensor(flat_x, device=device, dtype=torch.float32)
    y_bag = torch.tensor(bag_targets, device=device, dtype=torch.float32)
    y_tok = torch.repeat_interleave(y_bag, torch.tensor(lengths, device=device, dtype=torch.long))
    certainty = (2.0 * y_tok - 1.0).square()

    x_intact = x_collapsed = None
    if contrast_pairs and w_contrast > 0.0:
        x_intact = torch.as_tensor(
            np.concatenate([p[0] for p in contrast_pairs], axis=0), device=device, dtype=torch.float32
        )
        x_collapsed = torch.as_tensor(
            np.concatenate([p[1] for p in contrast_pairs], axis=0), device=device, dtype=torch.float32
        )

    optimizer = torch.optim.AdamW(
        head.parameters(), lr=train["reliability_lr"], weight_decay=train["reliability_weight_decay"]
    )
    for _ in range(train["reliability_steps"]):
        optimizer.zero_grad()
        preds = head(x_t)
        splits = torch.split(preds, lengths)
        bag_means = torch.stack([s.mean() for s in splits])
        bag_loss = F.mse_loss(bag_means, y_bag)
        anchor_loss = (certainty * (preds - y_tok).square()).mean()
        total = bag_loss + w_anchor * anchor_loss
        if x_intact is not None and x_collapsed is not None:
            rank_loss = F.relu(margin - (head(x_intact) - head(x_collapsed))).mean()
            total = total + w_contrast * rank_loss
        loss = 2.0 * weight * total
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()


def _collect_reliability_supervision_rows(
    data_rows,
    standardizer: DescriptorStandardizer,
    project_tokens_fn,
    predict_fn,
    cfg: dict,
    device,
    *,
    rgb_tok_std: DescriptorStandardizer | None = None,
    aux_tok_std: DescriptorStandardizer | None = None,
    use_patch_physics_rgb: bool,
    use_patch_physics_aux: bool,
    build_contrast_pairs: bool,
) -> dict:
    """Extract unimodal outcome-proxy targets and descriptors without any corruption labels or masks."""
    train_cfg = cfg["training"]
    rel_cfg = cfg["method"]["log_reliability"]
    dream_cfg = cfg["method"]["counterfactual_dream"]
    eps = float(rel_cfg["numerical_eps"])
    n_int = rel_cfg["intrinsic_descriptor_dim"]
    base_tok_dim = int(rel_cfg["token_descriptor_dim"])
    phys_tok_dim = int(rel_cfg["patch_physics_descriptor_dim"])
    k_act = cfg["method"]["dormancy"]["active_tokens"]
    min_contrast_target = float(dream_cfg["token_self_contrast_min_target"])
    collapse_noise = float(dream_cfg["token_self_collapse_noise_std"])
    collapse_min_scale = float(dream_cfg["token_collapse_min_scale"])
    phys_high_q = float(dream_cfg["patch_physics_collapse_high_q"])
    phys_cfg = rel_cfg["patch_physics"]
    standardize = standardizer.transform
    one = torch.ones((), device=device)

    rgb_features, rgb_targets, rgb_clean_features = [], [], []
    aux_features, aux_targets, aux_clean_features = [], [], []
    peer_features, peer_targets = [], []
    rgb_tok_bags, rgb_tok_targets, rgb_clean_tok_bags, rgb_contrast_pairs = [], [], [], []
    aux_tok_bags, aux_tok_targets, aux_clean_tok_bags, aux_contrast_pairs = [], [], [], []

    count = len(data_rows)
    offset = train_cfg["conflict_offset"] % count or 1
    with torch.no_grad():
        for index, row in enumerate(data_rows):
            sid = str(row.get("sample_id", index))
            question, answer = row["question"], row["answer_idx"]
            conflict = data_rows[(index + offset) % count]["aux_clean"]
            rgb_keys = _avail_keys(row, RGB_KEYS)
            aux_keys = _avail_keys(row, AUX_KEYS)

            for rgb_key in rgb_keys:
                rgb = row[rgb_key]
                prob = rgb.get("unimodal_true_prob")
                if prob is None:
                    logits = predict_fn(rgb, [], question, one, "none", False)
                    prob = logits.float().softmax(dim=-1)[answer].item()
                t_r = _target(float(prob), rel_cfg)
                z_r = standardize(descriptor(rgb, row["aux_clean"], eps=eps))[:n_int]
                rgb_features.append(z_r)
                rgb_targets.append(t_r)
                if rgb_key == "rgb_clean":
                    rgb_clean_features.append(z_r)
                if rgb_tok_std is not None:
                    z_rtok = rgb_tok_std.transform(
                        effective_token_descriptors(
                            rgb,
                            modality="rgb",
                            use_patch_physics=use_patch_physics_rgb,
                            base_dim=base_tok_dim,
                            phys_dim=phys_tok_dim,
                        )
                    )
                    rgb_tok_bags.append(z_rtok)
                    rgb_tok_targets.append(t_r)
                    if rgb_key == "rgb_clean":
                        rgb_clean_tok_bags.append(z_rtok)
                    if build_contrast_pairs and t_r >= min_contrast_target:
                        pair_r = _build_self_collapsed_2d_token_pairs(
                            rgb,
                            "embeds",
                            rgb_tok_std,
                            modality="rgb",
                            seed_tag=f"rgb:{sid}:{len(rgb_tok_bags)}",
                            noise_std=collapse_noise,
                            min_scale=collapse_min_scale,
                            eps=eps,
                            use_patch_physics=use_patch_physics_rgb,
                            base_dim=base_tok_dim,
                            phys_dim=phys_tok_dim,
                            phys_cfg=phys_cfg if use_patch_physics_rgb else None,
                            phys_high_q=phys_high_q if use_patch_physics_rgb else None,
                        )
                        if pair_r is not None:
                            rgb_contrast_pairs.append(pair_r)

            for aux_key in aux_keys:
                aux = row[aux_key]
                tokens = project_tokens_fn(aux, k_act)
                logits = predict_fn(None, [(tokens, one)], question, one, "none", False)
                t_a = _target(logits.float().softmax(dim=-1)[answer].item(), rel_cfg)
                z_a = standardize(descriptor(aux, row["rgb_clean"], eps=eps))[:n_int]
                aux_features.append(z_a)
                aux_targets.append(t_a)
                if aux_key == "aux_clean":
                    aux_clean_features.append(z_a)
                if aux_tok_std is not None:
                    z_atok = aux_tok_std.transform(
                        effective_token_descriptors(
                            aux,
                            modality="aux",
                            use_patch_physics=use_patch_physics_aux,
                            base_dim=base_tok_dim,
                            phys_dim=phys_tok_dim,
                        )
                    )
                    aux_tok_bags.append(z_atok)
                    aux_tok_targets.append(t_a)
                    if aux_key == "aux_clean":
                        aux_clean_tok_bags.append(z_atok)
                    if build_contrast_pairs and t_a >= min_contrast_target:
                        pair_a = _build_self_collapsed_2d_token_pairs(
                            aux,
                            "aux_patches",
                            aux_tok_std,
                            modality="aux",
                            seed_tag=f"aux:{sid}:{len(aux_tok_bags)}",
                            noise_std=collapse_noise,
                            min_scale=collapse_min_scale,
                            eps=eps,
                            use_patch_physics=use_patch_physics_aux,
                            base_dim=base_tok_dim,
                            phys_dim=phys_tok_dim,
                            phys_cfg=phys_cfg if use_patch_physics_aux else None,
                            phys_high_q=phys_high_q if use_patch_physics_aux else None,
                        )
                        if pair_a is not None:
                            aux_contrast_pairs.append(pair_a)

            antipodal_aux = _antipodal_clean_peer(row["aux_clean"])
            pos_pairs = (
                descriptor(row["rgb_clean"], row["aux_clean"], eps=eps),
                descriptor(row["aux_clean"], row["rgb_clean"], eps=eps),
            )
            neg_list = [
                descriptor(row["rgb_clean"], conflict, eps=eps),
                descriptor(conflict, row["rgb_clean"], eps=eps),
                descriptor(row["rgb_clean"], row["aux_clean"], (conflict["summary"],), eps=eps),
                descriptor(conflict, row["rgb_clean"], (row["aux_clean"]["summary"],), eps=eps),
                descriptor(antipodal_aux, row["rgb_clean"], eps=eps),
                descriptor(row["rgb_clean"], antipodal_aux, eps=eps),
                descriptor(row["rgb_clean"], row["aux_clean"], (antipodal_aux["summary"],), eps=eps),
                descriptor(antipodal_aux, row["rgb_clean"], (row["aux_clean"]["summary"],), eps=eps),
            ]
            for d_pos in pos_pairs:
                peer_features.append(standardize(d_pos)[n_int:])
                peer_targets.append(1.0)
            for d_neg in neg_list:
                peer_features.append(standardize(d_neg)[n_int:])
                peer_targets.append(0.0)

    return {
        "rgb_features": rgb_features,
        "rgb_targets": rgb_targets,
        "rgb_clean_features": rgb_clean_features,
        "aux_features": aux_features,
        "aux_targets": aux_targets,
        "aux_clean_features": aux_clean_features,
        "peer_features": peer_features,
        "peer_targets": peer_targets,
        "rgb_tok_bags": rgb_tok_bags,
        "rgb_tok_targets": rgb_tok_targets,
        "rgb_clean_tok_bags": rgb_clean_tok_bags,
        "rgb_contrast_pairs": rgb_contrast_pairs,
        "aux_tok_bags": aux_tok_bags,
        "aux_tok_targets": aux_tok_targets,
        "aux_clean_tok_bags": aux_clean_tok_bags,
        "aux_contrast_pairs": aux_contrast_pairs,
    }


def fit_decoupled_reliability_heads(
    train_data,
    standardizer: DescriptorStandardizer,
    rgb_head,
    aux_head,
    peer_head,
    project_tokens_fn,
    predict_fn,
    cfg: dict,
    device,
    *,
    rgb_tok_std: DescriptorStandardizer | None = None,
    aux_tok_std: DescriptorStandardizer | None = None,
    rgb_token_head=None,
    aux_token_head=None,
    use_patch_physics_rgb: bool,
    use_patch_physics_aux: bool,
) -> None:
    """Fit decoupled 4-D intrinsic heads, 2-D peer head, and modality-specific 4-D/7-D 2D-token heads on adapt split."""
    sup = _collect_reliability_supervision_rows(
        train_data,
        standardizer,
        project_tokens_fn,
        predict_fn,
        cfg,
        device,
        rgb_tok_std=rgb_tok_std if rgb_token_head is not None else None,
        aux_tok_std=aux_tok_std if aux_token_head is not None else None,
        use_patch_physics_rgb=use_patch_physics_rgb,
        use_patch_physics_aux=use_patch_physics_aux,
        build_contrast_pairs=True,
    )
    _optimize_head(rgb_head, sup["rgb_features"], sup["rgb_targets"], cfg)
    _optimize_head(aux_head, sup["aux_features"], sup["aux_targets"], cfg)
    _optimize_head(peer_head, sup["peer_features"], sup["peer_targets"], cfg)
    if rgb_tok_std is not None and rgb_token_head is not None:
        _optimize_token_head_mil(
            rgb_token_head,
            sup["rgb_tok_bags"],
            sup["rgb_tok_targets"],
            cfg,
            contrast_pairs=sup["rgb_contrast_pairs"],
        )
    if aux_tok_std is not None and aux_token_head is not None:
        _optimize_token_head_mil(
            aux_token_head,
            sup["aux_tok_bags"],
            sup["aux_tok_targets"],
            cfg,
            contrast_pairs=sup["aux_contrast_pairs"],
        )


def fit_stage_head_calibrators(
    calib_data,
    standardizer: DescriptorStandardizer,
    rgb_head,
    aux_head,
    peer_head,
    project_tokens_fn,
    predict_fn,
    cfg: dict,
    device,
    *,
    fit_platt: bool,
    sharpen_enabled: bool,
    anchor_mode: str = "fixed_clean_anchor",
    calibration_scope: str = "in_sample_calib_split_fit_diagnostic",
    rgb_tok_std: DescriptorStandardizer | None = None,
    aux_tok_std: DescriptorStandardizer | None = None,
    rgb_token_head=None,
    aux_token_head=None,
    use_patch_physics_rgb: bool,
    use_patch_physics_aux: bool,
) -> dict[str, PlattOutcomeCalibrator]:
    """Fit monotone Platt calibrators & clean-anchored routing sharpening strictly on `calib_data`."""
    if anchor_mode not in ("fixed_clean_anchor", "self_clean_ref"):
        raise ValueError(f"Unsupported calibration anchor_mode: {anchor_mode!r}")
    rel_cfg = cfg["method"]["log_reliability"]
    min_eps = float(rel_cfg["min_precision_eps"])
    eps = float(rel_cfg["numerical_eps"])
    if not fit_platt and not sharpen_enabled:
        ident = PlattOutcomeCalibrator.identity(min_precision_eps=min_eps, numerical_eps=eps)
        return {
            "rgb": ident,
            "aux": ident,
            "peer": ident,
            "rgb_token": ident,
            "aux_token": ident,
        }

    sup = _collect_reliability_supervision_rows(
        calib_data,
        standardizer,
        project_tokens_fn,
        predict_fn,
        cfg,
        device,
        rgb_tok_std=rgb_tok_std if rgb_token_head is not None else None,
        aux_tok_std=aux_tok_std if aux_token_head is not None else None,
        use_patch_physics_rgb=use_patch_physics_rgb,
        use_patch_physics_aux=use_patch_physics_aux,
        build_contrast_pairs=False,
    )
    cal_cfg = rel_cfg["calibration"]
    layer_gamma = float(rel_cfg["init_layer_gamma"])
    int_dim = int(rel_cfg["intrinsic_descriptor_dim"])
    peer_dim = int(rel_cfg["peer_descriptor_dim"])
    base_tok_dim = int(rel_cfg["token_descriptor_dim"])
    phys_tok_dim = int(rel_cfg["patch_physics_descriptor_dim"])

    def _eval_vec(head, arr_list):
        x = torch.as_tensor(np.stack(arr_list), device=device, dtype=torch.float32)
        with torch.no_grad():
            return head(x).detach().float().cpu().numpy()

    def _eval_bag_tokens(head, bags):
        preds = []
        with torch.no_grad():
            for b in bags:
                xb = torch.as_tensor(b, device=device, dtype=torch.float32)
                preds.append(head(xb).detach().float().cpu().numpy())
        return preds

    rgb_cal = PlattOutcomeCalibrator.fit(
        _eval_vec(rgb_head, sup["rgb_features"]),
        np.asarray(sup["rgb_targets"], dtype=np.float32),
        clean_raw_scores=_eval_vec(rgb_head, sup["rgb_clean_features"]),
        cal_cfg=cal_cfg,
        min_precision_eps=min_eps,
        numerical_eps=eps,
        fit_platt=fit_platt,
        sharpen_enabled=sharpen_enabled,
        anchor_mode=anchor_mode,
        calibration_scope=calibration_scope,
        layer_gamma=layer_gamma,
        score_semantics="outcome_proxy_routing_score",
        input_descriptor_dim=int_dim,
    )
    aux_cal = PlattOutcomeCalibrator.fit(
        _eval_vec(aux_head, sup["aux_features"]),
        np.asarray(sup["aux_targets"], dtype=np.float32),
        clean_raw_scores=_eval_vec(aux_head, sup["aux_clean_features"]),
        cal_cfg=cal_cfg,
        min_precision_eps=min_eps,
        numerical_eps=eps,
        fit_platt=fit_platt,
        sharpen_enabled=sharpen_enabled,
        anchor_mode=anchor_mode,
        calibration_scope=calibration_scope,
        layer_gamma=layer_gamma,
        score_semantics="outcome_proxy_routing_score",
        input_descriptor_dim=int_dim,
    )
    # Peer agreement head keeps pure unsharpened [0, 1] agreement score (synthetic-prior agreement score)
    peer_cal = PlattOutcomeCalibrator.fit(
        _eval_vec(peer_head, sup["peer_features"]),
        np.asarray(sup["peer_targets"], dtype=np.float32),
        clean_raw_scores=None,
        cal_cfg=cal_cfg,
        min_precision_eps=min_eps,
        numerical_eps=eps,
        fit_platt=fit_platt,
        sharpen_enabled=False,
        calibration_scope=calibration_scope,
        layer_gamma=layer_gamma,
        score_semantics="peer_agreement_score",
        input_descriptor_dim=peer_dim,
    )

    ident = PlattOutcomeCalibrator.identity(min_precision_eps=min_eps, numerical_eps=eps)
    rgb_tok_cal = ident
    aux_tok_cal = ident
    if rgb_tok_std is not None and rgb_token_head is not None:
        rgb_tok_cal = PlattOutcomeCalibrator.fit_token_bags(
            _eval_bag_tokens(rgb_token_head, sup["rgb_tok_bags"]),
            np.asarray(sup["rgb_tok_targets"], dtype=np.float32),
            clean_raw_token_bags=_eval_bag_tokens(rgb_token_head, sup["rgb_clean_tok_bags"]),
            cal_cfg=cal_cfg,
            min_precision_eps=min_eps,
            numerical_eps=eps,
            fit_platt=fit_platt,
            sharpen_enabled=sharpen_enabled,
            anchor_mode=anchor_mode,
            calibration_scope=calibration_scope,
            layer_gamma=layer_gamma,
            input_descriptor_dim=base_tok_dim + (phys_tok_dim if use_patch_physics_rgb else 0),
        )
    if aux_tok_std is not None and aux_token_head is not None:
        aux_tok_cal = PlattOutcomeCalibrator.fit_token_bags(
            _eval_bag_tokens(aux_token_head, sup["aux_tok_bags"]),
            np.asarray(sup["aux_tok_targets"], dtype=np.float32),
            clean_raw_token_bags=_eval_bag_tokens(aux_token_head, sup["aux_clean_tok_bags"]),
            cal_cfg=cal_cfg,
            min_precision_eps=min_eps,
            numerical_eps=eps,
            fit_platt=fit_platt,
            sharpen_enabled=sharpen_enabled,
            anchor_mode=anchor_mode,
            calibration_scope=calibration_scope,
            layer_gamma=layer_gamma,
            input_descriptor_dim=base_tok_dim + (phys_tok_dim if use_patch_physics_aux else 0),
        )

    return {
        "rgb": rgb_cal,
        "aux": aux_cal,
        "peer": peer_cal,
        "rgb_token": rgb_tok_cal,
        "aux_token": aux_tok_cal,
    }


def evaluate_heldout_stage_calibrators(
    calib_eval_data,
    standardizer: DescriptorStandardizer,
    rgb_head,
    aux_head,
    peer_head,
    calibrators: dict[str, PlattOutcomeCalibrator],
    project_tokens_fn,
    predict_fn,
    cfg: dict,
    device,
    *,
    rgb_tok_std: DescriptorStandardizer | None = None,
    aux_tok_std: DescriptorStandardizer | None = None,
    rgb_token_head=None,
    aux_token_head=None,
    use_patch_physics_rgb: bool,
    use_patch_physics_aux: bool,
) -> dict[str, dict]:
    """Evaluate frozen reliability heads & frozen calibrators strictly out-of-sample on held-out `calib_eval_data`."""
    rel_cfg = cfg["method"]["log_reliability"]
    eps = float(rel_cfg["numerical_eps"])
    min_eps = float(rel_cfg["min_precision_eps"])
    ece_bins = int(rel_cfg["calibration"]["ece_bins"])
    layer_gamma = float(rel_cfg["init_layer_gamma"])
    sup = _collect_reliability_supervision_rows(
        calib_eval_data,
        standardizer,
        project_tokens_fn,
        predict_fn,
        cfg,
        device,
        rgb_tok_std=rgb_tok_std if rgb_token_head is not None else None,
        aux_tok_std=aux_tok_std if aux_token_head is not None else None,
        use_patch_physics_rgb=use_patch_physics_rgb,
        use_patch_physics_aux=use_patch_physics_aux,
        build_contrast_pairs=False,
    )

    def _eval_scalar(head, cal: PlattOutcomeCalibrator, feats, targets):
        x = torch.as_tensor(np.stack(feats), device=device, dtype=torch.float32)
        with torch.no_grad():
            raw = np.clip(head(x).detach().float().cpu().numpy().reshape(-1), eps, 1.0 - eps)
            routed = cal.apply_torch(torch.from_numpy(raw)).numpy().reshape(-1)
        y = np.clip(np.asarray(targets, dtype=np.float32).reshape(-1), 0.0, 1.0)
        q_platt = 1.0 / (1.0 + np.exp(-np.clip(cal.slope * _logit_np(raw, eps) + cal.intercept, -30.0, 30.0)))
        r_q05, r_q95 = float(np.quantile(routed, 0.05)), float(np.quantile(routed, 0.95))
        return {
            "calibration_scope": "heldout_group_disjoint_calib_eval",
            "routed_metrics_semantics": "routing_strength_diagnostic_not_probability_calibrated",
            "n_eval_points": int(raw.size),
            "raw_before": compute_calibration_metrics(raw, y, n_bins=ece_bins, eps=eps),
            "platt_after": compute_calibration_metrics(q_platt, y, n_bins=ece_bins, eps=eps),
            "routed_after": compute_calibration_metrics(routed, y, n_bins=ece_bins, eps=eps),
            "sdpa_log_bias_q05_q95_span_nats": round(
                float(layer_gamma) * math.log(max(min_eps, r_q95) / max(min_eps, r_q05)), 6
            ),
        }

    def _eval_bags(head, cal: PlattOutcomeCalibrator, bags, targets):
        raw_means, platt_means, routed_means = [], [], []
        with torch.no_grad():
            for b in bags:
                xb = torch.as_tensor(b, device=device, dtype=torch.float32)
                raw_b = np.clip(head(xb).detach().float().cpu().numpy().reshape(-1), eps, 1.0 - eps)
                q_b = 1.0 / (1.0 + np.exp(-np.clip(cal.slope * _logit_np(raw_b, eps) + cal.intercept, -30.0, 30.0)))
                rt_b = cal.apply_torch(torch.from_numpy(raw_b)).numpy().reshape(-1)
                raw_means.append(float(np.mean(raw_b)))
                platt_means.append(float(np.mean(q_b)))
                routed_means.append(float(np.mean(rt_b)))
        rm = np.asarray(raw_means, dtype=np.float32)
        pm = np.asarray(platt_means, dtype=np.float32)
        rtm = np.asarray(routed_means, dtype=np.float32)
        y = np.clip(np.asarray(targets, dtype=np.float32).reshape(-1), 0.0, 1.0)
        return {
            "calibration_scope": "heldout_group_disjoint_calib_eval",
            "routed_metrics_semantics": "routing_strength_diagnostic_not_probability_calibrated",
            "n_eval_bags": int(rm.size),
            "raw_before": compute_calibration_metrics(rm, y, n_bins=ece_bins, eps=eps),
            "platt_after": compute_calibration_metrics(pm, y, n_bins=ece_bins, eps=eps),
            "routed_after": compute_calibration_metrics(rtm, y, n_bins=ece_bins, eps=eps),
        }

    out = {
        "rgb": _eval_scalar(rgb_head, calibrators["rgb"], sup["rgb_features"], sup["rgb_targets"]),
        "aux": _eval_scalar(aux_head, calibrators["aux"], sup["aux_features"], sup["aux_targets"]),
        "peer": _eval_scalar(peer_head, calibrators["peer"], sup["peer_features"], sup["peer_targets"]),
    }
    if rgb_tok_std is not None and rgb_token_head is not None:
        out["rgb_token"] = _eval_bags(rgb_token_head, calibrators["rgb_token"], sup["rgb_tok_bags"], sup["rgb_tok_targets"])
    if aux_tok_std is not None and aux_token_head is not None:
        out["aux_token"] = _eval_bags(aux_token_head, calibrators["aux_token"], sup["aux_tok_bags"], sup["aux_tok_targets"])
    return out


def calibrate_heads(
    trainer,
    adapt_data,
    calib_data,
    stage,
    *,
    calibration_scope: str = "in_sample_calib_split_fit_diagnostic",
):
    """Fit raw reliability heads on `adapt_data`, then fit Platt calibrators/sharpening strictly on `calib_data`."""
    fit_decoupled_reliability_heads(
        train_data=adapt_data,
        standardizer=trainer.standardizers[stage],
        rgb_head=trainer.rgb_heads[stage],
        aux_head=trainer.heads[stage],
        peer_head=trainer.peer_heads[stage],
        project_tokens_fn=lambda aux_b, k: trainer._project(aux_b, stage, k),
        predict_fn=trainer.backbone.forward_vlm_4choice,
        cfg=trainer.cfg,
        device=trainer.device,
        rgb_tok_std=trainer.rgb_token_stds.get(stage) if trainer.use_rgb_token_spatial else None,
        aux_tok_std=trainer.aux_token_stds.get(stage) if trainer.use_token_spatial else None,
        rgb_token_head=trainer.rgb_token_heads.get(stage) if trainer.use_rgb_token_spatial else None,
        aux_token_head=trainer.aux_token_heads.get(stage) if trainer.use_token_spatial else None,
        use_patch_physics_rgb=trainer.use_patch_physics_rgb,
        use_patch_physics_aux=trainer.use_patch_physics_aux,
    )
    for mod in (
        trainer.heads[stage],
        trainer.rgb_heads[stage],
        trainer.peer_heads[stage],
        trainer.rgb_token_heads[stage],
        trainer.aux_token_heads[stage],
    ):
        if mod is not None:
            mod.eval().requires_grad_(False)

    return fit_stage_head_calibrators(
        calib_data=calib_data,
        standardizer=trainer.standardizers[stage],
        rgb_head=trainer.rgb_heads[stage],
        aux_head=trainer.heads[stage],
        peer_head=trainer.peer_heads[stage],
        project_tokens_fn=lambda aux_b, k: trainer._project(aux_b, stage, k),
        predict_fn=trainer.backbone.forward_vlm_4choice,
        cfg=trainer.cfg,
        device=trainer.device,
        fit_platt=trainer.use_calibration_split,
        sharpen_enabled=trainer.use_routing_sharpen,
        anchor_mode=trainer.calibration_anchor_mode,
        calibration_scope=calibration_scope,
        rgb_tok_std=trainer.rgb_token_stds.get(stage) if trainer.use_rgb_token_spatial else None,
        aux_tok_std=trainer.aux_token_stds.get(stage) if trainer.use_token_spatial else None,
        rgb_token_head=trainer.rgb_token_heads.get(stage) if trainer.use_rgb_token_spatial else None,
        aux_token_head=trainer.aux_token_heads.get(stage) if trainer.use_token_spatial else None,
        use_patch_physics_rgb=trainer.use_patch_physics_rgb,
        use_patch_physics_aux=trainer.use_patch_physics_aux,
    )
