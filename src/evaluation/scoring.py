"""Reconstruct all expected paired keys and verify 2B// scores, q25 wake, token permutation, and dual gates."""
from collections import defaultdict
import math
from statistics import fmean

import numpy as np

from src.config import resolve_stage_budget
from src.data import verify_split_manifest
from src.experiments.corruption import spatial_token_permutation_order
from src.experiments.registry import ARMS, OCTOSENSE_ARMS, resolve_arms, resolve_octosense_arms
from src.extensions.dormancy import compute_fault_safe_utility
from .targets import evaluate_2b_targets, evaluate_spatial_targets, evaluate_octosense_targets
from .probes import (
    FULLFRAME_PAIR_REGIMES,
    FULLFRAME_SWAP_REGIMES,
    PAIR_REGIMES,
    SWAP_REGIMES,
    SYNC_3S_REGIMES,
    alert_triggered,
    composition_answer,
)


def _binary_auroc_auprc(labels: list[int], scores: list[float]) -> tuple[float, float]:
    """Exact deterministic AUROC & AUPRC without external scikit-learn dependency."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5, float(pos / max(1, y.size))
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    distinct = np.where(np.diff(s_sorted))[0]
    thresh_idxs = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idxs].astype(np.float64)
    fps = (1 + thresh_idxs - tps).astype(np.float64)

    tpr = np.r_[0.0, tps / pos]
    fpr = np.r_[0.0, fps / neg]
    auroc = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))

    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / pos
    rec_prev = np.r_[0.0, rec[:-1]]
    auprc = float(np.sum((rec - rec_prev) * prec))
    return round(auroc, 4), round(auprc, 4)


def _expected(splits, cfg, seed):
    n_tr, n_te, _ = resolve_stage_budget(cfg)
    expected_counts = dict(train=n_tr, test=n_te)
    if set(splits) != {"depth", "thermal"}:
        raise ValueError("Need both sensor split manifests")
    test = {}
    for stage, name in enumerate(("depth", "thermal"), 1):
        info = verify_split_manifest(
            splits[name],
            require_groups=cfg["eval"]["require_verified_groups"],
            max_keyword_overlap=cfg["data"]["max_keyword_overlap"] if name == "thermal" else None,
        )
        if info["counts"] != expected_counts or info["samples"][0]["modality"] != name:
            raise ValueError("Unexpected number or kind of samples")
        test[stage] = [s for s in info["samples"] if s["split"] == "test"]
    keys = {}
    for stage, rows in test.items():
        for row in rows:
            sid, answer = row["sample_id"], row["answer_idx"]
            for reg_b0 in ("clean", "dark", "glare", "local_glare"):
                keys["B0", f"s{stage}_{reg_b0}", sid] = answer
            for arm in ARMS[1:]:
                for regime in PAIR_REGIMES:
                    name = f"s{stage}_{regime}"
                    keys[arm, name, sid] = answer
                    if stage == 1:
                        keys[arm, name + "_before", sid] = answer
                keys[arm, f"s{stage}_local_glare_tokfixed", sid] = answer
                keys[arm, f"s{stage}_local_glare_tokperm", sid] = answer
                if stage == 2:
                    for regime in SWAP_REGIMES:
                        for suffix in ("swap", "fixed", "fixed_swap"):
                            keys[arm, f"s2_{regime}_{suffix}", sid] = answer
    n = len(test[1])
    for i, (d, t) in enumerate(zip(test[1], test[2], strict=True)):
        sid = d["sample_id"] + "/" + t["sample_id"]
        for arm in ARMS[1:]:
            keys[arm, "3S-A", sid] = (d if i < n // 2 else t)["answer_idx"]
            keys[arm, "3S-B", sid] = composition_answer(seed, i)
            if cfg["method"]["counterfactual_dream"]["track_conflict"]:
                keys[arm, "alert_clean", t["sample_id"]] = t["sample_id"]
                keys[arm, "alert_mismatch", t["sample_id"]] = test[2][(i + n // 2) % n]["sample_id"]
    return keys


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_unit_vector(vec, field_name: str, expected_len: int | None = None) -> list[float]:
    if not isinstance(vec, list) or len(vec) == 0:
        raise ValueError(f"Missing or empty required vector telemetry '{field_name}'")
    if expected_len is not None and len(vec) != expected_len:
        raise ValueError(f"Length mismatch on '{field_name}': {len(vec)} != {expected_len}")
    out = []
    for item in vec:
        if not _number(item) or not (0.0 <= float(item) <= 1.0):
            raise ValueError(f"Out-of-bounds [0, 1] entry in '{field_name}': {item!r}")
        out.append(float(item))
    return out


def _recompute_expected_wake(
    row: dict,
    dorm_cfg: dict,
    *,
    expected_rule: str,
    expected_need_mode: str,
    dynamic: bool,
    parent_weights: list[float] | None = None,
    expected_floor_mode: str = "fixed_absolute",
) -> tuple[bool, str]:
    """Consistency verification of logged wake routing against resolved arm plan."""
    if expected_rule not in ("fault_safe_utility", "legacy_or"):
        raise ValueError(f"Invalid expected wake_rule from arm plan: {expected_rule}")
    if expected_need_mode not in ("global_mean", "min_global_q_low"):
        raise ValueError(f"Invalid expected wake_need_mode from arm plan: {expected_need_mode}")
    if row.get("wake_rule") != expected_rule:
        raise ValueError(f"Prediction wake_rule {row.get('wake_rule')!r} disagrees with arm plan {expected_rule!r}")
    logged_need_mode = row.get("wake_need_mode", "global_mean")
    if logged_need_mode != expected_need_mode:
        raise ValueError(
            f"Prediction wake_need_mode {logged_need_mode!r} disagrees with arm plan {expected_need_mode!r}"
        )

    surprise = float(row["surprise"])
    tau = float(row["wake_threshold"])
    p_rgb_int = float(row["p_rgb_intrinsic"])
    p_aux_int = float(row["p_aux_intrinsic"])
    a_aux = float(row["peer_agreement_aux"])
    a_gated_row = float(row["a_aux_gated"])
    p_safe_row = float(row["p_aux_safe"])
    util_row = float(row["utility_score"])

    for name_f, val_f in (
        ("p_rgb_intrinsic", p_rgb_int),
        ("p_aux_intrinsic", p_aux_int),
        ("peer_agreement_aux", a_aux),
        ("a_aux_gated", a_gated_row),
        ("p_aux_safe", p_safe_row),
    ):
        if not (0.0 <= val_f <= 1.0):
            raise ValueError(f"Out-of-bounds [0, 1] wake telemetry {name_f}={val_f}")
    if surprise < -1e-6 or util_row < -1e-6 or tau < 0.0:
        raise ValueError("Negative surprise, utility_score, or wake_threshold")

    q_rgb_low = row.get("p_rgb_token_q")
    if expected_need_mode == "min_global_q_low":
        if not _number(q_rgb_low) or not (0.0 <= float(q_rgb_low) <= 1.0):
            raise ValueError(f"Missing or out-of-bounds p_rgb_token_q under min_global_q_low: {q_rgb_low!r}")
        q_rgb_low = float(q_rgb_low)
        pr_eff_ref = min(p_rgb_int, q_rgb_low)
    else:
        if q_rgb_low is not None:
            if not _number(q_rgb_low) or not (0.0 <= float(q_rgb_low) <= 1.0):
                raise ValueError(f"Invalid optional p_rgb_token_q: {q_rgb_low!r}")
            q_rgb_low = float(q_rgb_low)
        pr_eff_ref = p_rgb_int

    if "p_rgb_effective" in row and row["p_rgb_effective"] is not None:
        if not _number(row["p_rgb_effective"]) or abs(float(row["p_rgb_effective"]) - pr_eff_ref) > 1e-5:
            raise ValueError("Recomputed p_rgb_effective disagrees with logged routing record")

    a_gated_ref, p_safe_ref, util_ref = compute_fault_safe_utility(
        p_rgb_int,
        p_aux_int,
        a_aux,
        max(0.0, surprise),
        float(dorm_cfg["utility_surprise_beta"]),
        q_rgb_low=q_rgb_low,
        wake_need_mode=expected_need_mode,
    )
    if (abs(a_gated_row - a_gated_ref) > 1e-5
            or abs(p_safe_row - p_safe_ref) > 1e-5
            or abs(util_row - util_ref) > 1e-5):
        raise ValueError("Recomputed a_aux_gated, p_aux_safe, or utility_score disagrees with logged routing record")

    rgb_thresh = float(dorm_cfg["rgb_reliability_wake_thresh"])
    if expected_rule == "legacy_or":
        w_src = row.get("weights") if row.get("weights") is not None else parent_weights
        if not isinstance(w_src, list) or not w_src or not _number(w_src[0]):
            raise ValueError("Missing valid RGB reliability weight for legacy_or wake verification")
        pi_rgb_fused = float(w_src[0])
        if pi_rgb_fused < rgb_thresh:
            awake, reason = True, "legacy_wake_low_rgb"
        elif surprise > tau:
            awake, reason = True, "legacy_wake_surprise"
        else:
            awake, reason = False, "legacy_dormant_clean"
    else:
        cfg_floor = float(dorm_cfg["aux_safety_floor"])
        logged_floor = row.get("effective_aux_safety_floor")
        if logged_floor is not None:
            if not _number(logged_floor) or not (0.0 < float(logged_floor) <= 1.0):
                raise ValueError(f"Invalid effective_aux_safety_floor: {logged_floor!r}")
            floor = float(logged_floor)
            if expected_floor_mode != "anchor_relative" and abs(floor - cfg_floor) > 1e-6:
                raise ValueError(
                    f"effective_aux_safety_floor {floor} disagrees with fixed aux_safety_floor {cfg_floor}"
                )
        else:
            if expected_floor_mode == "anchor_relative":
                raise ValueError("Missing mandatory effective_aux_safety_floor under anchor_relative mode")
            floor = cfg_floor
        if p_safe_ref < floor:
            awake = False
            reason = "dormant_both_unreliable" if p_rgb_int < rgb_thresh else "dormant_aux_unsafe"
        elif util_ref >= tau:
            awake = True
            reason = "wake_rgb_degraded" if pr_eff_ref < rgb_thresh else "wake_complement_surprise"
        else:
            awake = False
            reason = "dormant_clean"

    if not dynamic:
        return True, "fixed_active"
    return awake, reason


def aggregate(rows, splits, cfg, seed, arms=None):
    resolved_arms = resolve_arms(cfg)
    if arms is not None and list(arms) != resolved_arms:
        raise ValueError("Caller-supplied arm plan disagrees with resolve_arms(cfg)")
    expected = _expected(splits, cfg, seed)
    plan = {a["name"]: a for a in resolved_arms}
    dorm_cfg = cfg["method"]["dormancy"]
    rel_cfg = cfg["method"]["log_reliability"]
    eval_cfg = cfg["eval"]
    pos_mask_th = float(eval_cfg["token_mask_pos_thresh"])
    neg_mask_th = float(eval_cfg["token_mask_neg_thresh"])
    bad_attn_th = float(eval_cfg["attn_bad_region_mask_thresh"])
    q_wake_alpha = float(dorm_cfg["wake_rgb_token_quantile"])
    layer_gamma = float(rel_cfg["init_layer_gamma"])
    min_eps = float(rel_cfg["min_precision_eps"])
    s2_aligned = bool(cfg["datasets"]["stage2_thermal"]["spatially_aligned_with_rgb"])
    k = dorm_cfg["active_tokens"]
    shell = dorm_cfg["shell_tokens"]
    stats = defaultdict(lambda: defaultdict(list))
    tok_by_probe = defaultdict(lambda: defaultdict(list))
    tok_labels = defaultdict(list)
    tok_anomalies = defaultdict(list)
    rgb_int_tok_labels = defaultdict(list)
    rgb_int_tok_anomalies = defaultdict(list)
    aux_fault_labels = defaultdict(list)
    aux_fault_anomalies = defaultdict(list)
    by_key, thresholds, surprises, rgb_q_seen = {}, {}, {}, {}
    stage_floors: dict[str, float] = {}
    aux_patch_counts: dict[tuple[str, str], int] = {}
    pending_shell_lens: list[tuple[tuple[str, str], int, tuple]] = []

    for row in rows:
        a, p, sid = key = (row["arm"], row["probe"], row["sample_id"])
        if key not in expected or key in by_key:
            raise ValueError(f"Unpaired or duplicate observation: {key}")
        wanted = expected[key]
        by_key[key] = row
        w = row["weights"]
        joint = p in ("3S-A", "3S-B")
        if not isinstance(w, list) or len(w) != (0 if a == "B0" else 3 if joint else 2) or not all(
                _number(v) and 0 <= v <= 1 for v in w):
            raise ValueError("Invalid reliability vector")
        if a != "B0" and not plan[a]["use_reliability"] and plan[a]["routing_mode"] != "pixel_luminance_3line":
            if any(value != 1.0 for value in w):
                raise ValueError("Non-neutral weights in a constant-score arm")
        if p.startswith("alert_"):
            if row["peer_id"] != wanted or not _number(row["surprise"]) or not -1e-5 <= row["surprise"] <= 2 + 1e-5:
                raise ValueError("Invalid conflict pairing")
            stats[a][p].append(alert_triggered(row, cfg))
            continue
        if type(row["answer"]) is not int or row["answer"] != wanted:
            raise ValueError("Gold answer disagrees with reference question")
        if a == "B0":
            allowed = {0}
        elif joint:
            jr = row.get("joint_routing")
            if not isinstance(jr, dict) or not {"s1", "s2"}.issubset(jr.keys()):
                raise ValueError(f"Missing or malformed joint_routing telemetry on {key}")
            dyn_joint = bool(plan[a]["use_dormancy"])
            use_tok_joint = bool(plan[a]["token_spatial_reliability"])
            expected_rule = plan[a]["wake_rule"] if plan[a]["use_dormancy"] else dorm_cfg["wake_rule"]
            expected_need_mode = (
                plan[a]["wake_need_mode"]
                if (plan[a]["use_dormancy"] and plan[a]["wake_need_mode"] != "none")
                else "global_mean"
            )
            exp_rgb_dim = int(plan[a]["rgb_token_descriptor_dim"])
            exp_aux_dim = int(plan[a]["aux_token_descriptor_dim"])
            if row.get("rgb_token_desc_dim") != exp_rgb_dim or row.get("aux_token_desc_dim") != exp_aux_dim:
                raise ValueError(
                    f"Descriptor schema mismatch on {key}: got {(row.get('rgb_token_desc_dim'), row.get('aux_token_desc_dim'))} "
                    f"!= expected {(exp_rgb_dim, exp_aux_dim)}"
                )
            total_expected_toks = 0
            stage_own_qs: dict[str, float] = {}
            for st_key, w_idx in (("s1", 1), ("s2", 2)):
                sub = jr[st_key]
                if not isinstance(sub, dict):
                    raise ValueError(f"Invalid joint_routing[{st_key}] on {key}")
                if sub.get("rgb_token_desc_dim") != exp_rgb_dim or sub.get("aux_token_desc_dim") != exp_aux_dim:
                    raise ValueError(f"Joint stage descriptor schema mismatch on {key}:{st_key}")
                sub_u, sub_tau = sub.get("surprise"), sub.get("wake_threshold")
                if not all(_number(v) and -1e-5 <= v <= 4 + 1e-5 for v in (sub_u, sub_tau)):
                    raise ValueError(f"Missing or invalid joint routing surprise/threshold on {key}:{st_key}")
                if thresholds.setdefault(f"{a}:{st_key}", sub_tau) != sub_tau:
                    raise ValueError(f"Joint wake_threshold disagrees with stage threshold on {key}:{st_key}")
                for req_field in (
                    "p_rgb_intrinsic",
                    "p_aux_intrinsic",
                    "peer_agreement_aux",
                    "a_aux_gated",
                    "p_aux_safe",
                    "utility_score",
                ):
                    if not _number(sub.get(req_field)):
                        raise ValueError(f"Missing joint routing telemetry field {req_field} on {key}:{st_key}")
                if not use_tok_joint:
                    if (
                        sub.get("p_rgb_token_q") is not None
                        or sub.get("rgb_token_pi_intrinsic") is not None
                        or sub.get("aux_routed_token_pi") is not None
                        or sub.get("aux_shell_patch_pi") is not None
                    ):
                        raise ValueError(f"Scalar arm {a} unexpectedly logged token vectors/q25 on {key}:{st_key}")
                else:
                    sub_rint = _validate_unit_vector(sub.get("rgb_token_pi_intrinsic"), "rgb_token_pi_intrinsic")
                    if expected_need_mode == "min_global_q_low":
                        if not _number(sub.get("p_rgb_token_q")) or not _number(sub.get("q_rgb_stage_own")):
                            raise ValueError(f"Missing required q_rgb_stage_own / p_rgb_token_q on {key}:{st_key}")
                        exp_own_q = float(np.quantile(np.asarray(sub_rint, dtype=np.float32), q_wake_alpha))
                        if abs(float(sub["q_rgb_stage_own"]) - exp_own_q) > 1e-5:
                            raise ValueError(
                                f"Joint q_rgb_stage_own {sub['q_rgb_stage_own']} disagrees with "
                                f"quantile({q_wake_alpha})={exp_own_q} on {key}:{st_key}"
                            )
                        stage_own_qs[st_key] = exp_own_q
                if sub.get("effective_aux_safety_floor") is not None:
                    sf_val = float(sub["effective_aux_safety_floor"])
                    if abs(stage_floors.setdefault(f"{a}:{st_key}", sf_val) - sf_val) > 1e-6:
                        raise ValueError(f"Joint effective_aux_safety_floor drift on {key}:{st_key}")
                sub_awake, sub_reason = _recompute_expected_wake(
                    sub,
                    dorm_cfg,
                    expected_rule=expected_rule,
                    expected_need_mode=expected_need_mode,
                    dynamic=dyn_joint,
                    parent_weights=w,
                    expected_floor_mode=str(plan[a].get("aux_safety_floor_mode", "fixed_absolute")),
                )
                if sub.get("wake_reason") != sub_reason:
                    raise ValueError(
                        f"Joint wake reason mismatch on {key}:{st_key}: {sub.get('wake_reason')} != {sub_reason}"
                    )
                exp_sub_k = k if (not dyn_joint or sub_awake) else shell
                if sub.get("selected_tokens") != exp_sub_k:
                    raise ValueError(
                        f"Joint selected_tokens mismatch on {key}:{st_key}: {sub.get('selected_tokens')} != {exp_sub_k}"
                    )
                if use_tok_joint:
                    d_id, t_id = sid.split("/", 1) if "/" in sid else (sid, sid)
                    joint_sub_sid = d_id if st_key == "s1" else t_id
                    sub_apc = sub.get("aux_patch_count")
                    if sub_apc is not None:
                        if type(sub_apc) is not int or sub_apc < shell:
                            raise ValueError(
                                f"Joint aux_patch_count {sub_apc} invalid on {key}:{st_key}"
                            )
                        if aux_patch_counts.setdefault((st_key, joint_sub_sid), sub_apc) != sub_apc:
                            raise ValueError(f"Joint aux_patch_count disagrees with stage patch grid on {key}:{st_key}")
                        exp_joint_patch_len = sub_apc
                    else:
                        exp_joint_patch_len = len(sub_rint)
                    sub_art = _validate_unit_vector(
                        sub.get("aux_routed_token_pi"), "aux_routed_token_pi", expected_len=exp_sub_k
                    )
                    if exp_sub_k == shell:
                        sub_shell_p = _validate_unit_vector(
                            sub.get("aux_shell_patch_pi"), "aux_shell_patch_pi", expected_len=exp_joint_patch_len
                        )
                        pending_shell_lens.append(((st_key, joint_sub_sid), len(sub_shell_p), key))
                    else:
                        if sub.get("aux_shell_patch_pi") is not None:
                            raise ValueError(f"Unexpected aux_shell_patch_pi on active joint stream {key}:{st_key}")
                        sub_shell_p = None
                else:
                    sub_art = None
                    sub_shell_p = None
                total_expected_toks += exp_sub_k
                if (plan[a]["use_reliability"]
                        and plan[a]["use_dormancy"]
                        and expected_rule == "fault_safe_utility"):
                    max_allowed_pa = max(min_eps, float(sub["p_aux_safe"])) + 1e-5
                    if float(w[w_idx]) > max_allowed_pa:
                        raise ValueError(
                            f"Joint auxiliary decoder precision {w[w_idx]} exceeds fault-safe cap "
                            f"{sub['p_aux_safe']} on {key}:{st_key}"
                        )
                    if sub_art is not None and max(sub_art) > max_allowed_pa:
                        raise ValueError(
                            f"Joint auxiliary token precision max={max(sub_art)} exceeds fault-safe cap "
                            f"{sub['p_aux_safe']} on {key}:{st_key}"
                        )
                    if sub_shell_p is not None and max(sub_shell_p) > max_allowed_pa:
                        raise ValueError(
                            f"Joint dormant shell patch weight max={max(sub_shell_p)} exceeds fault-safe cap "
                            f"{sub['p_aux_safe']} on {key}:{st_key}"
                        )
            if expected_need_mode == "min_global_q_low" and use_tok_joint:
                exp_joint_q = 0.5 * (stage_own_qs["s1"] + stage_own_qs["s2"])
                for st_key in ("s1", "s2"):
                    if abs(float(jr[st_key]["p_rgb_token_q"]) - exp_joint_q) > 1e-5:
                        raise ValueError(
                            f"Joint p_rgb_token_q {jr[st_key]['p_rgb_token_q']} disagrees with two-stage heuristic "
                            f"mean {exp_joint_q} on {key}:{st_key}"
                        )
            allowed = {total_expected_toks}
        else:
            parts = p.split("_")
            stage = parts[0]
            if p.startswith(f"{stage}_local_glare"):
                condition = "local_glare"
            elif p.startswith(f"{stage}_raw_fault"):
                condition = "raw_fault"
            else:
                condition = parts[1]
            value, tau = row.get("surprise"), row.get("wake_threshold")
            if not all(_number(v) and -1e-5 <= v <= 4 + 1e-5 for v in (value, tau)):
                raise ValueError("Missing or invalid routing evidence")
            for req_field in (
                "p_rgb_intrinsic",
                "p_aux_intrinsic",
                "peer_agreement_aux",
                "a_aux_gated",
                "p_aux_safe",
                "utility_score",
            ):
                if not _number(row.get(req_field)):
                    raise ValueError(f"Missing or non-finite / routing telemetry field: {req_field}")
            if row.get("selected_tokens") != row.get("tokens"):
                raise ValueError("selected_tokens does not match tokens")

            phase = "before" if (plan[a]["shared_resampler"] and p.endswith("_before")) else "final"
            if (thresholds.setdefault(f"{a}:{stage}", tau) != tau
                    or surprises.setdefault((a, sid, stage, condition, phase), value) != value):
                raise ValueError("Routing evidence changed across paired inputs")

            is_fixed_probe = any(p.endswith(suf) for suf in ("_fixed", "_fixed_swap", "_tokfixed", "_tokperm"))
            is_full_swap = p.endswith("_swap") and not p.endswith("_fixed_swap")
            dynamic = bool(plan[a]["use_dormancy"] and not is_fixed_probe)
            expected_rule = plan[a]["wake_rule"] if plan[a]["use_dormancy"] else dorm_cfg["wake_rule"]
            expected_need_mode = (
                plan[a]["wake_need_mode"]
                if (plan[a]["use_dormancy"] and plan[a]["wake_need_mode"] != "none")
                else "global_mean"
            )
            if not plan[a]["token_spatial_reliability"] and row.get("p_rgb_token_q") is not None:
                raise ValueError(f"Scalar arm {a} unexpectedly logged p_rgb_token_q on {key}")
            if expected_need_mode == "min_global_q_low":
                if not is_full_swap or row.get("rgb_token_pi_intrinsic") is not None:
                    q_val = float(row["p_rgb_token_q"]) if _number(row.get("p_rgb_token_q")) else None
                    if q_val is None:
                        raise ValueError(f"Missing required p_rgb_token_q on {key}")
                    if rgb_q_seen.setdefault((a, sid, stage, condition, phase), q_val) != q_val:
                        raise ValueError(f"p_rgb_token_q changed across paired inputs on {key}")

            if row.get("effective_aux_safety_floor") is not None and not p.endswith("_before"):
                sf_val = float(row["effective_aux_safety_floor"])
                if abs(stage_floors.setdefault(f"{a}:{stage}", sf_val) - sf_val) > 1e-6:
                    raise ValueError(f"effective_aux_safety_floor drift within stage on {key}")
            awake, expected_reason = _recompute_expected_wake(
                row,
                dorm_cfg,
                expected_rule=expected_rule,
                expected_need_mode=expected_need_mode,
                dynamic=dynamic,
                parent_weights=w,
                expected_floor_mode=str(plan[a].get("aux_safety_floor_mode", "fixed_absolute")),
            )
            if row.get("wake_reason") != expected_reason:
                raise ValueError(f"Wake reason mismatch on {key}: {row.get('wake_reason')} != {expected_reason}")
            if (plan[a]["use_reliability"]
                    and plan[a]["use_dormancy"]
                    and expected_rule == "fault_safe_utility"
                    and not is_full_swap
                    and not p.endswith("_fixed_swap")):
                max_allowed_pa = max(min_eps, float(row["p_aux_safe"])) + 1e-5
                if float(w[1]) > max_allowed_pa:
                    raise ValueError(
                        f"Auxiliary decoder precision {w[1]} exceeds fault-safe cap {row['p_aux_safe']} on {key}"
                    )
            allowed = {k if awake else shell}

            if p in ("s1_clean", "s2_clean"):
                stats[a][p + "_aux_token_reduction"].append(1.0 - row["tokens"] / k)
                stats[a]["clean_wake_rate"].append(float(row["tokens"] == k))
                stats[a]["mean_aux_tokens_clean"].append(float(row["tokens"]))
            elif p in ("s1_raw_fault", "s2_raw_fault"):
                stats[a]["false_wake_rate_raw_fault"].append(float(row["tokens"] == k))
                stats[a]["false_wake_rate_all_fault"].append(float(row["tokens"] == k))
            elif p in ("s1_fault", "s2_fault"):
                stats[a]["false_wake_rate_feat_fault"].append(float(row["tokens"] == k))
                stats[a]["false_wake_rate_all_fault"].append(float(row["tokens"] == k))
            elif p in ("s1_dark", "s1_glare", "s2_dark", "s2_glare"):
                stats[a]["missed_wake_rate_degraded"].append(float(row["tokens"] != k))
                pr_s = max(min_eps, float(w[0]))
                pa_s = max(min_eps, float(w[1]))
                stats[a]["degraded_sdpa_log_ratio_nats"].append(layer_gamma * math.log(pa_s / pr_s))
            elif p in ("s1_local_glare", "s2_local_glare"):
                stats[a]["missed_wake_rate_local_glare"].append(float(row["tokens"] != k))

            use_tok_arm = bool(plan[a]["token_spatial_reliability"])
            exp_rgb_dim = int(plan[a]["rgb_token_descriptor_dim"])
            exp_aux_dim = int(plan[a]["aux_token_descriptor_dim"])
            if row.get("rgb_token_desc_dim") != exp_rgb_dim or row.get("aux_token_desc_dim") != exp_aux_dim:
                raise ValueError(
                    f"Descriptor schema mismatch on {key}: got {(row.get('rgb_token_desc_dim'), row.get('aux_token_desc_dim'))} "
                    f"!= expected {(exp_rgb_dim, exp_aux_dim)}"
                )
            uses_tok_vec_probe = bool(
                use_tok_arm and not is_full_swap and not p.endswith("_fixed") and not p.endswith("_fixed_swap")
            )
            r_tpi_int_any = None
            r_tpi_int = None
            if use_tok_arm and (not is_full_swap or row.get("rgb_token_pi_intrinsic") is not None):
                r_tpi_int_any = _validate_unit_vector(row.get("rgb_token_pi_intrinsic"), "rgb_token_pi_intrinsic")
                if expected_need_mode == "min_global_q_low":
                    exp_q_any = float(np.quantile(np.asarray(r_tpi_int_any, dtype=np.float32), q_wake_alpha))
                    if abs(float(row["p_rgb_token_q"]) - exp_q_any) > 1e-5:
                        raise ValueError(
                            f"Logged p_rgb_token_q {row['p_rgb_token_q']} disagrees with "
                            f"quantile({q_wake_alpha})={exp_q_any} of rgb_token_pi_intrinsic on {key}"
                        )
            else:
                if row.get("rgb_token_pi_intrinsic") is not None:
                    raise ValueError(f"Unexpected rgb_token_pi_intrinsic on {key}")

            row_apc = row.get("aux_patch_count")
            if row_apc is not None:
                if type(row_apc) is not int or row_apc < shell:
                    raise ValueError(f"Invalid aux_patch_count {row_apc} on {key}")
                if aux_patch_counts.setdefault((stage, sid), row_apc) != row_apc:
                    raise ValueError(f"aux_patch_count {row_apc} drifted across probes for {(stage, sid)} on {key}")

            if uses_tok_vec_probe:
                exp_pair_patch_len = int(row_apc) if row_apc is not None else None
                a_rtpi = _validate_unit_vector(
                    row.get("aux_routed_token_pi"), "aux_routed_token_pi", expected_len=int(row["tokens"])
                )
                if int(row["tokens"]) == shell:
                    a_shell_pi = _validate_unit_vector(
                        row.get("aux_shell_patch_pi"), "aux_shell_patch_pi", expected_len=exp_pair_patch_len
                    )
                    pending_shell_lens.append(((stage, sid), len(a_shell_pi), key))
                else:
                    if row.get("aux_shell_patch_pi") is not None:
                        raise ValueError(f"Unexpected aux_shell_patch_pi on active-budget row {key}")
                    a_shell_pi = None
                if (
                    plan[a]["use_reliability"]
                    and plan[a]["use_dormancy"]
                    and expected_rule == "fault_safe_utility"
                ):
                    max_allowed_tok_pa = max(min_eps, float(row["p_aux_safe"])) + 1e-5
                    if max(a_rtpi) > max_allowed_tok_pa:
                        raise ValueError(
                            f"Auxiliary token precision max={max(a_rtpi)} exceeds fault-safe cap "
                            f"{row['p_aux_safe']} on {key}"
                        )
                    if a_shell_pi is not None and max(a_shell_pi) > max_allowed_tok_pa:
                        raise ValueError(
                            f"Dormant shell patch weight max={max(a_shell_pi)} exceeds fault-safe cap "
                            f"{row['p_aux_safe']} on {key}"
                        )
            else:
                if row.get("aux_routed_token_pi") is not None or row.get("aux_shell_patch_pi") is not None:
                    raise ValueError(f"Unexpected aux_routed_token_pi / aux_shell_patch_pi on {key}")

            if p in (
                "s1_local_glare",
                "s2_local_glare",
                "s1_local_glare_tokfixed",
                "s2_local_glare_tokfixed",
                "s1_local_glare_tokperm",
                "s2_local_glare_tokperm",
            ):
                m_mass = _validate_unit_vector(row.get("modality_attn_mass"), "modality_attn_mass", expected_len=2)
                if sum(m_mass) > 1.0 + 1e-4:
                    raise ValueError(f"modality_attn_mass sum exceeds 1.0 on {key}: {m_mass}")
                r_tmass = _validate_unit_vector(row.get("rgb_token_attn_mass"), "rgb_token_attn_mass")
                if abs(sum(r_tmass) - m_mass[0]) > 1e-3:
                    raise ValueError(f"rgb_token_attn_mass sum disagrees with modality_attn_mass[0] on {key}")
                if use_tok_arm:
                    r_tpi = _validate_unit_vector(row.get("rgb_token_pi"), "rgb_token_pi", expected_len=len(r_tmass))
                    r_tpi_int = _validate_unit_vector(
                        row.get("rgb_token_pi_intrinsic"), "rgb_token_pi_intrinsic", expected_len=len(r_tmass)
                    )
                    if not p.endswith("_tokperm"):
                        if p.startswith("s2_") and not s2_aligned:
                            if any(abs(u - v) > 1e-6 for u, v in zip(r_tpi, r_tpi_int, strict=True)):
                                raise ValueError(f"Unaligned Stage-2 rgb_token_pi differs from intrinsic vector on {key}")
                    if expected_need_mode == "min_global_q_low":
                        expected_q = float(np.quantile(np.asarray(r_tpi_int, dtype=np.float32), q_wake_alpha))
                        if abs(float(row["p_rgb_token_q"]) - expected_q) > 1e-5:
                            raise ValueError(
                                f"Logged p_rgb_token_q {row['p_rgb_token_q']} disagrees with "
                                f"quantile({q_wake_alpha})={expected_q} of rgb_token_pi_intrinsic on {key}"
                            )
                    if p.endswith("_tokperm"):
                        perm_ord = row.get("rgb_token_perm_order")
                        if (not isinstance(perm_ord, list)
                                or len(perm_ord) != len(r_tpi)
                                or any(type(idx) is not int for idx in perm_ord)
                                or sorted(perm_ord) != list(range(len(r_tpi)))):
                            raise ValueError(f"Missing or invalid rgb_token_perm_order on {key}")
                else:
                    if (
                        row.get("rgb_token_pi") is not None
                        or row.get("rgb_token_pi_intrinsic") is not None
                        or row.get("rgb_token_perm_order") is not None
                    ):
                        raise ValueError(f"Scalar arm {a} unexpectedly logged spatial token vector on {key}")

                if p in ("s1_local_glare", "s2_local_glare"):
                    g_mask = _validate_unit_vector(
                        row.get("glare_token_mask"), "glare_token_mask", expected_len=len(r_tmass)
                    )
                    stats[a]["local_glare_rgb_attn_mass"].append(m_mass[0])
                    stats[a]["local_glare_aux_attn_mass"].append(m_mass[1])
                    bad_mass = sum(mv for gm, mv in zip(g_mask, r_tmass, strict=True) if gm >= bad_attn_th)
                    good_mass = sum(mv for gm, mv in zip(g_mask, r_tmass, strict=True) if gm < bad_attn_th)
                    stats[a]["rgb_bad_region_attn_mass"].append(bad_mass)
                    stats[a]["rgb_good_region_attn_mass"].append(good_mass)
                    if use_tok_arm:
                        for gm, pi_v, pi_int_v in zip(g_mask, r_tpi, r_tpi_int, strict=True):
                            if gm >= pos_mask_th or gm <= neg_mask_th:
                                lbl = 1 if gm >= pos_mask_th else 0
                                tok_labels[a].append(lbl)
                                tok_anomalies[a].append(1.0 - pi_v)
                                rgb_int_tok_labels[a].append(lbl)
                                rgb_int_tok_anomalies[a].append(1.0 - pi_int_v)

            if p in ("s1_raw_fault", "s2_raw_fault"):
                f_mask = _validate_unit_vector(row.get("raw_fault_token_mask"), "raw_fault_token_mask")
                if aux_patch_counts.setdefault((stage, sid), len(f_mask)) != len(f_mask):
                    raise ValueError(f"aux_patch_count disagrees with raw_fault_token_mask length {len(f_mask)} on {key}")
                if use_tok_arm:
                    a_tpi = _validate_unit_vector(
                        row.get("aux_token_pi"), "aux_token_pi", expected_len=len(f_mask)
                    )
                    for fm, pi_v in zip(f_mask, a_tpi, strict=True):
                        if fm >= pos_mask_th or fm <= neg_mask_th:
                            aux_fault_labels[a].append(1 if fm >= pos_mask_th else 0)
                            aux_fault_anomalies[a].append(1.0 - pi_v)
                else:
                    if row.get("aux_token_pi") is not None:
                        raise ValueError(f"Scalar arm {a} unexpectedly logged aux_token_pi on {key}")

        if type(row["tokens"]) is not int or row["tokens"] not in allowed:
            raise ValueError(f"Token count {row['tokens']} disagrees with arm allowed {allowed} on {key}")
        scores = row["logits"]
        if not isinstance(scores, list) or len(scores) != 4 or not all(_number(v) for v in scores):
            raise ValueError("Invalid logits")
        stats[a][p].append(max(range(4), key=scores.__getitem__) == wanted)

    if len(by_key) != len(expected):
        raise ValueError(f"Missing paired observations: {len(expected) - len(by_key)}")
    for st_sid, sh_len, sh_key in pending_shell_lens:
        if st_sid not in aux_patch_counts or sh_len != aux_patch_counts[st_sid]:
            raise ValueError(
                f"aux_shell_patch_pi length {sh_len} disagrees with stage aux patch grid "
                f"{aux_patch_counts.get(st_sid)} on {sh_key}"
            )
    for (a, p, sid), row in by_key.items():
        if p.endswith("_fixed") and row["weights"] != by_key[a, p.removesuffix("_fixed"), sid]["weights"]:
            raise ValueError("Fixed budget probe must preserve original weights")
        if p.endswith("_tokfixed"):
            norm_row = by_key[a, p.removesuffix("_tokfixed"), sid]
            if row["weights"] != norm_row["weights"]:
                raise ValueError("Spatial token fixed-budget probe must preserve original scalar weights")
            if row["tokens"] != k:
                raise ValueError("tokfixed must use fixed active_tokens budget")
        if p.endswith("_tokperm"):
            tf_row = by_key[a, p.removesuffix("_tokperm") + "_tokfixed", sid]
            if row["weights"] != tf_row["weights"] or row["tokens"] != tf_row["tokens"]:
                raise ValueError("Spatial token permutation probe must preserve tokfixed budget and scalar weights")
            if plan[a]["token_spatial_reliability"]:
                base_vec = tf_row["rgb_token_pi"]
                perm_vec = row["rgb_token_pi"]
                if len(base_vec) != len(perm_vec):
                    raise ValueError("tokperm rgb_token_pi length disagrees with tokfixed")
                expected_order = [
                    int(i) for i in spatial_token_permutation_order(np.asarray(base_vec, dtype=np.float32)).tolist()
                ]
                if row.get("rgb_token_perm_order") != expected_order:
                    raise ValueError("tokperm rgb_token_perm_order disagrees with pre-registered rank reversal")
                expected_perm_vec = [base_vec[i] for i in expected_order]
                if any(abs(u - v) > 1e-6 for u, v in zip(perm_vec, expected_perm_vec, strict=True)):
                    raise ValueError("tokperm rgb_token_pi disagrees with pre-registered permutation of tokfixed")
        if p.endswith("_swap"):
            if row["weights"] != by_key[a, p.removesuffix("_swap"), sid]["weights"][::-1]:
                raise ValueError("Weight swap did not execute as specified")

    results = {}
    for arm in ARMS:
        s = {key: fmean(vals) for key, vals in stats[arm].items()}
        results[arm] = s
        if arm == "B0":
            continue
        s["s1_after_s1_degraded"] = fmean([s["s1_dark_before"], s["s1_glare_before"], s["s1_local_glare_before"]])
        s["s1_post_s2_degraded"] = fmean([s["s1_dark"], s["s1_glare"], s["s1_local_glare"]])
        s["s1_after_s1_all"] = fmean(s[f"s1_{r}_before"] for r in PAIR_REGIMES)
        s["s1_post_s2_all"] = fmean(s[f"s1_{r}"] for r in PAIR_REGIMES)
        s["s1_clean_forgetting"] = max(0.0, s["s1_clean_before"] - s["s1_clean"])
        s["s1_degraded_forgetting"] = max(0.0, s["s1_after_s1_degraded"] - s["s1_post_s2_degraded"])
        s["s1_signed_loss"] = s["s1_after_s1_all"] - s["s1_post_s2_all"]
        s["s1_forgetting_fullframe"] = max(max(0.0, s[f"s1_{r}_before"] - s[f"s1_{r}"]) for r in FULLFRAME_PAIR_REGIMES)
        s["s1_forgetting"] = max(max(0.0, s[f"s1_{r}_before"] - s[f"s1_{r}"]) for r in PAIR_REGIMES)

        s["degraded_fullframe_overall"] = fmean(s[x] for x in ("s1_dark", "s1_glare", "s2_dark", "s2_glare"))
        s["local_glare_overall"] = fmean([s["s1_local_glare"], s["s2_local_glare"]])
        s["degraded_overall"] = fmean(
            s[x] for x in ("s1_dark", "s1_glare", "s1_local_glare", "s2_dark", "s2_glare", "s2_local_glare")
        )
        s["glare_fullframe_overall"] = fmean([s["s1_glare"], s["s2_glare"]])
        s["glare_overall"] = fmean([s["s1_glare"], s["s1_local_glare"], s["s2_glare"], s["s2_local_glare"]])
        s["raw_fault_overall"] = fmean([s["s1_raw_fault"], s["s2_raw_fault"]])
        s["feat_fault_overall"] = fmean([s["s1_fault"], s["s2_fault"]])
        s["zeroshot_3sensor"] = fmean([s["3S-A"], s["3S-B"]])

        s["permutation_causal_drop"] = fmean(s[f"s2_{r}"] - s[f"s2_{r}_swap"] for r in FULLFRAME_SWAP_REGIMES)
        s["fixed_budget_swap_drop"] = fmean(s[f"s2_{r}_fixed"] - s[f"s2_{r}_fixed_swap"] for r in FULLFRAME_SWAP_REGIMES)
        s["fixed_budget_swap_drop_all_glare"] = fmean(s[f"s2_{r}_fixed"] - s[f"s2_{r}_fixed_swap"] for r in SWAP_REGIMES)
        s["spatial_token_perm_drop"] = fmean(
            s[f"s{st}_local_glare_tokfixed"] - s[f"s{st}_local_glare_tokperm"] for st in (1, 2)
        )
        s["max_diagnostic_causality_drop"] = max(s["fixed_budget_swap_drop"], s["spatial_token_perm_drop"])
        s["effective_causality_drop"] = s["max_diagnostic_causality_drop"]
        s["clean_aux_token_reduction"] = fmean([
            s["s1_clean_aux_token_reduction"],
            s["s2_clean_aux_token_reduction"],
        ])
        if plan[arm]["token_spatial_reliability"]:
            if not tok_labels[arm] or not rgb_int_tok_labels[arm] or not aux_fault_labels[arm]:
                raise ValueError(f"Spatial-token arm {arm} produced zero labeled token mask observations")
            auroc, auprc = _binary_auroc_auprc(tok_labels[arm], tok_anomalies[arm])
            int_auroc, int_auprc = _binary_auroc_auprc(rgb_int_tok_labels[arm], rgb_int_tok_anomalies[arm])
            f_auroc, f_auprc = _binary_auroc_auprc(aux_fault_labels[arm], aux_fault_anomalies[arm])
            s["token_reliability_auroc"] = auroc
            s["token_reliability_auprc"] = auprc
            s["rgb_intrinsic_token_auroc"] = int_auroc
            s["rgb_intrinsic_token_auprc"] = int_auprc
            s["aux_fault_token_auroc"] = f_auroc
            s["aux_fault_token_auprc"] = f_auprc
        else:
            s["token_reliability_auroc"] = None
            s["token_reliability_auprc"] = None
            s["rgb_intrinsic_token_auroc"] = None
            s["rgb_intrinsic_token_auprc"] = None
            s["aux_fault_token_auroc"] = None
            s["aux_fault_token_auprc"] = None

    ours = results["M1"]
    m1_spatial_active = bool(plan["M1"]["token_spatial_reliability"])
    verdict_2b = evaluate_2b_targets({
        "m1_degraded_acc": ours["degraded_fullframe_overall"],
        "b1_multiplicative_degraded_acc": results["B1"]["degraded_fullframe_overall"],
        "m1_glare_acc": ours["glare_fullframe_overall"],
        "b2_luminance_glare_acc": results["B2"]["glare_fullframe_overall"],
        "m1_permutation_causal_drop": ours["fixed_budget_swap_drop"],
        "m1_stage1_forgetting": ours["s1_forgetting_fullframe"],
        "m1_zeroshot_3sensor_acc": ours["zeroshot_3sensor"],
        "b3_isolated_zeroshot_3sensor_acc": results["B3"]["zeroshot_3sensor"],
        "m1_clean_aux_token_reduction": ours["clean_aux_token_reduction"],
    }, cfg["targets_2b"])
    verdict_spatial = evaluate_spatial_targets(
        {
            "m1_all_degraded_acc": ours["degraded_overall"],
            "b1_all_degraded_acc": results["B1"]["degraded_overall"],
            "m1_local_glare_acc": ours["local_glare_overall"],
            "b2_local_glare_acc": results["B2"]["local_glare_overall"],
            "m1_spatial_token_perm_drop": ours["spatial_token_perm_drop"],
            "m1_fault_false_wake_rate": ours["false_wake_rate_all_fault"],
            "m1_all_regime_forgetting": ours["s1_forgetting"],
        },
        cfg["targets_spatial"],
        spatial_token_active=m1_spatial_active,
    )
    return dict(
        results=results,
        target_checks=verdict_2b,
        targets_spatial=verdict_spatial,
        observations=len(expected),
        wake_thresholds=thresholds,
        method_variant=(
            f"LogRel:{dorm_cfg['wake_rule']}"
            f":need={plan['M1']['wake_need_mode']}"
            f":pool2d={cfg['method']['ortho_graft']['spatial_pool_2d']}"
            f":tok={m1_spatial_active}"
            f":phys_rgb={plan['M1']['use_patch_physics_rgb']}"
            f":phys_aux={plan['M1']['use_patch_physics_aux']}"
            f":cal={plan['M1']['use_calibration_split']}"
            f":sharp={plan['M1']['use_routing_sharpen']}"
        ),
        group_verified=all(v["group_verified"] for v in splits.values()),
        three_sensor_evidence="independent_scene_probes",
        publication_ready=False,
    )


def _expected_octosense(splits, cfg):
    n_tr, n_te, _ = resolve_stage_budget(cfg)
    octob = cfg["octosense_benchmark"]
    use_ext_calib = octob.get("calibration_pool_mode", "internal_stage_split") == "external_disjoint_train_bags"
    if use_ext_calib:
        expected_counts = dict(
            train=n_tr,
            calib_fit=int(octob["external_calib_fit_samples"]),
            calib_eval=int(octob["external_calib_eval_samples"]),
            test=n_te,
        )
    else:
        expected_counts = dict(train=n_tr, test=n_te)
    if set(splits) != {"depth", "thermal"}:
        raise ValueError("OctoSense requires both depth and thermal split manifests")
    max_kw = int(octob["max_distractor_keyword_overlap"])
    sync_limits = {
        "depth": float(octob["max_rgb_lidar_sync_ms"]),
        "thermal": float(octob["max_ir_rgb_sync_ms"]),
    }
    test = {}
    non_test_group_tokens = {}
    test_group_tokens = {}
    for stage, name in enumerate(("depth", "thermal"), 1):
        info = verify_split_manifest(
            splits[name],
            require_groups=True,
            max_keyword_overlap=max_kw,
            max_sync_residual_ms=sync_limits[name],
        )
        if not info["group_verified"] or info["counts"] != expected_counts or info["samples"][0]["modality"] != name:
            raise ValueError(f"OctoSense split manifest verification failed on {name}")
        non_te_s = [s for s in info["samples"] if s["split"] != "test"]
        te_s = [s for s in info["samples"] if s["split"] == "test"]
        non_test_group_tokens[stage] = {
            tok
            for s in non_te_s
            for tok in (s["group_id"], *(s.get("group_ids") or {}).values())
        }
        test_group_tokens[stage] = {
            tok
            for s in te_s
            for tok in (s["group_id"], *(s.get("group_ids") or {}).values())
        }
        test[stage] = sorted(te_s, key=lambda r: str(r.get("frame_key", "")))

    if not non_test_group_tokens[1].isdisjoint(non_test_group_tokens[2]):
        raise ValueError("Split isolation violation: Stage-1 and Stage-2 adaptation/calibration bags overlap")
    if not (non_test_group_tokens[1] | non_test_group_tokens[2]).isdisjoint(
        test_group_tokens[1] | test_group_tokens[2]
    ):
        raise ValueError("OctoSense split leak: adaptation/calibration bags overlap test bags")

    keys = {}
    for stage, rows in test.items():
        for row in rows:
            sid, answer = row["sample_id"], row["answer_idx"]
            for reg_b0 in ("clean", "dark", "glare", "local_glare"):
                keys["B0", f"s{stage}_{reg_b0}", sid] = answer
            for arm in OCTOSENSE_ARMS[1:]:
                for regime in PAIR_REGIMES:
                    name = f"s{stage}_{regime}"
                    keys[arm, name, sid] = answer
                    if stage == 1:
                        keys[arm, name + "_before", sid] = answer
                keys[arm, f"s{stage}_local_glare_tokfixed", sid] = answer
                keys[arm, f"s{stage}_local_glare_tokperm", sid] = answer
                if stage == 2:
                    for regime in SWAP_REGIMES:
                        for suffix in ("swap", "fixed", "fixed_swap"):
                            keys[arm, f"s2_{regime}_{suffix}", sid] = answer

    n = len(test[1])
    both_hw_synced = bool(
        splits["depth"].get("hardware_sync_verified") and splits["thermal"].get("hardware_sync_verified")
    )
    for i, (d, t) in enumerate(zip(test[1], test[2], strict=True)):
        if (
            not d.get("frame_key")
            or d.get("frame_key") != t.get("frame_key")
            or d["group_id"] != t["group_id"]
            or d["question_sha256"] != t["question_sha256"]
            or d["answer_idx"] != t["answer_idx"]
            or d["rgb_sha256"] != t["rgb_sha256"]
        ):
            raise ValueError("OctoSense test splits are not 1:1 co-viewed same-scene triplets")
        if both_hw_synced:
            if (
                d.get("rgb_rectified") is not True
                or t.get("rgb_rectified") is not True
                or d.get("calib_sha256") != t.get("calib_sha256")
                or abs(float(d["t_rgb_sec"]) - float(t["t_rgb_sec"])) > 1.0e-6
            ):
                raise ValueError("Co-viewed OctoSense test triplet disagrees on RGB rectification or main-clock timestamp")
        fkey = str(d["frame_key"])
        for s_reg in SYNC_3S_REGIMES:
            keys["B0", s_reg, fkey] = d["answer_idx"]
            for arm in OCTOSENSE_ARMS[1:]:
                keys[arm, s_reg, fkey] = d["answer_idx"]
        for arm in OCTOSENSE_ARMS[1:]:
            if cfg["method"]["counterfactual_dream"]["track_conflict"]:
                keys[arm, "alert_clean", t["sample_id"]] = t["sample_id"]
                keys[arm, "alert_mismatch", t["sample_id"]] = test[2][(i + n // 2) % n]["sample_id"]
    return keys


def aggregate_octosense(
    rows,
    splits,
    cfg,
    seed,
    arms=None,
    *,
    calibration_diagnostics: dict | None = None,
):
    """Verify and aggregate OctoSense 8-arm hardware-synchronized same-scene tri-modal benchmark predictions."""
    resolved_arms = resolve_octosense_arms(cfg)
    if arms is not None and list(arms) != resolved_arms:
        raise ValueError("Caller-supplied OctoSense arm plan disagrees with resolve_octosense_arms(cfg)")
    expected = _expected_octosense(splits, cfg)
    plan = {a["name"]: a for a in resolved_arms}
    dorm_cfg = cfg["method"]["dormancy"]
    rel_cfg = cfg["method"]["log_reliability"]
    eval_cfg = cfg["eval"]
    pos_mask_th = float(eval_cfg["token_mask_pos_thresh"])
    neg_mask_th = float(eval_cfg["token_mask_neg_thresh"])
    bad_attn_th = float(eval_cfg["attn_bad_region_mask_thresh"])
    q_wake_alpha = float(dorm_cfg["wake_rgb_token_quantile"])
    layer_gamma = float(rel_cfg["init_layer_gamma"])
    min_eps = float(rel_cfg["min_precision_eps"])
    s2_aligned = bool(cfg["datasets"]["stage2_thermal"]["spatially_aligned_with_rgb"])
    k = int(dorm_cfg["active_tokens"])
    shell = int(dorm_cfg["shell_tokens"])

    stats = defaultdict(lambda: defaultdict(list))
    tok_by_probe = defaultdict(lambda: defaultdict(list))
    tok_labels = defaultdict(list)
    tok_anomalies = defaultdict(list)
    rgb_int_tok_labels = defaultdict(list)
    rgb_int_tok_anomalies = defaultdict(list)
    aux_fault_labels = defaultdict(list)
    aux_fault_anomalies = defaultdict(list)
    by_key, thresholds, surprises = {}, {}, {}
    stage_floors_octo: dict[str, float] = {}
    aux_patch_counts_octo: dict[tuple[str, str], int] = {}
    rgb_patch_counts_octo: dict[str, int] = {}

    for row in rows:
        a, p, sid = key = (row["arm"], row["probe"], row["sample_id"])
        if key not in expected or key in by_key:
            raise ValueError(f"Unpaired or duplicate OctoSense observation: {key}")
        wanted = expected[key]
        by_key[key] = row
        w = row["weights"]
        is_sync_3s = p in SYNC_3S_REGIMES
        if not isinstance(w, list) or len(w) != (0 if a == "B0" else 3 if is_sync_3s else 2) or not all(
            _number(v) and 0 <= v <= 1 for v in w
        ):
            raise ValueError(f"Invalid reliability vector on {key}")
        if a != "B0" and not plan[a]["use_reliability"] and plan[a]["routing_mode"] != "pixel_luminance_3line":
            if any(value != 1.0 for value in w):
                raise ValueError(f"Non-neutral weights in constant-score arm {a} on {key}")
        if p.startswith("alert_"):
            if row["peer_id"] != wanted or not _number(row["surprise"]) or not -1e-5 <= row["surprise"] <= 2 + 1e-5:
                raise ValueError(f"Invalid conflict pairing on {key}")
            stats[a][p].append(alert_triggered(row, cfg))
            continue
        if type(row["answer"]) is not int or row["answer"] != wanted:
            raise ValueError(f"Gold answer disagrees with reference question on {key}")

        is_p2f_arm = plan[a]["routing_mode"] == "p2f_prune"
        p2f_k = int(plan[a].get("p2f_budget_tokens", 0))
        has_rgb_tok = bool(plan[a]["rgb_token_descriptor_dim"] > 0)
        has_aux_tok = bool(plan[a]["aux_token_descriptor_dim"] > 0)

        if a == "B0":
            allowed = {0}
        elif is_sync_3s:
            jr = row.get("joint_routing")
            if not isinstance(jr, dict) or not {"s1", "s2"}.issubset(jr.keys()):
                raise ValueError(f"Missing or malformed joint_routing telemetry on {key}")
            dyn_joint = bool(plan[a]["use_dormancy"])
            expected_rule = plan[a]["wake_rule"] if plan[a]["use_dormancy"] else dorm_cfg["wake_rule"]
            expected_need_mode = (
                plan[a]["wake_need_mode"]
                if (plan[a]["use_dormancy"] and plan[a]["wake_need_mode"] != "none")
                else "global_mean"
            )
            exp_rgb_dim = int(plan[a]["rgb_token_descriptor_dim"])
            exp_aux_dim = int(plan[a]["aux_token_descriptor_dim"])
            if row.get("rgb_token_desc_dim") != exp_rgb_dim or row.get("aux_token_desc_dim") != exp_aux_dim:
                raise ValueError(f"OctoSense joint descriptor schema mismatch on {key}")
            total_expected_toks = 0
            stage_own_qs_octo: dict[str, float] = {}
            exp_floor_mode = str(plan[a].get("aux_safety_floor_mode", "fixed_absolute"))
            for st_key, w_idx in (("s1", 1), ("s2", 2)):
                sub = jr[st_key]
                if not isinstance(sub, dict):
                    raise ValueError(f"Invalid joint_routing[{st_key}] on {key}")
                if sub.get("rgb_token_desc_dim") != exp_rgb_dim or sub.get("aux_token_desc_dim") != exp_aux_dim:
                    raise ValueError(f"Joint stage descriptor schema mismatch on {key}:{st_key}")
                sub_u, sub_tau = sub.get("surprise"), sub.get("wake_threshold")
                if not all(_number(v) and -1e-5 <= v <= 4 + 1e-5 for v in (sub_u, sub_tau)):
                    raise ValueError(f"Invalid joint surprise/threshold on {key}:{st_key}")
                if thresholds.setdefault(f"{a}:{st_key}", sub_tau) != sub_tau:
                    raise ValueError(f"Joint wake_threshold drift on {key}:{st_key}")
                sub_apc = sub.get("aux_patch_count")
                if type(sub_apc) is not int or sub_apc < shell:
                    raise ValueError(f"Missing or invalid joint aux_patch_count on {key}:{st_key}")
                if aux_patch_counts_octo.setdefault((st_key, sid), sub_apc) != sub_apc:
                    raise ValueError(f"Joint aux_patch_count {sub_apc} disagrees with stage aux patch grid on {key}:{st_key}")
                if has_rgb_tok:
                    sub_rint = _validate_unit_vector(sub.get("rgb_token_pi_intrinsic"), "rgb_token_pi_intrinsic")
                    if rgb_patch_counts_octo.setdefault(sid, len(sub_rint)) != len(sub_rint):
                        raise ValueError(f"Joint rgb_token_pi_intrinsic length drift on {key}:{st_key}")
                    if expected_need_mode == "min_global_q_low":
                        if not _number(sub.get("p_rgb_token_q")) or not _number(sub.get("q_rgb_stage_own")):
                            raise ValueError(f"Missing required q_rgb_stage_own / p_rgb_token_q on {key}:{st_key}")
                        exp_own_q = float(np.quantile(np.asarray(sub_rint, dtype=np.float32), q_wake_alpha))
                        if abs(float(sub["q_rgb_stage_own"]) - exp_own_q) > 1e-5:
                            raise ValueError(f"Joint q_rgb_stage_own mismatch on {key}:{st_key}")
                        stage_own_qs_octo[st_key] = exp_own_q
                else:
                    if sub.get("rgb_token_pi_intrinsic") is not None:
                        raise ValueError(f"Unexpected rgb_token_pi_intrinsic on {key}:{st_key}")
                    sub_rint = None

                if is_p2f_arm:
                    exp_sub_k = min(k, p2f_k)
                    if sub.get("wake_reason") != "p2f_pruned" or sub.get("selected_tokens") != exp_sub_k:
                        raise ValueError(f"Invalid P2F joint telemetry on {key}:{st_key}")
                    _validate_unit_vector(sub.get("aux_routed_token_pi"), "aux_routed_token_pi", expected_len=exp_sub_k)
                    if sub.get("aux_shell_patch_pi") is not None:
                        raise ValueError(f"Unexpected aux_shell_patch_pi on P2F arm {key}:{st_key}")
                else:
                    if sub.get("effective_aux_safety_floor") is not None:
                        sf_val = float(sub["effective_aux_safety_floor"])
                        if abs(stage_floors_octo.setdefault(f"{a}:{st_key}", sf_val) - sf_val) > 1e-6:
                            raise ValueError(f"Joint effective_aux_safety_floor drift on {key}:{st_key}")
                    sub_awake, sub_reason = _recompute_expected_wake(
                        sub,
                        dorm_cfg,
                        expected_rule=expected_rule,
                        expected_need_mode=expected_need_mode,
                        dynamic=dyn_joint,
                        parent_weights=w,
                        expected_floor_mode=exp_floor_mode,
                    )
                    if sub.get("wake_reason") != sub_reason:
                        raise ValueError(f"Joint wake_reason mismatch on {key}:{st_key}")
                    exp_sub_k = k if (not dyn_joint or sub_awake) else shell
                    if sub.get("selected_tokens") != exp_sub_k:
                        raise ValueError(f"Joint selected_tokens mismatch on {key}:{st_key}")
                    if has_aux_tok:
                        sub_art = _validate_unit_vector(
                            sub.get("aux_routed_token_pi"), "aux_routed_token_pi", expected_len=exp_sub_k
                        )
                        if exp_sub_k == shell:
                            sub_sh = _validate_unit_vector(
                                sub.get("aux_shell_patch_pi"), "aux_shell_patch_pi", expected_len=sub_apc
                            )
                        else:
                            if sub.get("aux_shell_patch_pi") is not None:
                                raise ValueError(f"Unexpected active aux_shell_patch_pi on {key}:{st_key}")
                            sub_sh = None
                    else:
                        sub_art = None
                        sub_sh = None
                    if plan[a]["use_reliability"] and plan[a]["use_dormancy"] and expected_rule == "fault_safe_utility":
                        max_pa = max(min_eps, float(sub["p_aux_safe"])) + 1e-5
                        if float(w[w_idx]) > max_pa:
                            raise ValueError(f"Joint scalar precision exceeds p_aux_safe on {key}:{st_key}")
                        if sub_art is not None and max(sub_art) > max_pa:
                            raise ValueError(f"Joint aux_routed_token_pi exceeds p_aux_safe on {key}:{st_key}")
                        if sub_sh is not None and max(sub_sh) > max_pa:
                            raise ValueError(f"Joint aux_shell_patch_pi exceeds p_aux_safe on {key}:{st_key}")
                total_expected_toks += exp_sub_k
            if expected_need_mode == "min_global_q_low" and has_rgb_tok:
                exp_joint_q = 0.5 * (stage_own_qs_octo["s1"] + stage_own_qs_octo["s2"])
                for st_key in ("s1", "s2"):
                    if abs(float(jr[st_key]["p_rgb_token_q"]) - exp_joint_q) > 1e-5:
                        raise ValueError(f"Joint p_rgb_token_q disagrees with two-stage mean on {key}:{st_key}")
            allowed = {total_expected_toks}
            if p == "3S_sync_clean":
                stats[a]["3S_sync_clean_aux_token_reduction"].append(1.0 - row["tokens"] / (2 * k))
        else:
            stage = p.split("_", 1)[0]
            u, tau = row.get("surprise"), row.get("wake_threshold")
            if not all(_number(v) and -1e-5 <= v <= 4 + 1e-5 for v in (u, tau)):
                raise ValueError(f"Invalid routing surprise/threshold on {key}")
            if not p.endswith("_before"):
                if thresholds.setdefault(f"{a}:{stage}", tau) != tau:
                    raise ValueError(f"Threshold drift within stage on {key}")
                base = p
                for suffix in ("_fixed_swap", "_fixed", "_swap", "_tokfixed", "_tokperm"):
                    base = base.removesuffix(suffix)
                if surprises.setdefault((a, base, sid), u) != u:
                    raise ValueError(f"Fixed/swap probe altered surprise on {key}")

            is_fixed_probe = p.endswith(("_fixed", "_fixed_swap", "_tokfixed", "_tokperm"))
            is_full_swap = p.endswith("_swap") and not p.endswith("_fixed_swap")
            dynamic = bool(plan[a]["use_dormancy"] and not is_fixed_probe)
            expected_rule = plan[a]["wake_rule"] if plan[a]["use_dormancy"] else dorm_cfg["wake_rule"]
            expected_need_mode = (
                plan[a]["wake_need_mode"]
                if (plan[a]["use_dormancy"] and plan[a]["wake_need_mode"] != "none")
                else "global_mean"
            )
            exp_rgb_dim = int(plan[a]["rgb_token_descriptor_dim"])
            exp_aux_dim = int(plan[a]["aux_token_descriptor_dim"])
            if row.get("rgb_token_desc_dim") != exp_rgb_dim or row.get("aux_token_desc_dim") != exp_aux_dim:
                raise ValueError(f"Pair descriptor schema mismatch on {key}")

            row_apc = row.get("aux_patch_count")
            if type(row_apc) is not int or row_apc < shell:
                raise ValueError(f"Missing or invalid aux_patch_count on {key}")
            if aux_patch_counts_octo.setdefault((stage, sid), row_apc) != row_apc:
                raise ValueError(f"aux_patch_count {row_apc} drifted across probes on {key}")

            if is_p2f_arm and not is_fixed_probe:
                exp_k_pair = min(k, p2f_k)
                if row.get("wake_reason") != "p2f_pruned":
                    raise ValueError(f"Expected wake_reason='p2f_pruned' on {key}")
                allowed = {exp_k_pair}
            else:
                if row.get("effective_aux_safety_floor") is not None:
                    sf_val = float(row["effective_aux_safety_floor"])
                    if abs(stage_floors_octo.setdefault(f"{a}:{stage}", sf_val) - sf_val) > 1e-6:
                        raise ValueError(f"Pair effective_aux_safety_floor drift within stage on {key}")
                awake, expected_reason = _recompute_expected_wake(
                    row,
                    dorm_cfg,
                    expected_rule=expected_rule,
                    expected_need_mode=expected_need_mode,
                    dynamic=dynamic,
                    parent_weights=w,
                    expected_floor_mode=str(plan[a].get("aux_safety_floor_mode", "fixed_absolute")),
                )
                if row.get("wake_reason") != expected_reason:
                    raise ValueError(f"Wake reason mismatch on {key}: {row.get('wake_reason')} != {expected_reason}")
                if row.get("selected_tokens") != row["tokens"]:
                    raise ValueError(f"selected_tokens mismatch on {key}")
                if (
                    plan[a]["use_reliability"]
                    and plan[a]["use_dormancy"]
                    and expected_rule == "fault_safe_utility"
                    and not p.endswith(("_swap", "_fixed_swap"))
                ):
                    if float(w[1]) > max(min_eps, float(row["p_aux_safe"])) + 1e-5:
                        raise ValueError(f"Scalar pa exceeds p_aux_safe on {key}")
                allowed = {k if awake else shell}

            if p in ("s1_clean", "s2_clean"):
                stats[a][p + "_aux_token_reduction"].append(1.0 - row["tokens"] / k)
                stats[a]["clean_wake_rate"].append(float(row["tokens"] == k))
                stats[a]["mean_aux_tokens_clean"].append(float(row["tokens"]))
            elif p in ("s1_raw_fault", "s2_raw_fault"):
                stats[a]["false_wake_rate_raw_fault"].append(float(row["tokens"] == k))
                stats[a]["false_wake_rate_all_fault"].append(float(row["tokens"] == k))
            elif p in ("s1_fault", "s2_fault"):
                stats[a]["false_wake_rate_feat_fault"].append(float(row["tokens"] == k))
                stats[a]["false_wake_rate_all_fault"].append(float(row["tokens"] == k))
            elif p in ("s1_dark", "s1_glare", "s2_dark", "s2_glare"):
                stats[a]["missed_wake_rate_degraded"].append(float(row["tokens"] != k))
                pr_s = max(min_eps, float(w[0]))
                pa_s = max(min_eps, float(w[1]))
                stats[a]["degraded_sdpa_log_ratio_nats"].append(layer_gamma * math.log(pa_s / pr_s))
            elif p in ("s1_local_glare", "s2_local_glare"):
                stats[a]["missed_wake_rate_local_glare"].append(float(row["tokens"] != k))

            if has_rgb_tok:
                r_tpi_int_any = _validate_unit_vector(row.get("rgb_token_pi_intrinsic"), "rgb_token_pi_intrinsic")
                if rgb_patch_counts_octo.setdefault(sid, len(r_tpi_int_any)) != len(r_tpi_int_any):
                    raise ValueError(f"rgb_token_pi_intrinsic length drift on {key}")
                if expected_need_mode == "min_global_q_low":
                    exp_q_any = float(np.quantile(np.asarray(r_tpi_int_any, dtype=np.float32), q_wake_alpha))
                    if abs(float(row["p_rgb_token_q"]) - exp_q_any) > 1e-5:
                        raise ValueError(f"p_rgb_token_q quantile mismatch on {key}")
                elif row.get("p_rgb_token_q") is not None:
                    raise ValueError(f"Unexpected non-null p_rgb_token_q under global_mean on {key}")
            else:
                if row.get("rgb_token_pi_intrinsic") is not None:
                    raise ValueError(f"Unexpected rgb_token_pi_intrinsic on {key}")

            uses_aux_vec_probe = bool(
                has_aux_tok and not is_full_swap and not p.endswith("_fixed") and not p.endswith("_fixed_swap")
            )
            if uses_aux_vec_probe:
                a_rtpi = _validate_unit_vector(
                    row.get("aux_routed_token_pi"), "aux_routed_token_pi", expected_len=int(row["tokens"])
                )
                if not is_p2f_arm and int(row["tokens"]) == shell:
                    a_shell_pi = _validate_unit_vector(
                        row.get("aux_shell_patch_pi"), "aux_shell_patch_pi", expected_len=row_apc
                    )
                else:
                    if row.get("aux_shell_patch_pi") is not None:
                        raise ValueError(f"Unexpected aux_shell_patch_pi on {key}")
                    a_shell_pi = None
                if plan[a]["use_reliability"] and plan[a]["use_dormancy"] and expected_rule == "fault_safe_utility":
                    max_tok_pa = max(min_eps, float(row["p_aux_safe"])) + 1e-5
                    if max(a_rtpi) > max_tok_pa:
                        raise ValueError(f"aux_routed_token_pi exceeds p_aux_safe on {key}")
                    if a_shell_pi is not None and max(a_shell_pi) > max_tok_pa:
                        raise ValueError(f"aux_shell_patch_pi exceeds p_aux_safe on {key}")
            else:
                if row.get("aux_routed_token_pi") is not None or row.get("aux_shell_patch_pi") is not None:
                    raise ValueError(f"Unexpected aux token vectors on {key}")

            if p in ("s1_local_glare", "s2_local_glare", "s1_local_glare_tokfixed", "s2_local_glare_tokfixed", "s1_local_glare_tokperm", "s2_local_glare_tokperm"):
                m_mass = _validate_unit_vector(row.get("modality_attn_mass"), "modality_attn_mass", expected_len=2)
                if sum(m_mass) > 1.0 + 1e-4:
                    raise ValueError(f"modality_attn_mass sum exceeds 1.0 on {key}")
                r_tmass = _validate_unit_vector(row.get("rgb_token_attn_mass"), "rgb_token_attn_mass")
                if rgb_patch_counts_octo.setdefault(sid, len(r_tmass)) != len(r_tmass):
                    raise ValueError(f"rgb_token_attn_mass length disagrees with RGB patch grid on {key}")
                if abs(sum(r_tmass) - m_mass[0]) > 1e-3:
                    raise ValueError(f"rgb_token_attn_mass sum mismatch on {key}")
                r_tpi = None
                r_tpi_int = None
                if has_rgb_tok:
                    r_tpi = _validate_unit_vector(row.get("rgb_token_pi"), "rgb_token_pi", expected_len=len(r_tmass))
                    r_tpi_int = _validate_unit_vector(
                        row.get("rgb_token_pi_intrinsic"), "rgb_token_pi_intrinsic", expected_len=len(r_tmass)
                    )
                    if not p.endswith("_tokperm") and p.startswith("s2_") and not s2_aligned:
                        if any(abs(u - v) > 1e-6 for u, v in zip(r_tpi, r_tpi_int, strict=True)):
                            raise ValueError(f"Unaligned Stage-2 rgb_token_pi differs from intrinsic on {key}")
                    if p.endswith("_tokperm"):
                        perm_ord = row.get("rgb_token_perm_order")
                        if (
                            not isinstance(perm_ord, list)
                            or len(perm_ord) != len(r_tpi)
                            or any(type(idx) is not int for idx in perm_ord)
                            or sorted(perm_ord) != list(range(len(r_tpi)))
                        ):
                            raise ValueError(f"Invalid rgb_token_perm_order on {key}")
                else:
                    if (
                        row.get("rgb_token_pi") is not None
                        or row.get("rgb_token_pi_intrinsic") is not None
                        or row.get("rgb_token_perm_order") is not None
                    ):
                        raise ValueError(f"Unexpected RGB spatial vector on {key}")

                if p in ("s1_local_glare", "s2_local_glare"):
                    g_mask = _validate_unit_vector(
                        row.get("glare_token_mask"), "glare_token_mask", expected_len=len(r_tmass)
                    )
                    stats[a]["local_glare_rgb_attn_mass"].append(m_mass[0])
                    stats[a]["local_glare_aux_attn_mass"].append(m_mass[1])
                    stats[a]["rgb_bad_region_attn_mass"].append(
                        sum(mv for gm, mv in zip(g_mask, r_tmass, strict=True) if gm >= bad_attn_th)
                    )
                    stats[a]["rgb_good_region_attn_mass"].append(
                        sum(mv for gm, mv in zip(g_mask, r_tmass, strict=True) if gm < bad_attn_th)
                    )
                    if has_rgb_tok:
                        for gm, pi_v, pi_int_v in zip(g_mask, r_tpi, r_tpi_int, strict=True):
                            if gm >= pos_mask_th or gm <= neg_mask_th:
                                lbl = 1 if gm >= pos_mask_th else 0
                                tok_labels[a].append(lbl)
                                tok_anomalies[a].append(1.0 - pi_v)
                                rgb_int_tok_labels[a].append(lbl)
                                rgb_int_tok_anomalies[a].append(1.0 - pi_int_v)

            if p in ("s1_raw_fault", "s2_raw_fault"):
                f_mask = _validate_unit_vector(row.get("raw_fault_token_mask"), "raw_fault_token_mask")
                if aux_patch_counts_octo.setdefault((stage, sid), len(f_mask)) != len(f_mask):
                    raise ValueError(f"aux_patch_count disagrees with raw_fault_token_mask length {len(f_mask)} on {key}")
                if has_aux_tok:
                    a_tpi = _validate_unit_vector(row.get("aux_token_pi"), "aux_token_pi", expected_len=len(f_mask))
                    for fm, pi_v in zip(f_mask, a_tpi, strict=True):
                        if fm >= pos_mask_th or fm <= neg_mask_th:
                            aux_fault_labels[a].append(1 if fm >= pos_mask_th else 0)
                            aux_fault_anomalies[a].append(1.0 - pi_v)
                else:
                    if row.get("aux_token_pi") is not None:
                        raise ValueError(f"Unexpected aux_token_pi on {key}")

        if type(row["tokens"]) is not int or row["tokens"] not in allowed:
            raise ValueError(f"Token count {row['tokens']} disagrees with allowed {allowed} on {key}")
        tok_by_probe[a][p].append(float(row["tokens"]))
        scores = row["logits"]
        if not isinstance(scores, list) or len(scores) != 4 or not all(_number(v) for v in scores):
            raise ValueError(f"Invalid logits on {key}")
        stats[a][p].append(max(range(4), key=scores.__getitem__) == wanted)

    if len(by_key) != len(expected):
        raise ValueError(f"Missing paired OctoSense observations: {len(expected) - len(by_key)}")

    for (a, p, sid), row in by_key.items():
        if p.endswith("_fixed") and row["weights"] != by_key[a, p.removesuffix("_fixed"), sid]["weights"]:
            raise ValueError("Fixed budget probe must preserve original weights")
        if p.endswith("_tokfixed"):
            norm_row = by_key[a, p.removesuffix("_tokfixed"), sid]
            if row["weights"] != norm_row["weights"] or row["tokens"] != k:
                raise ValueError("tokfixed must use fixed active_tokens budget and original weights")
        if p.endswith("_tokperm"):
            tf_row = by_key[a, p.removesuffix("_tokperm") + "_tokfixed", sid]
            if row["weights"] != tf_row["weights"] or row["tokens"] != tf_row["tokens"]:
                raise ValueError("tokperm must preserve tokfixed budget and scalar weights")
            if plan[a]["rgb_token_descriptor_dim"] > 0:
                base_vec = tf_row["rgb_token_pi"]
                perm_vec = row["rgb_token_pi"]
                expected_order = [
                    int(i) for i in spatial_token_permutation_order(np.asarray(base_vec, dtype=np.float32)).tolist()
                ]
                if row.get("rgb_token_perm_order") != expected_order:
                    raise ValueError("tokperm rgb_token_perm_order disagrees with pre-registered rank reversal")
                expected_perm_vec = [base_vec[i] for i in expected_order]
                if any(abs(u - v) > 1e-6 for u, v in zip(perm_vec, expected_perm_vec, strict=True)):
                    raise ValueError("tokperm rgb_token_pi disagrees with rank-reversed tokfixed")
        if p.endswith("_swap"):
            if row["weights"] != by_key[a, p.removesuffix("_swap"), sid]["weights"][::-1]:
                raise ValueError("Weight swap did not execute as specified")

    results = {}
    for arm in OCTOSENSE_ARMS:
        s = {key: fmean(vals) for key, vals in stats[arm].items()}
        s["sync_3sensor_degraded"] = fmean([s["3S_sync_dark"], s["3S_sync_glare"], s["3S_sync_fault"]])
        s["sync_3sensor_overall"] = fmean([s[reg] for reg in SYNC_3S_REGIMES])
        s["mean_aux_tokens_by_probe"] = {
            pr_name: round(fmean(vals), 4) for pr_name, vals in sorted(tok_by_probe[arm].items())
        }
        results[arm] = s
        if arm == "B0":
            continue
        s["s1_after_s1_degraded"] = fmean([s["s1_dark_before"], s["s1_glare_before"], s["s1_local_glare_before"]])
        s["s1_post_s2_degraded"] = fmean([s["s1_dark"], s["s1_glare"], s["s1_local_glare"]])
        s["s1_after_s1_all"] = fmean(s[f"s1_{r}_before"] for r in PAIR_REGIMES)
        s["s1_post_s2_all"] = fmean(s[f"s1_{r}"] for r in PAIR_REGIMES)
        s["s1_clean_forgetting"] = max(0.0, s["s1_clean_before"] - s["s1_clean"])
        s["s1_degraded_forgetting"] = max(0.0, s["s1_after_s1_degraded"] - s["s1_post_s2_degraded"])
        s["s1_signed_loss"] = s["s1_after_s1_all"] - s["s1_post_s2_all"]
        s["s1_forgetting_fullframe"] = max(max(0.0, s[f"s1_{r}_before"] - s[f"s1_{r}"]) for r in FULLFRAME_PAIR_REGIMES)
        s["s1_forgetting"] = max(max(0.0, s[f"s1_{r}_before"] - s[f"s1_{r}"]) for r in PAIR_REGIMES)

        s["degraded_fullframe_overall"] = fmean(s[x] for x in ("s1_dark", "s1_glare", "s2_dark", "s2_glare"))
        s["local_glare_overall"] = fmean([s["s1_local_glare"], s["s2_local_glare"]])
        s["degraded_overall"] = fmean(
            s[x] for x in ("s1_dark", "s1_glare", "s1_local_glare", "s2_dark", "s2_glare", "s2_local_glare")
        )
        s["glare_fullframe_overall"] = fmean([s["s1_glare"], s["s2_glare"]])
        s["glare_overall"] = fmean([s["s1_glare"], s["s1_local_glare"], s["s2_glare"], s["s2_local_glare"]])
        s["raw_fault_overall"] = fmean([s["s1_raw_fault"], s["s2_raw_fault"]])
        s["feat_fault_overall"] = fmean([s["s1_fault"], s["s2_fault"]])
        s["zeroshot_3sensor"] = s["sync_3sensor_degraded"]

        s["permutation_causal_drop"] = fmean(s[f"s2_{r}"] - s[f"s2_{r}_swap"] for r in FULLFRAME_SWAP_REGIMES)
        s["fixed_budget_swap_drop"] = fmean(s[f"s2_{r}_fixed"] - s[f"s2_{r}_fixed_swap"] for r in FULLFRAME_SWAP_REGIMES)
        s["fixed_budget_swap_drop_all_glare"] = fmean(s[f"s2_{r}_fixed"] - s[f"s2_{r}_fixed_swap"] for r in SWAP_REGIMES)
        s["spatial_token_perm_drop"] = fmean(
            s[f"s{st}_local_glare_tokfixed"] - s[f"s{st}_local_glare_tokperm"] for st in (1, 2)
        )
        s["max_diagnostic_causality_drop"] = max(s["fixed_budget_swap_drop"], s["spatial_token_perm_drop"])
        s["effective_causality_drop"] = s["max_diagnostic_causality_drop"]
        s["clean_aux_token_reduction"] = fmean([
            s["s1_clean_aux_token_reduction"],
            s["s2_clean_aux_token_reduction"],
            s["3S_sync_clean_aux_token_reduction"],
        ])

        if plan[arm]["rgb_token_descriptor_dim"] > 0:
            if not tok_labels[arm] or not rgb_int_tok_labels[arm]:
                raise ValueError(f"RGB spatial-token arm {arm} produced zero labeled glare mask observations")
            auroc, auprc = _binary_auroc_auprc(tok_labels[arm], tok_anomalies[arm])
            int_auroc, int_auprc = _binary_auroc_auprc(rgb_int_tok_labels[arm], rgb_int_tok_anomalies[arm])
            s["token_reliability_auroc"] = auroc
            s["token_reliability_auprc"] = auprc
            s["rgb_intrinsic_token_auroc"] = int_auroc
            s["rgb_intrinsic_token_auprc"] = int_auprc
        else:
            s["token_reliability_auroc"] = None
            s["token_reliability_auprc"] = None
            s["rgb_intrinsic_token_auroc"] = None
            s["rgb_intrinsic_token_auprc"] = None

        if plan[arm]["aux_token_descriptor_dim"] > 0:
            if not aux_fault_labels[arm]:
                raise ValueError(f"Aux spatial-token arm {arm} produced zero labeled fault mask observations")
            f_auroc, f_auprc = _binary_auroc_auprc(aux_fault_labels[arm], aux_fault_anomalies[arm])
            s["aux_fault_token_auroc"] = f_auroc
            s["aux_fault_token_auprc"] = f_auprc
        else:
            s["aux_fault_token_auroc"] = None
            s["aux_fault_token_auprc"] = None

    ours = results["M1"]
    m1_spatial_active = bool(plan["M1"]["token_spatial_reliability"])
    verdict_octosense = evaluate_octosense_targets(
        {
            "m1_all_regime_forgetting": ours["s1_forgetting"],
            "m1_sync_3sensor_degraded_acc": ours["sync_3sensor_degraded"],
            "b3_sync_3sensor_degraded_acc": results["B3"]["sync_3sensor_degraded"],
            "p2f_sync_3sensor_degraded_acc": results["B5_P2F"]["sync_3sensor_degraded"],
            "m1_clean_aux_token_reduction": ours["clean_aux_token_reduction"],
            "m1_fault_false_wake_rate": ours["false_wake_rate_all_fault"],
            "m1_permutation_causal_drop": ours["fixed_budget_swap_drop"],
        },
        cfg["targets_octosense"],
    )
    group_ok = all(bool(v["group_verified"]) for v in splits.values())
    hw_sync_ok = all(bool(v.get("hardware_sync_verified", False)) for v in splits.values())
    official_data_ok = all(v.get("official_dataset_verified") is True for v in splits.values())
    out_summary = dict(
        results=results,
        target_checks=verdict_octosense,
        targets_octosense=verdict_octosense,
        observations=len(expected),
        wake_thresholds=thresholds,
        method_variant=(
            f"LogRel:{dorm_cfg['wake_rule']}"
            f":need={plan['M1']['wake_need_mode']}"
            f":pool2d={cfg['method']['ortho_graft']['spatial_pool_2d']}"
            f":tok={m1_spatial_active}"
            f":phys_rgb={plan['M1']['use_patch_physics_rgb']}"
            f":phys_aux={plan['M1']['use_patch_physics_aux']}"
            f":cal={plan['M1']['use_calibration_split']}"
            f":sharp={plan['M1']['use_routing_sharpen']}"
        ),
        group_verified=group_ok,
        hardware_sync_verified=hw_sync_ok,
        official_dataset_verified=official_data_ok,
        three_sensor_evidence=(
            "aligned_same_scene_3sensor"
            if (hw_sync_ok and official_data_ok)
            else ("calibrated_synthetic_3sensor_fixture" if hw_sync_ok else "synthetic_or_unverified_sync_fixture")
        ),
        publication_ready=bool(group_ok and hw_sync_ok and official_data_ok and verdict_octosense["ALL_OCTOSENSE_TARGETS_MET"]),
    )
    if calibration_diagnostics is not None:
        base_fl = float(dorm_cfg["aux_safety_floor"])
        base_anc = float(rel_cfg["calibration"]["clean_anchor"])
        for arm_plan in resolved_arms:
            a_name = arm_plan["name"]
            if a_name == "B0" or arm_plan["routing_mode"] == "p2f_prune":
                continue
            arm_cal = calibration_diagnostics.get(a_name)
            if not isinstance(arm_cal, dict):
                raise ValueError(f"Missing calibration_diagnostics for arm {a_name}")
            for st in (1, 2):
                st_rep = arm_cal.get(str(st)) if str(st) in arm_cal else arm_cal.get(st)
                if not isinstance(st_rep, dict):
                    raise ValueError(f"Missing stage {st} calibration report for arm {a_name}")
                if arm_plan["aux_safety_floor_mode"] == "anchor_relative":
                    eff_c_aux = ((st_rep.get("heads") or {}).get("aux") or {}).get("effective_clean_anchor")
                    if not isinstance(eff_c_aux, (int, float)) or isinstance(eff_c_aux, bool):
                        raise ValueError(f"Missing scalar aux effective_clean_anchor on {a_name}:s{st}")
                    exp_fl = min(1.0, max(min_eps, (base_fl / base_anc) * float(eff_c_aux)))
                else:
                    exp_fl = base_fl
                obs_fl = stage_floors_octo.get(f"{a_name}:s{st}")
                if obs_fl is None or abs(float(obs_fl) - exp_fl) > 1e-5:
                    raise ValueError(
                        f"aggregate_octosense floor formula mismatch on {a_name}:s{st}: {obs_fl!r} != {exp_fl:.6f}"
                    )
    out_summary["effective_safety_floors"] = stage_floors_octo
    return out_summary
