"""Post-encoder auxiliary token selection with fault-safe utility and worst-patch q25 wake routing."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np


@dataclass
class WakeEvaluation:
    awake: bool
    wake_reason: str
    surprise_score: float
    p_rgb_intrinsic: float
    p_aux_intrinsic: float
    peer_agreement_aux: float
    a_aux_gated: float
    p_aux_safe: float
    utility_score: float
    wake_threshold: float
    p_rgb_token_q: Optional[float] = None
    p_rgb_effective: float = 1.0
    wake_need_mode: str = "global_mean"


@dataclass
class DormancyDecision:
    awake: bool
    surprise_score: float
    selected_tokens: np.ndarray  # [K_shell, D] if dormant else [K_active, D]
    wake_reason: str = "fixed_active"
    p_aux_safe: float = 1.0
    utility_score: float = 0.0


def _clamp01(value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        return v
    return min(1.0, max(0.0, v))


def apply_proportional_safety_envelope_np(
    weights: np.ndarray,
    *,
    cap: float,
    min_eps: float,
) -> np.ndarray:
    """
    Input routing precision ceiling (`max(out) <= max(min_eps, cap)`) via uniform proportional down-scaling:
      `scale = min(1.0, safe_hi / max(min_eps, max(clamped)))`
    Preserves exact pairwise ratios for elements remaining at or above `min_eps` after scaling (`scale * w_j >= min_eps`),
    avoiding flat elementwise-clipping collapse while clamping sub-floor entries at `min_eps`.
    Note: normalized shell pooling (`ModalityResidualAdapter`) and intra-modality mean-ratio SDPA terms are
    scale-invariant; cross-stream fault amplitude attenuation at the decoder is carried by stream-level scalar
    `pa <= p_aux_safe` (in cross-stream SDPA log-bias and DeepStack gating) plus 4-token dormancy compression.
    """
    arr = np.asarray(weights, dtype=np.float32)
    if arr.ndim != 1 or arr.size < 1 or not np.isfinite(arr).all():
        raise ValueError("Expected finite non-empty 1D reliability vector for safety envelope")
    eps = float(min_eps)
    if not (0.0 < eps <= 1.0) or not math.isfinite(float(cap)):
        raise ValueError("Invalid min_eps or cap for safety envelope")
    safe_hi = min(1.0, max(eps, float(cap)))
    clamped = np.clip(arr, eps, 1.0)
    cur_max = float(np.max(clamped))
    scale = min(1.0, safe_hi / max(eps, cur_max))
    return np.clip(clamped * scale, eps, safe_hi).astype(np.float32)


def apply_proportional_safety_envelope_torch(
    weights,
    *,
    cap: float,
    min_eps: float,
):
    """Torch counterpart of `apply_proportional_safety_envelope_np` with identical validation and numerical contract."""
    import torch

    if not isinstance(weights, torch.Tensor) or weights.ndim != 1 or weights.numel() < 1:
        raise ValueError("Expected non-empty 1D Torch reliability tensor for safety envelope")
    if not bool(torch.isfinite(weights).all().item()):
        raise ValueError("Non-finite entries in Torch reliability tensor for safety envelope")
    eps = float(min_eps)
    if not (0.0 < eps <= 1.0) or not math.isfinite(float(cap)):
        raise ValueError("Invalid min_eps or cap for safety envelope")
    safe_hi = min(1.0, max(eps, float(cap)))
    clamped = torch.clamp(weights, min=eps, max=1.0)
    cur_max = float(clamped.detach().float().max().item())
    scale = min(1.0, safe_hi / max(eps, cur_max))
    return torch.clamp(clamped * scale, min=eps, max=safe_hi)


def compute_fault_safe_utility(
    p_rgb_int: float,
    p_aux_int: float,
    a_aux: float,
    surprise: float,
    beta: float,
    *,
    q_rgb_low: Optional[float] = None,
    wake_need_mode: str = "global_mean",
) -> tuple[float, float, float]:
    """
    Fault-safe utility routing:
      a_aux_gated = (1 - p_rgb_int) + p_rgb_int * a_aux
      p_aux_safe  = min(p_aux_int, a_aux_gated)
      p_rgb_eff   = min(p_rgb_int, q_rgb_low)  if wake_need_mode == "min_global_q_low" else p_rgb_int
      need        = 1 - p_rgb_eff
      utility     = p_aux_safe * (need + beta * surprise)
    Safety gate (`a_aux_gated`, `p_aux_safe >= aux_safety_floor`) strictly uses global `p_rgb_int` and is
    NEVER bypassed by `q_rgb_low`; `q_rgb_low` only increases auxiliary wake demand under localized RGB blindness.
    """
    if wake_need_mode not in ("global_mean", "min_global_q_low"):
        raise ValueError(f"Unsupported wake_need_mode: {wake_need_mode}")
    pr = _clamp01(p_rgb_int)
    pa = _clamp01(p_aux_int)
    aa = _clamp01(a_aux)
    u_raw = float(surprise)
    u = u_raw if not math.isfinite(u_raw) else max(0.0, u_raw)
    a_gated = (1.0 - pr) + pr * aa
    p_safe = min(pa, a_gated) if (math.isfinite(pa) and math.isfinite(a_gated)) else float("nan")
    if wake_need_mode == "min_global_q_low" and q_rgb_low is not None:
        ql = _clamp01(q_rgb_low)
        pr_eff = min(pr, ql) if (math.isfinite(pr) and math.isfinite(ql)) else float("nan")
    else:
        pr_eff = pr
    need = 1.0 - pr_eff
    utility = p_safe * (need + float(beta) * u)
    return float(a_gated), float(p_safe), float(utility)


class DormantShellRouter:
    """
    Post-Encoder / Pre-LLM token router:
      - Calibrates thresholds strictly on the current stage's calibration split (zero test leakage).
      - Supports `fault_safe_utility` (`global_mean` or `min_global_q_low`) and `legacy_or`.
    """

    def __init__(
        self,
        *,
        shell_tokens: int,
        active_tokens: int,
        rgb_reliability_wake_thresh: float,
        surprise_quantile: float,
        wake_rule: str,
        utility_surprise_beta: float,
        aux_safety_floor: float,
        min_utility_wake_thresh: float,
        numerical_eps: float,
        wake_need_mode: str,
        wake_rgb_token_quantile: float,
    ) -> None:
        if shell_tokens <= 0 or active_tokens <= shell_tokens:
            raise ValueError("Require 0 < shell_tokens < active_tokens.")
        if wake_rule not in ("fault_safe_utility", "legacy_or"):
            raise ValueError(f"Unsupported wake_rule: {wake_rule}")
        if wake_need_mode not in ("global_mean", "min_global_q_low"):
            raise ValueError(f"Unsupported wake_need_mode: {wake_need_mode}")
        if (not 0.0 <= rgb_reliability_wake_thresh <= 1.0
                or not 0.0 <= surprise_quantile <= 1.0
                or not 0.0 <= aux_safety_floor <= 1.0
                or not 0.0 <= min_utility_wake_thresh <= 1.0
                or not 0.0 < wake_rgb_token_quantile <= 0.50
                or utility_surprise_beta < 0.0
                or numerical_eps <= 0.0):
            raise ValueError("Invalid DormantShellRouter threshold parameters.")
        self.shell_tokens = int(shell_tokens)
        self.active_tokens = int(active_tokens)
        self.rgb_reliability_wake_thresh = float(rgb_reliability_wake_thresh)
        self.surprise_quantile = float(surprise_quantile)
        self.wake_rule = wake_rule
        self.wake_need_mode = wake_need_mode
        self.wake_rgb_token_quantile = float(wake_rgb_token_quantile)
        self.utility_surprise_beta = float(utility_surprise_beta)
        self.aux_safety_floor = float(aux_safety_floor)
        self.min_utility_wake_thresh = float(min_utility_wake_thresh)
        self.numerical_eps = float(numerical_eps)
        self.tau_wake: Optional[float] = None
        self.tau_utility: Optional[float] = None

    @classmethod
    def from_config(cls, dormancy_cfg: dict, *, numerical_eps: float) -> "DormantShellRouter":
        return cls(
            shell_tokens=dormancy_cfg["shell_tokens"],
            active_tokens=dormancy_cfg["active_tokens"],
            rgb_reliability_wake_thresh=dormancy_cfg["rgb_reliability_wake_thresh"],
            surprise_quantile=dormancy_cfg["surprise_quantile_calib"],
            wake_rule=dormancy_cfg["wake_rule"],
            wake_need_mode=dormancy_cfg["wake_need_mode"],
            wake_rgb_token_quantile=dormancy_cfg["wake_rgb_token_quantile"],
            utility_surprise_beta=dormancy_cfg["utility_surprise_beta"],
            aux_safety_floor=dormancy_cfg["aux_safety_floor"],
            min_utility_wake_thresh=dormancy_cfg["min_utility_wake_thresh"],
            numerical_eps=numerical_eps,
        )

    def compute_cross_modal_surprise(self, rgb_summary: np.ndarray, aux_projected_summary: np.ndarray) -> float:
        r_arr = np.asarray(rgb_summary, dtype=np.float64)
        a_arr = np.asarray(aux_projected_summary, dtype=np.float64)
        if r_arr.ndim != 1 or a_arr.ndim != 1 or r_arr.size == 0 or r_arr.shape != a_arr.shape:
            raise ValueError("Summary vectors for cross-modal surprise must be non-empty 1D arrays of equal shape.")
        if not (np.isfinite(r_arr).all() and np.isfinite(a_arr).all()):
            raise ValueError("Non-finite summary vector encountered in compute_cross_modal_surprise.")
        r_norm = float(np.linalg.norm(r_arr))
        a_norm = float(np.linalg.norm(a_arr))
        if r_norm <= self.numerical_eps or a_norm <= self.numerical_eps:
            raise ValueError("Degenerate near-zero-norm summary vector rejected (prevents fabricated surprise).")
        r_u = r_arr / r_norm
        a_u = a_arr / a_norm
        return float(1.0 - np.dot(r_u, a_u))

    def calibrate_quantile_threshold(self, clean_concordant_surprises: np.ndarray) -> float:
        if clean_concordant_surprises.size == 0 or not np.isfinite(clean_concordant_surprises).all():
            raise ValueError("Calibration surprise array must be nonempty and finite.")
        self.tau_wake = float(np.quantile(clean_concordant_surprises, self.surprise_quantile))
        if self.tau_utility is None:
            self.tau_utility = max(
                self.min_utility_wake_thresh,
                float(self.utility_surprise_beta * self.tau_wake),
            )
        return self.tau_wake

    def calibrate_utility_threshold(self, clean_concordant_utilities: np.ndarray) -> float:
        if clean_concordant_utilities.size == 0 or not np.isfinite(clean_concordant_utilities).all():
            raise ValueError("Calibration utility array must be nonempty and finite.")
        q_val = float(np.quantile(clean_concordant_utilities, self.surprise_quantile))
        self.tau_utility = float(max(self.min_utility_wake_thresh, q_val))
        return self.tau_utility

    @property
    def active_threshold(self) -> float:
        if self.wake_rule == "legacy_or":
            if self.tau_wake is None:
                raise RuntimeError("Dormancy router surprise threshold is not calibrated")
            return float(self.tau_wake)
        if self.tau_utility is None:
            raise RuntimeError("Dormancy router utility threshold is not calibrated")
        return float(self.tau_utility)

    def pool_tokens(self, tokens: np.ndarray, target_k: int) -> np.ndarray:
        """Deterministic block-mean spatial pooling from [N, D] -> [target_k, D]."""
        n_tok, _ = tokens.shape
        if n_tok == target_k:
            return tokens.copy()
        idx_splits = np.array_split(np.arange(n_tok), target_k)
        pooled = np.stack([np.mean(tokens[idxs], axis=0) for idxs in idx_splits if idxs.size > 0], axis=0)
        if pooled.shape[0] < target_k:
            pad = np.repeat(pooled[-1:], target_k - pooled.shape[0], axis=0)
            pooled = np.concatenate([pooled, pad], axis=0)
        return pooled[:target_k].astype(tokens.dtype)

    def evaluate(
        self,
        rgb_summary: np.ndarray,
        aux_summary: np.ndarray,
        *,
        pi_rgb_fused: float,
        p_rgb_int: float,
        p_aux_int: float,
        a_aux: float,
        q_rgb_low: Optional[float] = None,
    ) -> WakeEvaluation:
        if self.tau_wake is None or self.tau_utility is None:
            raise RuntimeError("Dormancy router is not calibrated")
        if self.wake_rule == "fault_safe_utility" and self.wake_need_mode == "min_global_q_low" and q_rgb_low is None:
            raise ValueError("min_global_q_low requires explicit q_rgb_low token quantile (fail-closed)")
        q_clean = _clamp01(q_rgb_low) if q_rgb_low is not None else None
        surprise = self.compute_cross_modal_surprise(rgb_summary, aux_summary)
        a_gated, p_safe, utility = compute_fault_safe_utility(
            p_rgb_int,
            p_aux_int,
            a_aux,
            surprise,
            self.utility_surprise_beta,
            q_rgb_low=q_clean,
            wake_need_mode=self.wake_need_mode,
        )
        pr_clamped = _clamp01(p_rgb_int)
        pr_eff = (
            min(pr_clamped, q_clean)
            if (self.wake_need_mode == "min_global_q_low" and q_clean is not None)
            else pr_clamped
        )
        if self.wake_rule == "legacy_or":
            tau = float(self.tau_wake)
            if pi_rgb_fused < self.rgb_reliability_wake_thresh:
                awake, reason = True, "legacy_wake_low_rgb"
            elif surprise > tau:
                awake, reason = True, "legacy_wake_surprise"
            else:
                awake, reason = False, "legacy_dormant_clean"
        else:
            tau = float(self.tau_utility)
            if p_safe < self.aux_safety_floor:
                awake = False
                reason = (
                    "dormant_both_unreliable"
                    if pr_clamped < self.rgb_reliability_wake_thresh
                    else "dormant_aux_unsafe"
                )
            elif utility >= tau:
                awake = True
                reason = (
                    "wake_rgb_degraded"
                    if pr_eff < self.rgb_reliability_wake_thresh
                    else "wake_complement_surprise"
                )
            else:
                awake = False
                reason = "dormant_clean"
        if not all(math.isfinite(v) for v in (surprise, a_gated, p_safe, utility, tau, pr_eff)):
            raise ValueError("Non-finite wake evaluation values")
        if q_clean is not None and not math.isfinite(q_clean):
            raise ValueError("Non-finite q_rgb_low value")
        return WakeEvaluation(
            awake=awake,
            wake_reason=reason,
            surprise_score=surprise,
            p_rgb_intrinsic=float(pr_clamped),
            p_aux_intrinsic=float(_clamp01(p_aux_int)),
            peer_agreement_aux=float(_clamp01(a_aux)),
            a_aux_gated=a_gated,
            p_aux_safe=p_safe,
            utility_score=utility,
            wake_threshold=tau,
            p_rgb_token_q=float(q_clean) if q_clean is not None else None,
            p_rgb_effective=float(pr_eff),
            wake_need_mode=self.wake_need_mode,
        )

    def _resolve_wake_inputs(
        self,
        pi_rgb: float,
        p_rgb_int: Optional[float],
        p_aux_int: Optional[float],
        a_aux: Optional[float],
    ) -> tuple[float, float, float]:
        if self.wake_rule == "fault_safe_utility":
            if p_rgb_int is None or p_aux_int is None or a_aux is None:
                raise ValueError(
                    "fault_safe_utility requires explicit p_rgb_int, p_aux_int, and a_aux (fail-closed)"
                )
            return float(p_rgb_int), float(p_aux_int), float(a_aux)
        return (
            float(pi_rgb if p_rgb_int is None else p_rgb_int),
            float(1.0 if p_aux_int is None else p_aux_int),
            float(1.0 if a_aux is None else a_aux),
        )

    def should_wake(
        self,
        rgb_summary: np.ndarray,
        aux_summary: np.ndarray,
        pi_rgb: float,
        *,
        p_rgb_int: Optional[float] = None,
        p_aux_int: Optional[float] = None,
        a_aux: Optional[float] = None,
        q_rgb_low: Optional[float] = None,
    ) -> bool:
        pr_i, pa_i, aa = self._resolve_wake_inputs(pi_rgb, p_rgb_int, p_aux_int, a_aux)
        ev = self.evaluate(
            rgb_summary,
            aux_summary,
            pi_rgb_fused=float(pi_rgb),
            p_rgb_int=pr_i,
            p_aux_int=pa_i,
            a_aux=aa,
            q_rgb_low=q_rgb_low,
        )
        return ev.awake

    def route_sensor(
        self,
        aux_spatial_tokens: np.ndarray,
        rgb_summary: np.ndarray,
        aux_projected_summary: np.ndarray,
        pi_rgb: float,
        *,
        enabled: bool,
        p_rgb_int: Optional[float] = None,
        p_aux_int: Optional[float] = None,
        a_aux: Optional[float] = None,
        q_rgb_low: Optional[float] = None,
    ) -> DormancyDecision:
        pr_i, pa_i, aa = self._resolve_wake_inputs(pi_rgb, p_rgb_int, p_aux_int, a_aux)
        ev = self.evaluate(
            rgb_summary,
            aux_projected_summary,
            pi_rgb_fused=float(pi_rgb),
            p_rgb_int=pr_i,
            p_aux_int=pa_i,
            a_aux=aa,
            q_rgb_low=q_rgb_low,
        )
        if not enabled:
            return DormancyDecision(
                awake=True,
                surprise_score=ev.surprise_score,
                selected_tokens=self.pool_tokens(aux_spatial_tokens, self.active_tokens),
                wake_reason="fixed_active",
                p_aux_safe=ev.p_aux_safe,
                utility_score=ev.utility_score,
            )
        k_out = self.active_tokens if ev.awake else self.shell_tokens
        return DormancyDecision(
            awake=ev.awake,
            surprise_score=ev.surprise_score,
            selected_tokens=self.pool_tokens(aux_spatial_tokens, k_out),
            wake_reason=ev.wake_reason,
            p_aux_safe=ev.p_aux_safe,
            utility_score=ev.utility_score,
        )
