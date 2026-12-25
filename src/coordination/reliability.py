"""Descriptor extraction, 2D spatial grid token reliability, and NumPy/Torch 4D SDPA masks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional PyTorch dependency on CPU-only environments
    torch = None  # type: ignore


NON_TUNABLE_NUMERICAL_SAFETY_EPS: float = 1.0e-6
NON_TUNABLE_SPECTRAL_PROB_FLOOR: float = 1.0e-12  # Non-tunable IEEE-754 float32 division-by-zero floor


def rms_norm_np(x: np.ndarray, eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS) -> np.ndarray:
    """Exact Qwen3-VL RMSNorm (unit-weight reference) demonstrating scale invariance."""
    rms = np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
    return x / rms


def validate_token_grid_thw(n_tokens: int, token_grid_thw: Sequence[int]) -> Tuple[int, int, int]:
    """Fail-closed 2D/3D visual grid contract: `n_tokens == T * H * W` (zero silent reshape)."""
    if len(token_grid_thw) != 3:
        raise ValueError(f"Expected 3-tuple token_grid_thw (T, H, W), got {token_grid_thw}")
    t, h, w = (int(token_grid_thw[0]), int(token_grid_thw[1]), int(token_grid_thw[2]))
    if min(t, h, w) <= 0 or t * h * w != int(n_tokens):
        raise ValueError(f"Grid contract violation: token_grid_thw={(t, h, w)} != n_tokens={n_tokens}")
    return t, h, w


def factor_2d_budget(target_tokens: int) -> Tuple[int, int]:
    """Deterministic near-square 2D factorization `(H_out, W_out)` such that `H_out * W_out == target_tokens`."""
    k = int(target_tokens)
    if k <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}")
    root = int(math.isqrt(k))
    for h in range(root, 0, -1):
        if k % h == 0:
            return h, k // h
    return 1, k


def compute_2d_token_coords_yx(token_grid_thw: Sequence[int]) -> np.ndarray:
    """Normalized `(y, x)` cell-center coordinates `[T * H * W, 2]` in `(0, 1)`."""
    t, h, w = (int(token_grid_thw[0]), int(token_grid_thw[1]), int(token_grid_thw[2]))
    if min(t, h, w) <= 0:
        raise ValueError(f"Invalid token_grid_thw: {token_grid_thw}")
    yy, xx = np.meshgrid(
        (np.arange(h, dtype=np.float32) + 0.5) / h,
        (np.arange(w, dtype=np.float32) + 0.5) / w,
        indexing="ij",
    )
    plane = np.stack([yy.reshape(-1), xx.reshape(-1)], axis=-1)
    return np.tile(plane, (t, 1))


def pool_2d_scalar_grid_np(grid_hw: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """Exact NumPy 2D adaptive average pooling `[H_in, W_in] -> [H_out, W_out]` matching PyTorch start/end bins."""
    if grid_hw.ndim != 2:
        raise ValueError(f"Expected 2D scalar grid [H, W], got {grid_hw.shape}")
    h_in, w_in = grid_hw.shape
    h_out, w_out = int(out_hw[0]), int(out_hw[1])
    if min(h_in, w_in, h_out, w_out) <= 0:
        raise ValueError("Grid dimensions must be positive")
    if (h_in, w_in) == (h_out, w_out):
        return grid_hw.astype(np.float32, copy=True)
    out = np.empty((h_out, w_out), dtype=np.float32)
    for r in range(h_out):
        r0 = (r * h_in) // h_out
        r1 = max(r0 + 1, ((r + 1) * h_in + h_out - 1) // h_out)
        for c in range(w_out):
            c0 = (c * w_in) // w_out
            c1 = max(c0 + 1, ((c + 1) * w_in + w_out - 1) // w_out)
            out[r, c] = float(np.mean(grid_hw[r0:r1, c0:c1]))
    return out


def slice_image_to_token_pixel_blocks(
    image_hwc: np.ndarray,
    token_grid_thw: Sequence[int],
) -> np.ndarray:
    """
    Partition an HWC `[0, 1]` sensor frame onto `token_grid_thw = (T, H_tok, W_tok)` cells,
    returning uniform `[N_tok, P_h, P_w, C]` pixel blocks aligned with the 2D token grid.
    """
    arr = np.clip(np.asarray(image_hwc, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 3 or arr.shape[2] < 1:
        raise ValueError(f"Expected 3D HWC image, got {arr.shape}")
    h_in, w_in, ch = arr.shape
    t, h_tok, w_tok = (int(token_grid_thw[0]), int(token_grid_thw[1]), int(token_grid_thw[2]))
    if min(t, h_tok, w_tok) <= 0:
        raise ValueError(f"Invalid token_grid_thw: {token_grid_thw}")
    # Choose uniform sub-block size via integer upsampling when h_in/w_in is not evenly divisible
    p_h = max(2, (h_in + h_tok - 1) // h_tok)
    p_w = max(2, (w_in + w_tok - 1) // w_tok)
    target_h, target_w = h_tok * p_h, w_tok * p_w
    if (h_in, w_in) != (target_h, target_w):
        yi = np.minimum((np.arange(target_h) * h_in) // target_h, h_in - 1)
        xi = np.minimum((np.arange(target_w) * w_in) // target_w, w_in - 1)
        arr = arr[yi][:, xi]
    blocks_2d = arr.reshape(h_tok, p_h, w_tok, p_w, ch).transpose(0, 2, 1, 3, 4).reshape(h_tok * w_tok, p_h, p_w, ch)
    if t == 1:
        return blocks_2d.astype(np.float32, copy=False)
    return np.tile(blocks_2d, (t, 1, 1, 1)).astype(np.float32, copy=False)


def align_scorer_mask_to_token_blocks_np(
    mask_hw: np.ndarray,
    token_grid_thw: Sequence[int],
    *,
    block_hw: Tuple[int, int],
) -> np.ndarray:
    """
    Resample a 2D `[H_img, W_img]` `[0, 1]` corruption mask onto the exact `(H_tok * block_h, W_tok * block_w)`
    processor canvas via 2D bilinear interpolation and average over each `(block_h, block_w)` merged token cell.
    Ensures scorer masks share the identical full-frame resize + block geometry as processor-aligned pixel blocks.
    """
    arr = np.clip(np.asarray(mask_hw, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask [H, W], got {arr.shape}")
    h_in, w_in = arr.shape
    t_tok, h_tok, w_tok = (int(token_grid_thw[0]), int(token_grid_thw[1]), int(token_grid_thw[2]))
    b_h, b_w = int(block_hw[0]), int(block_hw[1])
    if min(h_in, w_in, t_tok, h_tok, w_tok, b_h, b_w) <= 0:
        raise ValueError("Invalid dimensions for mask-to-token block alignment")
    target_h, target_w = h_tok * b_h, w_tok * b_w
    if (h_in, w_in) != (target_h, target_w):
        # Exact pixel-center-aligned 2D bilinear resampling matching standard image processor resize
        ys = np.clip((np.arange(target_h, dtype=np.float32) + 0.5) * (h_in / target_h) - 0.5, 0.0, max(0, h_in - 1))
        xs = np.clip((np.arange(target_w, dtype=np.float32) + 0.5) * (w_in / target_w) - 0.5, 0.0, max(0, w_in - 1))
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.minimum(y0 + 1, h_in - 1)
        x1 = np.minimum(x0 + 1, w_in - 1)
        wy = (ys - y0)[:, None]
        wx = (xs - x0)[None, :]
        top = (1.0 - wx) * arr[y0[:, None], x0[None, :]] + wx * arr[y0[:, None], x1[None, :]]
        bot = (1.0 - wx) * arr[y1[:, None], x0[None, :]] + wx * arr[y1[:, None], x1[None, :]]
        arr = ((1.0 - wy) * top + wy * bot).astype(np.float32)
    pooled_2d = arr.reshape(h_tok, b_h, w_tok, b_w).mean(axis=(1, 3)).astype(np.float32)
    if t_tok == 1:
        return pooled_2d
    return np.tile(pooled_2d, (t_tok, 1))


def reconstruct_processor_aligned_pixel_blocks(
    raw_pixel_values,
    raw_grid_thw,
    token_grid_thw: Sequence[int],
    *,
    spatial_merge_size: int,
    vision_patch_size: int,
    temporal_patch_size: int,
    vision_in_channels: int,
    do_normalize: bool,
    image_mean: Sequence[float],
    image_std: Sequence[float],
) -> np.ndarray:
    """
    Fail-closed exact inverse of HuggingFace Qwen2VL/Qwen3VL `image_processor` patchification + normalization:
    Reconstructs `[N_tok, m*patch_size, m*patch_size, C]` `[0, 1]` pixel blocks directly from `pixel_values`
    (`(T*H_raw*W_raw, C*t_p*p*p)` ordered via `(t_tok, h_tok, w_tok, m_h, m_w, C, t_p, p_h, p_w)`).
    Raises `RuntimeError` immediately on any layout or shape mismatch (zero silent fallback).
    """
    t_tok, h_tok, w_tok = (int(token_grid_thw[0]), int(token_grid_thw[1]), int(token_grid_thw[2]))
    n_tok = t_tok * h_tok * w_tok
    m = int(spatial_merge_size)
    p_sz = int(vision_patch_size)
    t_p = int(temporal_patch_size)
    ch = int(vision_in_channels)
    if min(t_tok, h_tok, w_tok, m, p_sz, t_p, ch) <= 0:
        raise RuntimeError("Invalid vision patchify hyperparameters for processor block reconstruction")

    pv = (
        raw_pixel_values.detach().float().cpu().numpy()
        if hasattr(raw_pixel_values, "detach")
        else np.asarray(raw_pixel_values, dtype=np.float32)
    )
    if pv.ndim == 3 and pv.shape[0] == 1:
        pv = pv[0]
    raw_arr = (
        raw_grid_thw.detach().cpu().numpy()
        if hasattr(raw_grid_thw, "detach")
        else np.asarray(raw_grid_thw, dtype=np.int64)
    )
    raw_flat = raw_arr.reshape(-1)
    if raw_flat.size != 3:
        raise RuntimeError(f"Expected 3-element raw_grid_thw, got shape {raw_arr.shape}")
    t_raw, h_raw, w_raw = int(raw_flat[0]), int(raw_flat[1]), int(raw_flat[2])
    n_raw = t_raw * h_raw * w_raw
    expected_dim = ch * t_p * p_sz * p_sz

    if (
        pv.ndim != 2
        or pv.shape != (n_raw, expected_dim)
        or (t_raw, h_raw, w_raw) != (t_tok, h_tok * m, w_tok * m)
        or n_raw != n_tok * m * m
    ):
        raise RuntimeError(
            f"Fail-closed processor pixel_values layout mismatch: got shape={pv.shape}, "
            f"raw_grid={(t_raw, h_raw, w_raw)}, token_grid={(t_tok, h_tok, w_tok)}, "
            f"expected={(n_raw, expected_dim)} with merge_size={m}"
        )

    blocks = pv.reshape(t_tok, h_tok, w_tok, m, m, ch, t_p, p_sz, p_sz).mean(axis=6)
    blocks = blocks.transpose(0, 1, 2, 3, 6, 4, 7, 5).reshape(n_tok, m * p_sz, m * p_sz, ch)
    if do_normalize:
        mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 1, ch)
        std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 1, ch)
        blocks = blocks * std + mean
    return np.clip(blocks, 0.0, 1.0).astype(np.float32)


def extract_aligned_patch_physics_descriptors(
    token_pixel_blocks: np.ndarray,
    token_grid_thw: Sequence[int],
    *,
    overexposure_thresh: float,
    contrast_denom_floor: float,
    grad_energy_scale: float,
    eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
) -> np.ndarray:
    """
    Compute 3-D single-sensor pre-ViT physical patch descriptors `[N_tok, 3]` aligned 1-to-1 with `token_grid_thw`
    BEFORE 27-layer ViT self-attention homogenizes smooth local glare:
      phys_f[0]: clipped/near-saturation highlight pixel fraction in [0, 1]
      phys_f[1]: normalized local patch luminance contrast `std / (mean + floor)` in [0, 1]
      phys_f[2]: bounded 2D spatial high-frequency finite-difference gradient energy in [0, 1)
    """
    blocks = np.asarray(token_pixel_blocks, dtype=np.float32)
    if blocks.ndim != 4 or blocks.shape[0] < 1 or blocks.shape[-1] < 1:
        raise ValueError(f"Expected 4D token_pixel_blocks [N_tok, P_h, P_w, C], got {blocks.shape}")
    if not np.isfinite(blocks).all():
        raise ValueError("Non-finite values in token_pixel_blocks")
    n_tok, p_h, p_w, _ = blocks.shape
    validate_token_grid_thw(n_tok, token_grid_thw)
    clipped = np.clip(blocks, 0.0, 1.0)
    lum = np.mean(clipped, axis=-1)  # [N_tok, P_h, P_w]

    overexp = np.mean(lum >= float(overexposure_thresh), axis=(1, 2)).astype(np.float32)
    mean_lum = np.mean(lum, axis=(1, 2))
    std_lum = np.std(lum, axis=(1, 2))
    contrast = np.clip(
        std_lum / (mean_lum + float(contrast_denom_floor) + float(eps)),
        0.0,
        1.0,
    ).astype(np.float32)

    dy_sq = (
        np.mean(np.square(lum[:, 1:, :] - lum[:, :-1, :]), axis=(1, 2))
        if p_h >= 2 else np.zeros(n_tok, dtype=np.float32)
    )
    dx_sq = (
        np.mean(np.square(lum[:, :, 1:] - lum[:, :, :-1]), axis=(1, 2))
        if p_w >= 2 else np.zeros(n_tok, dtype=np.float32)
    )
    grad_raw = 0.5 * (dy_sq + dx_sq)
    scale = max(float(grad_energy_scale), float(eps))
    hf_grad = (1.0 - np.exp(-grad_raw / scale)).astype(np.float32)
    return np.stack([overexp, contrast, np.clip(hf_grad, 0.0, 1.0)], axis=-1).astype(np.float32)


@dataclass
class DescriptorStandardizer:
    """Stage-local Z-score standardizer fitted strictly on training descriptors (zero test leakage)."""

    mean: np.ndarray
    std: np.ndarray
    active: Optional[np.ndarray] = None

    @classmethod
    def fit(cls, descriptors: np.ndarray, *, min_std: float) -> "DescriptorStandardizer":
        if descriptors.ndim != 2 or descriptors.shape[0] < 2:
            raise ValueError(f"Expected 2D descriptors [N>=2, D], got {descriptors.shape}")
        if not np.isfinite(descriptors).all() or min_std <= 0:
            raise ValueError("Invalid training descriptors or scale")
        mu = np.mean(descriptors.astype(np.float32), axis=0)
        sd = np.maximum(np.std(descriptors.astype(np.float32), axis=0), min_std).astype(np.float32)
        active = np.ptp(descriptors.astype(np.float32), axis=0) > 0
        return cls(mean=mu, std=sd, active=active)

    def transform(self, desc: np.ndarray) -> np.ndarray:
        if desc.shape[-1] != self.mean.size or not np.isfinite(desc).all():
            raise ValueError("Invalid descriptor")
        z = ((desc.astype(np.float32) - self.mean) / self.std).astype(np.float32)
        if self.active is not None:
            z[..., ~self.active] = 0
        return z


def compute_outcome_contrastive_reliability_target(
    unimodal_true_prob: float,
    *,
    num_choices: int,
    sharpness: float,
    chance_margin: float,
    floor: float,
) -> float:
    """Uncalibrated unimodal task-outcome proxy score (zero corruption-type labels)."""
    chance = 1.0 / max(2, int(num_choices))
    midpoint = chance + float(chance_margin)
    z = float(np.clip(float(sharpness) * (float(unimodal_true_prob) - midpoint), -20.0, 20.0))
    sig = 1.0 / (1.0 + float(np.exp(-z)))
    return float(floor + (1.0 - 2.0 * float(floor)) * sig)


def compute_unit_token_summary_np(
    patch_feats: np.ndarray,
    eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
) -> np.ndarray:
    """Scale-invariant mean direction of per-token unit vectors (immune to single-patch spike norm blowup)."""
    if patch_feats.ndim != 2 or patch_feats.shape[0] < 1:
        raise ValueError(f"Expected 2D patch_feats [N>=1, D], got shape {patch_feats.shape}")
    feats = patch_feats.astype(np.float32, copy=False)
    norms = np.linalg.norm(feats, axis=-1, keepdims=True)
    unit_feats = feats / (norms + eps)
    mean_dir = np.mean(unit_feats, axis=0)
    return (mean_dir / (np.linalg.norm(mean_dir) + eps)).astype(np.float32)


def extract_semantic_reliability_descriptor(
    patch_feats: np.ndarray,
    peer_summaries: Optional[Sequence[np.ndarray]] = None,
    eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
) -> np.ndarray:
    """Compute 6-D scale-invariant global reliability descriptor from frozen encoder patch tokens [N, D]."""
    if patch_feats.ndim != 2:
        raise ValueError(f"Expected 2D patch_feats [N, D], got shape {patch_feats.shape}")
    n_tok, dim = patch_feats.shape
    norms = np.linalg.norm(patch_feats, axis=-1, keepdims=True)
    unit_feats = patch_feats / (norms + eps)

    # Compute exact singular-value power spectrum via smaller N x N Gram matrix when N <= D
    if n_tok <= dim:
        gram = (unit_feats @ unit_feats.T).astype(np.float64)
        power = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    else:
        sv = np.linalg.svd(unit_feats, full_matrices=False, compute_uv=False)
        power = np.square(sv)
    power_sum = float(np.sum(power))
    if power_sum <= eps:
        eff_rank_norm = 0.0
    else:
        p = power / power_sum
        p_pos = p[p > NON_TUNABLE_SPECTRAL_PROB_FLOOR]
        entropy = -float(np.sum(p_pos * np.log(p_pos)))
        eff_rank_norm = float(np.exp(entropy) / max(1, min(n_tok, dim)))

    centered = patch_feats - np.mean(patch_feats, axis=0, keepdims=True)
    total_energy = float(np.mean(np.square(patch_feats)) + eps)
    contrast_ratio = float(np.clip(np.mean(np.square(centered)) / total_energy, 0.0, 1.0))

    if n_tok > 1:
        adj_cos = np.sum(unit_feats[:-1] * unit_feats[1:], axis=-1)
        adj_dissim = float(np.clip(0.5 * (1.0 - np.mean(adj_cos)), 0.0, 1.0))
        diff_energy = float(np.mean(np.square(patch_feats[1:] - patch_feats[:-1])))
        grad_ratio = float(np.clip(diff_energy / (2.0 * total_energy), 0.0, 1.0))
    else:
        adj_dissim = 0.0
        grad_ratio = 0.0

    self_summary = compute_unit_token_summary_np(patch_feats, eps=eps)
    if peer_summaries and len(peer_summaries) > 0:
        sims = []
        for peer in peer_summaries:
            p_unit = peer / (np.linalg.norm(peer) + eps)
            if self_summary.shape != p_unit.shape:
                raise ValueError("Sensor summaries require a shared feature space")
            sims.append(float(np.dot(self_summary, p_unit)))
        max_cos = float(np.max(sims))
        spread_cos = float(np.max(sims) - np.min(sims)) if len(sims) > 1 else 0.0
    else:
        max_cos = 0.0
        spread_cos = 0.0

    return np.array(
        [eff_rank_norm, contrast_ratio, adj_dissim, grad_ratio, max_cos, spread_cos],
        dtype=np.float32,
    )


def extract_2d_token_reliability_descriptors(
    patch_feats: np.ndarray,
    token_grid_thw: Sequence[int],
    eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
) -> np.ndarray:
    """
    Compute 4-D true 2D neighborhood intrinsic reliability descriptors `[N, 4]` on grid `(T, H, W)`:
      loc_f[0]: 3x3 2D neighborhood uncentered Roy-Vetterli power spectral rank in [0, 1]
      loc_f[1]: 3x3 2D neighborhood centered variance-to-energy contrast ratio in [0, 1]
      loc_f[2]: 2D 4-connected neighbor cosine dissimilarity in [0, 1]
      loc_f[3]: token L2-norm deviation anomaly from frame median in [0, 1)
    """
    if patch_feats.ndim != 2:
        raise ValueError(f"Expected 2D patch_feats [N, D], got {patch_feats.shape}")
    n_tok, dim = patch_feats.shape
    t, h, w = validate_token_grid_thw(n_tok, token_grid_thw)
    feats = patch_feats.astype(np.float32)
    norms = np.linalg.norm(feats, axis=-1)
    med_norm = float(np.median(norms)) + eps
    unit = feats / (norms[:, None] + eps)

    feats_grid = feats.reshape(t, h, w, dim)
    unit_grid = unit.reshape(t, h, w, dim)
    norm_grid = norms.reshape(t, h, w)
    out = np.empty((t, h, w, 4), dtype=np.float32)

    for ti in range(t):
        fg = feats_grid[ti]
        ug = unit_grid[ti]
        ng = norm_grid[ti]
        for r in range(h):
            r0, r1 = max(0, r - 1), min(h, r + 2)
            for c in range(w):
                c0, c1 = max(0, c - 1), min(w, c + 2)
                win_f = fg[r0:r1, c0:c1].reshape(-1, dim)
                win_u = ug[r0:r1, c0:c1].reshape(-1, dim)
                k_win = win_u.shape[0]
                if k_win <= 1:
                    loc_rank = 1.0
                    loc_contrast = 0.0
                else:
                    gram = (win_u @ win_u.T).astype(np.float64)
                    eig = np.maximum(np.linalg.eigvalsh(gram), 0.0)
                    esum = float(np.sum(eig))
                    if esum <= eps:
                        loc_rank = 0.0
                    else:
                        p = eig / esum
                        p_pos = p[p > NON_TUNABLE_SPECTRAL_PROB_FLOOR]
                        ent = -float(np.sum(p_pos * np.log(p_pos)))
                        loc_rank = float(np.clip(np.exp(ent) / min(k_win, dim), 0.0, 1.0))
                    centered = win_f - np.mean(win_f, axis=0, keepdims=True)
                    energy = float(np.mean(np.square(win_f)) + eps)
                    loc_contrast = float(np.clip(np.mean(np.square(centered)) / energy, 0.0, 1.0))

                nbs = []
                if r > 0:
                    nbs.append(ug[r - 1, c])
                if r + 1 < h:
                    nbs.append(ug[r + 1, c])
                if c > 0:
                    nbs.append(ug[r, c - 1])
                if c + 1 < w:
                    nbs.append(ug[r, c + 1])
                if nbs:
                    nb_cos = float(np.mean([np.dot(ug[r, c], nb) for nb in nbs]))
                    loc_dissim = float(np.clip(0.5 * (1.0 - nb_cos), 0.0, 1.0))
                else:
                    loc_dissim = 0.0

                norm_anom = float(1.0 - np.exp(-abs(float(ng[r, c]) - med_norm) / med_norm))
                out[ti, r, c] = (loc_rank, loc_contrast, loc_dissim, norm_anom)

    return out.reshape(n_tok, 4)


def populate_peer_agreement_features(
    base_desc: np.ndarray,
    self_summary: np.ndarray,
    peer_summaries: Sequence[np.ndarray],
    eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
) -> np.ndarray:
    """Dynamically populate cross-modal cosine agreement features f[4] (`max_cos`) and f[5] (`spread_cos`)."""
    out = np.array(base_desc, dtype=np.float32, copy=True)
    if not peer_summaries:
        out[4] = 0.0
        out[5] = 0.0
        return out
    s_u = self_summary / (np.linalg.norm(self_summary) + eps)
    sims = []
    for peer in peer_summaries:
        p_u = peer / (np.linalg.norm(peer) + eps)
        if s_u.shape != p_u.shape:
            raise ValueError("Sensor summaries require a shared feature space")
        sims.append(float(np.dot(s_u, p_u)))
    out[4] = float(np.max(sims))
    out[5] = float(np.max(sims) - np.min(sims)) if len(sims) > 1 else 0.0
    return out


def pixel_luminance_entropy_gate_3line(
    image_rgb: np.ndarray,
    *,
    bins: int,
    brightness_weight: float,
    floor: float,
    eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
) -> float:
    """Baseline B2: 0-parameter 3-line whole-frame pixel brightness + global histogram entropy heuristic."""
    lum = np.clip(np.mean(image_rgb, axis=-1), 0.0, 1.0)
    hist, _ = np.histogram(lum, bins=bins, range=(0.0, 1.0), density=False)
    p = hist.astype(np.float64) / (lum.size + eps)
    ent_norm = -float(np.sum(p * np.log(p + eps))) / np.log(bins)
    return float(np.clip(brightness_weight * float(np.mean(lum)) + (1.0 - brightness_weight) * ent_norm, floor, 1.0))


def build_4d_log_reliability_attn_bias_np(
    seq_len: int,
    modality_spans: Dict[int, Tuple[int, int]],
    precisions: np.ndarray,
    *,
    layer_gamma: float,
    ref_span_tokens: int,
    min_eps: float,
    bias_text_queries_only: bool = True,
    text_query_start: Optional[int] = None,
    bias_cross_stream_visual: bool = False,
    token_precisions: Optional[Dict[int, np.ndarray]] = None,
    token_gamma: float = 0.0,
) -> np.ndarray:
    """
    Construct exact 4D causal + span-corrected + mean-ratio-normalized token log-reliability bias [B, 1, S, S]:
      b_{b,m,i} = gamma_l * log(pi_{b,m}) - (1 - pi_{b,m}) * log(max(1, |I_m| / K_ref))
                  + gamma_token * log(pi_{b,m,i} / mean_j(pi_{b,m,j}))
    (Note: by Jensen's inequality, the arithmetic mean of `log(pi_i / mean(pi))` is <= 0 with equality iff uniform.)
    """
    if precisions.ndim != 2:
        raise ValueError(f"Expected precisions [B, M], got shape {precisions.shape}")
    bsz = precisions.shape[0]
    causal = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
    mask_4d = np.broadcast_to(causal, (bsz, 1, seq_len, seq_len)).copy()

    safe_pi = np.clip(precisions.astype(np.float32), min_eps, 1.0)
    base_log_pi = float(layer_gamma) * np.log(safe_pi)

    if text_query_start is not None:
        q_start = int(text_query_start)
    elif bias_text_queries_only and len(modality_spans) > 0:
        q_start = max(end for _, end in modality_spans.values())
    else:
        q_start = 0
    if not bias_text_queries_only:
        q_start = 0

    for mod_idx, (start, end) in modality_spans.items():
        if start < 0 or end > seq_len or start >= end:
            raise ValueError(f"Invalid span ({start}, {end}) for seq_len={seq_len}")
        span_len = end - start
        mult_penalty = (1.0 - safe_pi[:, mod_idx]) * float(np.log(max(1.0, span_len / max(1, ref_span_tokens))))
        bias_col = (base_log_pi[:, mod_idx] - mult_penalty)[:, None, None, None]
        if token_precisions and mod_idx in token_precisions and token_gamma > 0.0:
            tp = np.asarray(token_precisions[mod_idx], dtype=np.float32)
            if tp.ndim == 1:
                tp = np.broadcast_to(tp[None, :], (bsz, tp.size))
            if tp.shape != (bsz, span_len):
                raise ValueError(f"Token precision shape {tp.shape} != {(bsz, span_len)} for modality {mod_idx}")
            safe_tp = np.clip(tp, min_eps, 1.0)
            mean_tp = np.maximum(np.mean(safe_tp, axis=-1, keepdims=True), min_eps)
            tok_rel = float(token_gamma) * np.log(safe_tp / mean_tp)
            bias_col = bias_col + tok_rel[:, None, None, :]
        if q_start < seq_len:
            mask_4d[:, :, q_start:, start:end] = mask_4d[:, :, q_start:, start:end] + bias_col
        if bias_text_queries_only and bias_cross_stream_visual:
            for other_idx, (o_start, o_end) in modality_spans.items():
                if other_idx == mod_idx:
                    continue
                q_lo = max(o_start, end)
                q_hi = min(o_end, q_start)
                if q_lo < q_hi:
                    mask_4d[:, :, q_lo:q_hi, start:end] = mask_4d[:, :, q_lo:q_hi, start:end] + bias_col

    return mask_4d


def build_4d_log_reliability_attn_bias_torch(
    seq_len: int,
    modality_spans: Dict[int, Tuple[int, int]],
    precisions: "torch.Tensor",
    *,
    layer_gamma: "float | torch.Tensor",
    ref_span_tokens: int,
    min_eps: float,
    bias_text_queries_only: bool = True,
    text_query_start: Optional[int] = None,
    bias_cross_stream_visual: bool = False,
    token_precisions: Optional[Dict[int, "torch.Tensor"]] = None,
    token_gamma: float = 0.0,
    dtype: Optional["torch.dtype"] = None,
) -> "torch.Tensor":
    """PyTorch differentiable 4D SDPA attention mask [B, 1, S, S] with mean-ratio-normalized token bias."""
    if torch is None:
        raise RuntimeError("PyTorch is required for build_4d_log_reliability_attn_bias_torch.")
    bsz = precisions.shape[0]
    target_dtype = dtype or precisions.dtype
    device = precisions.device

    causal = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=torch.float32),
        diagonal=1,
    )
    mask_4d = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
    safe_pi = torch.clamp(precisions.float(), min=min_eps, max=1.0)
    base_log_pi = layer_gamma * torch.log(safe_pi)

    if text_query_start is not None:
        q_start = int(text_query_start)
    elif bias_text_queries_only and len(modality_spans) > 0:
        q_start = max(end for _, end in modality_spans.values())
    else:
        q_start = 0
    if not bias_text_queries_only:
        q_start = 0

    for mod_idx, (start, end) in modality_spans.items():
        span_len = end - start
        mult_factor = float(np.log(max(1.0, span_len / max(1, ref_span_tokens))))
        col_bias = (base_log_pi[:, mod_idx] - (1.0 - safe_pi[:, mod_idx]) * mult_factor).view(bsz, 1, 1, 1)
        if token_precisions and mod_idx in token_precisions and token_gamma > 0.0:
            tp = token_precisions[mod_idx].to(device=device, dtype=torch.float32)
            if tp.ndim == 1:
                tp = tp.unsqueeze(0).expand(bsz, -1)
            if tp.shape != (bsz, span_len):
                raise ValueError(f"Token precision shape {tuple(tp.shape)} != {(bsz, span_len)} for modality {mod_idx}")
            safe_tp = torch.clamp(tp, min=min_eps, max=1.0)
            mean_tp = torch.clamp(safe_tp.mean(dim=-1, keepdim=True), min=min_eps)
            tok_rel = float(token_gamma) * torch.log(safe_tp / mean_tp)
            col_bias = col_bias + tok_rel.view(bsz, 1, 1, span_len)
        if q_start < seq_len:
            mask_4d[:, :, q_start:, start:end] = mask_4d[:, :, q_start:, start:end] + col_bias
        if bias_text_queries_only and bias_cross_stream_visual:
            for other_idx, (o_start, o_end) in modality_spans.items():
                if other_idx == mod_idx:
                    continue
                q_lo = max(o_start, end)
                q_hi = min(o_end, q_start)
                if q_lo < q_hi:
                    mask_4d[:, :, q_lo:q_hi, start:end] = mask_4d[:, :, q_lo:q_hi, start:end] + col_bias

    return mask_4d.to(dtype=target_dtype)


def gate_deepstack_visual_embeds(
    hidden_states: np.ndarray,
    deepstack_embeds: np.ndarray,
    pi_rgb: float | np.ndarray,
    enabled: bool = True,
    *,
    gate_power: float = 1.0,
) -> np.ndarray:
    """Gate Qwen3-VL intermediate DeepStack RGB residual injection (`pi_rgb ** gate_power`, scalar or `[N, 1]`)."""
    if not enabled:
        return hidden_states + deepstack_embeds
    if not math.isfinite(gate_power) or gate_power <= 0:
        raise ValueError(f"Invalid DeepStack gate_power: {gate_power}")
    if isinstance(pi_rgb, np.ndarray) and pi_rgb.ndim == 1:
        if pi_rgb.shape[0] != deepstack_embeds.shape[0]:
            raise ValueError("Per-token DeepStack gate length mismatch")
        eff = np.power(np.clip(pi_rgb, 0.0, 1.0), float(gate_power))
        return hidden_states + eff[:, None] * deepstack_embeds
    eff_s = float(np.power(np.clip(float(pi_rgb), 0.0, 1.0), float(gate_power)))
    return hidden_states + eff_s * deepstack_embeds
