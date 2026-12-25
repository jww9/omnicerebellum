"""
Counterfactual sensor degradations & permutation causality diagnostics:
  - Full-frame low-light & white-out glare (dark, glare)
  - Raw sensor-plane local white-out glare + smooth edge bloom (local_glare; returns scorer-only mask)
  - Raw sensor-plane auxiliary occlusion block + impulse spikes BEFORE frozen encoder (raw_fault; returns scorer-only mask)
  - Post-encoder synthetic feature stress (fault; reported separately from raw sensor-plane fault)
  - Fixed-budget inter-stream & intra-stream spatial token permutation causality diagnostics
"""
from __future__ import annotations

import hashlib
from typing import Callable, Tuple

import numpy as np


def sample_corruption_rng(seed: int, stage: int, split: str, sample_id: str, regime: str) -> np.random.Generator:
    """Derive a deterministic per-sample, per-regime RNG independent of loader row order."""
    digest = hashlib.sha256(f"{seed}:{stage}:{split}:{sample_id}:{regime}".encode("utf-8")).digest()
    entropy = np.frombuffer(digest[:16], dtype=np.uint32)
    return np.random.default_rng(entropy)


def degrade_rgb_dark_low_light(
    image_rgb: np.ndarray,
    rng: np.random.Generator,
    *,
    exposure_scale: float,
    read_noise_std: float,
    photon_scale: float,
) -> np.ndarray:
    """Low-light photon shot + sensor read noise."""
    attenuated = np.clip(image_rgb, 0.0, 1.0) * exposure_scale
    shot = rng.poisson(np.maximum(attenuated * photon_scale, 0.0)) / photon_scale
    read = rng.normal(0.0, read_noise_std, size=image_rgb.shape)
    return np.clip(shot + read, 0.0, 1.0).astype(np.float32)


def degrade_rgb_whiteout_glare_fog(
    image_rgb: np.ndarray,
    rng: np.random.Generator,
    *,
    atmospheric_veil: float,
    contrast_keep: float,
    bloom_noise_std: float,
) -> np.ndarray:
    """Full-frame high-luminance white-out glare / dense backlit fog."""
    veil = atmospheric_veil + rng.normal(0.0, bloom_noise_std, size=image_rgb.shape)
    glare = contrast_keep * np.clip(image_rgb, 0.0, 1.0) + (1.0 - contrast_keep) * veil
    return np.clip(glare, 0.0, 1.0).astype(np.float32)


def degrade_rgb_local_glare(
    image_rgb: np.ndarray,
    rng: np.random.Generator,
    *,
    min_area_frac: float,
    max_area_frac: float,
    atmospheric_veil: float,
    contrast_keep: float,
    bloom_sigma_frac: float,
    bloom_noise_std: float,
    num_modes: int,
    rect_aspect_min: float,
    rect_aspect_max: float,
    rect_side_min: float,
    rect_side_max: float,
    min_spatial_scale_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Raw sensor-plane local half-frame or rectangular whiteout glare with smooth bloom feathering.
    Returns `(corrupted_rgb [H, W, 3], glare_mask_hw [H, W])`.
    `glare_mask_hw` is strictly reserved for offline scorer evaluation (never passed to model or trainer).
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC 3-channel RGB image, got {image_rgb.shape}")
    if (not (1 <= int(num_modes) <= 5)
            or not (0 < rect_aspect_min <= rect_aspect_max)
            or not (0 < rect_side_min <= rect_side_max <= 1.0)
            or min_spatial_scale_eps <= 0):
        raise ValueError("Invalid local glare geometry parameters")
    h, w, _ = image_rgb.shape
    area_frac = float(rng.uniform(min_area_frac, max_area_frac))
    mode = int(rng.integers(0, int(num_modes)))  # 0: left, 1: right, 2: top, 3: bottom, 4: interior/corner rectangle
    yy, xx = np.meshgrid(
        (np.arange(h, dtype=np.float32) + 0.5) / max(1, h),
        (np.arange(w, dtype=np.float32) + 0.5) / max(1, w),
        indexing="ij",
    )
    sigma = max(float(min_spatial_scale_eps), float(bloom_sigma_frac))
    if mode == 0:
        dist = np.maximum(0.0, xx - area_frac)
    elif mode == 1:
        dist = np.maximum(0.0, (1.0 - area_frac) - xx)
    elif mode == 2:
        dist = np.maximum(0.0, yy - area_frac)
    elif mode == 3:
        dist = np.maximum(0.0, (1.0 - area_frac) - yy)
    else:
        aspect = float(rng.uniform(rect_aspect_min, rect_aspect_max))
        bh = float(np.clip(np.sqrt(area_frac / aspect), rect_side_min, rect_side_max))
        bw = float(np.clip(area_frac / bh, rect_side_min, rect_side_max))
        cy = float(rng.uniform(0.5 * bh, 1.0 - 0.5 * bh))
        cx = float(rng.uniform(0.5 * bw, 1.0 - 0.5 * bw))
        dy = np.maximum(0.0, np.abs(yy - cy) - 0.5 * bh)
        dx = np.maximum(0.0, np.abs(xx - cx) - 0.5 * bw)
        dist = np.hypot(dy, dx)

    mask_hw = np.exp(-0.5 * np.square(dist / sigma)).astype(np.float32)
    mask_3d = mask_hw[..., None]
    clean = np.clip(image_rgb, 0.0, 1.0).astype(np.float32)
    veil = float(atmospheric_veil) + rng.normal(0.0, bloom_noise_std, size=clean.shape).astype(np.float32)
    glared = float(contrast_keep) * clean + (1.0 - float(contrast_keep)) * veil
    blended = (1.0 - mask_3d) * clean + mask_3d * glared
    return np.clip(blended, 0.0, 1.0).astype(np.float32), mask_hw


def degrade_aux_raw_sensor_fault(
    aux_image_3ch: np.ndarray,
    rng: np.random.Generator,
    *,
    min_block_frac: float,
    max_block_frac: float,
    dead_fill_value: float,
    spike_prob: float,
    spike_value: float,
    spike_positive_prob: float,
    min_spatial_scale_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Raw sensor-plane auxiliary corruption BEFORE frozen ViT encoding:
    contiguous dead occlusion block + high-amplitude salt/pepper impulse spikes.
    Returns `(corrupted_aux [H, W, 3], fault_mask_hw [H, W])` (mask is scorer-only).
    """
    if aux_image_3ch.ndim != 3 or aux_image_3ch.shape[2] != 3:
        raise ValueError(f"Expected HWC 3-channel auxiliary frame, got {aux_image_3ch.shape}")
    if not (0.0 < spike_positive_prob < 1.0) or min_spatial_scale_eps <= 0:
        raise ValueError("spike_positive_prob must be in (0, 1) and min_spatial_scale_eps > 0")
    h, w, _ = aux_image_3ch.shape
    corrupted = np.clip(aux_image_3ch, 0.0, 1.0).astype(np.float32).copy()
    mask_hw = np.zeros((h, w), dtype=np.float32)

    area_frac = float(rng.uniform(min_block_frac, max_block_frac))
    bh = max(1, min(h, int(round(h * np.sqrt(area_frac)))))
    bw = max(1, min(w, int(round(w * (area_frac / max(float(min_spatial_scale_eps), bh / h))))))
    y0 = int(rng.integers(0, max(1, h - bh + 1)))
    x0 = int(rng.integers(0, max(1, w - bw + 1)))
    corrupted[y0 : y0 + bh, x0 : x0 + bw, :] = float(dead_fill_value)
    mask_hw[y0 : y0 + bh, x0 : x0 + bw] = 1.0

    if spike_prob > 0.0:
        spike_sel = rng.random((h, w)) < float(spike_prob)
        polarity = rng.random((h, w)) < float(spike_positive_prob)
        hi = float(spike_value)
        lo = float(1.0 - spike_value)
        vals = np.where(polarity, hi, lo).astype(np.float32)
        corrupted[spike_sel] = vals[spike_sel, None]
        mask_hw[spike_sel] = 1.0

    return np.clip(corrupted, 0.0, 1.0).astype(np.float32), mask_hw


def degrade_aux_sensor_fault(
    aux_feats: np.ndarray,
    rng: np.random.Generator,
    *,
    dead_channel_ratio: float,
    spike_std: float,
) -> np.ndarray:
    """Post-encoder synthetic feature stress (kept separate from raw sensor-plane fault)."""
    corrupted = aux_feats.copy().astype(np.float32)
    mask = rng.random(corrupted.shape) < dead_channel_ratio
    noise = rng.normal(0.0, spike_std, size=corrupted.shape).astype(np.float32)
    corrupted[mask] = noise[mask]
    return corrupted


def spatial_token_permutation_order(token_precisions: np.ndarray) -> np.ndarray:
    """
    Deterministic fixed-budget intra-modality spatial reliability permutation:
    reverses rank alignment (assigning the highest reliability weight to the lowest-rated
    spatial token and vice versa) while preserving exact multiset, mean, and token count.
    """
    arr = np.asarray(token_precisions, dtype=np.float32).reshape(-1)
    n = arr.size
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    asc = np.argsort(arr, kind="mergesort")
    perm = np.empty(n, dtype=np.int64)
    perm[asc] = asc[::-1]
    return perm


def permutation_causality_drop(
    eval_fn_with_precisions: Callable[[np.ndarray], float],
    calibrated_precisions: np.ndarray,
) -> Tuple[float, float, float]:
    """Inter-stream reliability swap diagnostic (arXiv:2606.26473)."""
    if calibrated_precisions.ndim != 2 or calibrated_precisions.shape[1] < 2:
        raise ValueError("calibrated_precisions must have shape [N, M>=2].")
    normal_acc = float(eval_fn_with_precisions(calibrated_precisions))
    swapped = calibrated_precisions.copy()
    swapped[:, 0], swapped[:, 1] = calibrated_precisions[:, 1], calibrated_precisions[:, 0]
    swapped_acc = float(eval_fn_with_precisions(swapped))
    return normal_acc, swapped_acc, float(normal_acc - swapped_acc)
