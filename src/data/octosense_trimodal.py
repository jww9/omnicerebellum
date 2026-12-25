"""Hardware-synchronized, stereo-rectified tri-modal (`RGB + Metric LiDAR Depth + FLIR Thermal`) OctoSense loader (`anthonytec2/OctoSense`).

Enforces all core OmniCerebellum charter constraints without replay or cross-bag leakage:
  - `R2`: Stage 1 trains strictly on `(Rectified Left-RGB, Metric Depth)` from `s1_train_bags`; Stage 2 trains strictly on
          `(Rectified Left-RGB, Thermal IR)` from disjoint `s2_train_bags` (`s1_train_bags ∩ s2_train_bags == ∅`).
  - `R3`: Zero historical replay (`replay_buffer_size == 0`).
  - `R4`: Zero privileged corruption labels or masks; 4-choice VQA distractors are sampled strictly within each split
          from *other* recording bags (`bag_id`) subject to `max_distractor_keyword_overlap` and `max_distractor_embed_cos`.
  - Geometric & Temporal Fidelity:
          1. Raw `img_left.mp4` frames are rectified into the exact `rgb_left_rect_depth.h5` coordinate frame via pinhole +
             Brown-Conrady (`radtan`) stereo rectification (`K_left, D_left, R_rect, K_rect`) before spatial resizing.
          2. Streams are aligned on `data.h5`'s common PPS main clock (`img/left/t`, `infrared/t`, `timestamps`) via
             fail-closed monotonic nearest-timestamp matching bounded by `max_rgb_lidar_sync_ms` and `max_ir_rgb_sync_ms`.
          3. Sparse metric depth (`depth_cm > 0`) uses valid-only minimum-positive 2D bin pooling followed by exact 2D
             Euclidean Voronoi nearest-spatial-source hole filling (never mixing depth magnitude with spatial distance).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time

import numpy as np
from PIL import Image

from src.coordination.reliability import NON_TUNABLE_NUMERICAL_SAFETY_EPS
from .encoding import encode_thermal_intensity_rgb, encoder_pixels, pil_to_float_rgb, validate_data_config
from .split_manager import (
    LETTERS,
    _array_hash,
    check_splits,
    canonical,
    content_keywords,
    digest,
    identify,
    make_question,
)

NON_TUNABLE_RECTIFY_Z_EPS: float = 1.0e-6
NON_TUNABLE_ORTHO_ATOL: float = 1.0e-3
NON_TUNABLE_RODRIGUES_EPS: float = 1.0e-12
NON_TUNABLE_UNDISTORT_ITERS: int = 5

# Global lock serializing h5py (`phil`) + HfFileSystem (`fsspec.asyn`) Range reads across worker threads
# to prevent AB-BA lock inversion between libhdf5's global C mutex and Python fileobj callbacks, while
# keeping multi-hundred-MB MP4 downloads (`hf_hub_download`) 100% concurrent across threads.
_H5_RANGE_IO_LOCK = threading.Lock()
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
NON_TUNABLE_BOUGUET_GRID_N: int = 9

_OFFICIAL_PROVENANCE_SECRET = object()


class _VerifiedOctoSenseProvenance:
    """Unforgeable capability minted solely by `load_and_verify_octosense_metadata`."""

    __slots__ = ("_secret", "_payload", "_allowed_bags")

    def __init__(self, secret: object, payload: dict, allowed_bags: dict[str, dict]) -> None:
        if secret is not _OFFICIAL_PROVENANCE_SECRET:
            raise PermissionError(
                "_VerifiedOctoSenseProvenance can only be minted by load_and_verify_octosense_metadata"
            )
        self._secret = secret
        self._payload = dict(payload)
        self._allowed_bags = {str(k): dict(v) for k, v in allowed_bags.items()}

    @property
    def payload(self) -> dict:
        return dict(self._payload)

    def verify_bag(
        self,
        bag_id: str,
        rgb_cal_id: str | None,
        *,
        expected_split: str | None = None,
    ) -> dict:
        info = self._allowed_bags.get(str(bag_id))
        cal_norm = str(rgb_cal_id).strip() if isinstance(rgb_cal_id, str) else ""
        if info is None or not cal_norm or info.get("rgb_cal_id") != cal_norm:
            raise ValueError(
                f"Bag {bag_id!r} (rgb_cal_id={rgb_cal_id!r}) is not registered in verified OctoSense metadata"
            )
        if expected_split is not None and info.get("split") != expected_split:
            raise ValueError(
                f"Bag {bag_id!r} official split {info.get('split')!r} violates expected pool role {expected_split!r}"
            )
        return dict(info)


def _float32_array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite float32 array in OctoSense window hash")
    return hashlib.sha256(a.tobytes()).hexdigest()


class _VerifiedOfficialFrameSource:
    """Per-window capability binding extracted multimodal pixel/embedding/calibration hashes."""

    __slots__ = (
        "_secret",
        "hf_id",
        "hf_revision",
        "metadata_sha256",
        "bag_id",
        "rgb_cal_id",
        "calib_sha256",
        "rgb_sha256",
        "depth_sha256",
        "thermal_sha256",
        "embedding_sha256",
    )

    def __init__(
        self,
        secret: object,
        *,
        provenance: _VerifiedOctoSenseProvenance,
        bag_id: str,
        rgb_cal_id: str,
        calib_sha256: str,
        rgb_sha256: str,
        depth_sha256: str | None = None,
        thermal_sha256: str | None = None,
        embedding_sha256: str = "",
    ) -> None:
        if (
            secret is not _OFFICIAL_PROVENANCE_SECRET
            or not isinstance(provenance, _VerifiedOctoSenseProvenance)
            or provenance._secret is not _OFFICIAL_PROVENANCE_SECRET
        ):
            raise PermissionError("_VerifiedOfficialFrameSource requires an authentic provenance capability")
        provenance.verify_bag(bag_id, rgb_cal_id)
        p = provenance.payload
        self._secret = secret
        self.hf_id = str(p["hf_id"])
        self.hf_revision = str(p["hf_revision"])
        self.metadata_sha256 = str(p["metadata_sha256"])
        self.bag_id = str(bag_id)
        self.rgb_cal_id = str(rgb_cal_id).strip()
        self.calib_sha256 = str(calib_sha256)
        self.rgb_sha256 = str(rgb_sha256)
        self.depth_sha256 = str(depth_sha256) if depth_sha256 is not None else None
        self.thermal_sha256 = str(thermal_sha256) if thermal_sha256 is not None else None
        self.embedding_sha256 = str(embedding_sha256)


def sanitize_octosense_static_caption(raw_caption: str) -> str:
    """Strip multi-second ego-motion telemetry sentences; return empty string if no static scene sentence remains."""
    if not isinstance(raw_caption, str):
        return ""
    cleaned = " ".join(raw_caption.split())
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    static_sents = [
        s for s in sentences if not re.match(r"^(?:The\s+)?ego\s+(?:vehicle|car)\b", s, flags=re.IGNORECASE)
    ]
    return " ".join(static_sents)


def fill_holes_nearest_spatial_valid_2d(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Exact 2D squared-Euclidean Voronoi nearest-valid-source propagation (`d^2 = (r - r')^2 + (c - c')^2`).
    Breaks ties deterministically by lexicographic raster order `(r', c')` and never mixes value magnitude with distance.
    """
    vals = np.asarray(values, dtype=np.float32)
    mask = np.asarray(valid_mask, dtype=bool)
    if vals.ndim != 2 or mask.shape != vals.shape or vals.size == 0 or not np.any(mask):
        raise ValueError("Expected 2D array and matching non-empty valid_mask for spatial Voronoi fill")
    if np.all(mask):
        return vals.copy()

    h, w = vals.shape
    big_dist = h * h + w * w + 1
    row_dist_sq = np.full((h, w), big_dist, dtype=np.int64)
    row_src_col = np.full((h, w), -1, dtype=np.int64)

    # Pass 1: exact 1D nearest valid column along each row (ties broken toward smaller column index c')
    for r in range(h):
        valid_cols = np.flatnonzero(mask[r])
        if valid_cols.size == 0:
            continue
        cols = np.arange(w, dtype=np.int64)
        idx_hi = np.searchsorted(valid_cols, cols, side="left")
        idx_lo = np.maximum(0, idx_hi - 1)
        idx_hi = np.minimum(valid_cols.size - 1, idx_hi)
        c_lo = valid_cols[idx_lo]
        c_hi = valid_cols[idx_hi]
        d_lo = (cols - c_lo) ** 2
        d_hi = (cols - c_hi) ** 2
        choose_lo = d_lo <= d_hi  # <= prefers c_lo <= c_hi on ties
        best_c = np.where(choose_lo, c_lo, c_hi)
        row_src_col[r] = best_c
        row_dist_sq[r] = np.where(choose_lo, d_lo, d_hi)

    # Pass 2: exact 2D squared-Euclidean minimization across source rows r' (np.argmin prefers smallest r' on ties)
    filled = np.empty_like(vals)
    rows_vec = np.arange(h, dtype=np.int64)
    cols_vec = np.arange(w, dtype=np.int64)
    valid_source_rows = row_src_col[:, 0] >= 0
    if not np.any(valid_source_rows):
        raise ValueError("No valid source rows found during 2D spatial Voronoi fill")
    for r in range(h):
        dy_sq = ((rows_vec - r) ** 2)[:, None]
        cand_d2 = np.where(valid_source_rows[:, None], dy_sq + row_dist_sq, big_dist * 4)
        best_rp = np.argmin(cand_d2, axis=0)
        best_cp = row_src_col[best_rp, cols_vec]
        if np.any(best_cp < 0):
            raise RuntimeError("Failed to resolve spatial nearest valid source in Voronoi fill")
        filled[r] = vals[best_rp, best_cp]
    return filled


def pool_sparse_metric_depth_to_pseudo_normal_rgb(
    depth_cm: np.ndarray,
    *,
    config: dict,
    min_valid_fraction: float,
) -> np.ndarray:
    """
    Convert sparse LiDAR-accumulated metric depth (`uint16/float` cm, `0 = invalid`) into a dense, valid-only
    2.5D `[norm_depth, gx, gy]` representation at `config["image_size"] = [W_out, H_out]` without mixing `0` holes.
    """
    validate_data_config(config)
    raw = np.asarray(depth_cm, dtype=np.float32)
    if raw.ndim != 2 or raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite 2D metric depth plane, got shape={raw.shape}")
    valid_mask = raw > 0.0
    valid_frac = float(np.mean(valid_mask))
    if valid_frac < float(min_valid_fraction):
        raise ValueError(
            f"Sparse depth valid fraction {valid_frac:.5f} below min_valid_fraction={min_valid_fraction:.5f}"
        )

    w_out, h_out = int(config["image_size"][0]), int(config["image_size"][1])
    h_in, w_in = raw.shape
    inf_val = float(np.max(raw[valid_mask])) + 1.0e6
    work = np.where(valid_mask, raw, inf_val)

    # Minimum-positive (closest valid foreground surface) within each 2D spatial bin
    pooled = np.full((h_out, w_out), inf_val, dtype=np.float32)
    for r in range(h_out):
        r0 = (r * h_in) // h_out
        r1 = max(r0 + 1, ((r + 1) * h_in + h_out - 1) // h_out)
        row_min = np.min(work[r0:r1, :], axis=0)
        for c in range(w_out):
            c0 = (c * w_in) // w_out
            c1 = max(c0 + 1, ((c + 1) * w_in + w_out - 1) // w_out)
            pooled[r, c] = float(np.min(row_min[c0:c1]))

    bin_valid = pooled < inf_val
    dense_cm = fill_holes_nearest_spatial_valid_2d(np.where(bin_valid, pooled, 0.0), bin_valid)
    if not np.isfinite(dense_cm).all() or np.any(dense_cm <= 0.0):
        raise ValueError("Failed to reconstruct positive finite dense metric depth plane")

    lo, hi = (float(np.percentile(dense_cm, p)) for p in config["depth_percentiles"])
    plane = np.clip((dense_cm - lo) / max(hi - lo, float(config["normalization_eps"])), 0.0, 1.0)
    gy, gx = np.gradient(plane)
    gain = float(config["depth_gradient_gain"])
    return np.stack(
        [plane, np.clip(0.5 + gain * gx, 0.0, 1.0), np.clip(0.5 + gain * gy, 0.0, 1.0)],
        axis=-1,
    ).astype(np.float32)


def _validate_camera_rectification_params(
    K_raw: np.ndarray,
    dist_coeffs: np.ndarray,
    R_rect: np.ndarray,
    K_rect: np.ndarray,
    resolution_wh: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    K_r = np.asarray(K_raw, dtype=np.float64)
    D_r = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    R_c = np.asarray(R_rect, dtype=np.float64)
    K_c = np.asarray(K_rect, dtype=np.float64)
    w, h = int(resolution_wh[0]), int(resolution_wh[1])
    if (
        K_r.shape != (3, 3)
        or D_r.shape != (4,)
        or R_c.shape != (3, 3)
        or K_c.shape != (3, 3)
        or w <= 0
        or h <= 0
        or not (np.isfinite(K_r).all() and np.isfinite(D_r).all() and np.isfinite(R_c).all() and np.isfinite(K_c).all())
    ):
        raise ValueError("Invalid or non-finite camera rectification matrices")
    if min(K_r[0, 0], K_r[1, 1], K_c[0, 0], K_c[1, 1]) <= 0.0:
        raise ValueError("Camera focal lengths must be strictly positive")
    ortho_err = float(np.max(np.abs(R_c @ R_c.T - np.eye(3))))
    if ortho_err > NON_TUNABLE_ORTHO_ATOL or abs(float(np.linalg.det(R_c)) - 1.0) > NON_TUNABLE_ORTHO_ATOL:
        raise ValueError(f"Rectification rotation R_rect is not a valid SO(3) matrix (err={ortho_err:.6f})")
    return K_r, D_r, R_c, K_c, (w, h)


def calibration_fingerprint(
    K_raw: np.ndarray,
    dist_coeffs: np.ndarray,
    R_rect: np.ndarray,
    K_rect: np.ndarray,
    resolution_wh: tuple[int, int],
) -> str:
    K_r, D_r, R_c, K_c, (w, h) = _validate_camera_rectification_params(
        K_raw, dist_coeffs, R_rect, K_rect, resolution_wh
    )
    payload = {
        "K_raw": np.round(K_r, 8).tolist(),
        "dist_coeffs": np.round(D_r, 8).tolist(),
        "R_rect": np.round(R_c, 8).tolist(),
        "K_rect": np.round(K_c, 8).tolist(),
        "resolution_wh": [w, h],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _rodrigues_np(vec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(vec))
    if theta < NON_TUNABLE_RODRIGUES_EPS:
        return np.eye(3, dtype=np.float64)
    k = vec / theta
    skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * skew + (1.0 - math.cos(theta)) * (skew @ skew)


def _rotmat_to_rvec_np(R: np.ndarray) -> np.ndarray:
    rx = float(R[2, 1] - R[1, 2])
    ry = float(R[0, 2] - R[2, 0])
    rz = float(R[1, 0] - R[0, 1])
    s = math.hypot(rx, math.hypot(ry, rz)) * 0.5
    c = float(np.clip((float(np.trace(R)) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(c)
    if s < NON_TUNABLE_RODRIGUES_EPS:
        return np.zeros(3, dtype=np.float64)
    return np.array([rx, ry, rz], dtype=np.float64) * (0.5 * theta / s)


def _undistort_pts_radtan_np(pts_uv: np.ndarray, K: np.ndarray, D: np.ndarray, R_rect: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    k1, k2, p1, p2 = float(D[0]), float(D[1]), float(D[2]), float(D[3])
    x0 = (pts_uv[:, 0] - cx) / fx
    y0 = (pts_uv[:, 1] - cy) / fy
    x, y = x0.copy(), y0.copy()
    for _ in range(NON_TUNABLE_UNDISTORT_ITERS):
        r2 = x * x + y * y
        icdist = 1.0 / (1.0 + (k2 * r2 + k1) * r2)
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x0 - dx) * icdist
        y = (y0 - dy) * icdist
    rays = np.stack([x, y, np.ones_like(x)], axis=-1) @ R_rect.T
    z = np.where(np.abs(rays[:, 2:3]) > NON_TUNABLE_RECTIFY_Z_EPS, rays[:, 2:3], NON_TUNABLE_RECTIFY_Z_EPS)
    return rays[:, :2] / z


def _stereo_rectify_left_bouguet_np(
    K_l: np.ndarray,
    D_l: np.ndarray,
    K_r: np.ndarray,
    D_r: np.ndarray,
    R_rl: np.ndarray,
    t_rl: np.ndarray,
    resolution_wh: tuple[int, int],
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy closed-form Bouguet stereo rectification (`CALIB_ZERO_DISPARITY`) matching `cv2.stereoRectify`."""
    w, h = int(resolution_wh[0]), int(resolution_wh[1])
    om = _rotmat_to_rvec_np(R_rl)
    r_r = _rodrigues_np(-0.5 * om)
    t = r_r @ t_rl.reshape(3)
    idx = 0 if abs(float(t[0])) > abs(float(t[1])) else 1
    c = float(t[idx])
    nt = float(np.linalg.norm(t))
    if nt <= NON_TUNABLE_RODRIGUES_EPS:
        raise ValueError("Degenerate zero stereo baseline in stereo rectification")
    uu = np.zeros(3, dtype=np.float64)
    uu[idx] = 1.0 if c > 0.0 else -1.0
    ww = np.cross(t, uu)
    nw = float(np.linalg.norm(ww))
    if nw > NON_TUNABLE_RODRIGUES_EPS:
        ww = ww * (math.acos(min(1.0, abs(c) / nt)) / nw)
    w_rot = _rodrigues_np(ww)
    R1 = w_rot @ r_r.T
    R2 = w_rot @ r_r

    n_grid = NON_TUNABLE_BOUGUET_GRID_N
    gx = np.linspace(0.0, w - 1.0, n_grid)
    gy = np.linspace(0.0, h - 1.0, n_grid)
    xx, yy = np.meshgrid(gx, gy)
    pts_grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)

    def _inner_outer(K: np.ndarray, D: np.ndarray, R: np.ndarray):
        p = _undistort_pts_radtan_np(pts_grid, K, D, R).reshape(n_grid, n_grid, 2)
        inner = (float(np.max(p[:, 0, 0])), float(np.max(p[0, :, 1])), float(np.min(p[:, -1, 0])), float(np.min(p[-1, :, 1])))
        outer = (float(np.min(p[:, :, 0])), float(np.min(p[:, :, 1])), float(np.max(p[:, :, 0])), float(np.max(p[:, :, 1])))
        return inner, outer

    in1, out1 = _inner_outer(K_l, D_l, R1)
    in2, out2 = _inner_outer(K_r, D_r, R2)
    fc_avg = 0.5 * (float(K_l[1, 1]) + float(K_r[1, 1])) if idx == 0 else 0.5 * (float(K_l[0, 0]) + float(K_r[0, 0]))
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]], dtype=np.float64)
    cc = np.zeros(2, dtype=np.float64)
    for K_cam, D_cam, R_cam in ((K_l, D_l, R1), (K_r, D_r, R2)):
        uc = _undistort_pts_radtan_np(corners, K_cam, D_cam, R_cam)
        cc += 0.5 * (np.array([(w - 1.0) * 0.5, (h - 1.0) * 0.5]) - fc_avg * np.mean(uc, axis=0))
    s0 = max(
        max(-cc[0] / (ix0 * fc_avg), (w - 1.0 - cc[0]) / (ix1 * fc_avg), -cc[1] / (iy0 * fc_avg), (h - 1.0 - cc[1]) / (iy1 * fc_avg))
        for (ix0, iy0, ix1, iy1) in (in1, in2)
    )
    s1 = min(
        min(-cc[0] / (ox0 * fc_avg), (w - 1.0 - cc[0]) / (ox1 * fc_avg), -cc[1] / (oy0 * fc_avg), (h - 1.0 - cc[1]) / (oy1 * fc_avg))
        for (ox0, oy0, ox1, oy1) in (out1, out2)
    )
    fc = fc_avg * (s0 * (1.0 - float(alpha)) + s1 * float(alpha))
    K_rect = np.array([[fc, 0.0, cc[0]], [0.0, fc, cc[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R1, K_rect


def compute_left_stereo_rectification(
    K_left: np.ndarray,
    D_left: np.ndarray,
    K_right: np.ndarray,
    D_right: np.ndarray,
    imgl_T_imgr: np.ndarray,
    resolution_wh: tuple[int, int],
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(R_rect_left, K_rect_left)` matching OctoSense's `cv2.stereoRectify(..., CALIB_ZERO_DISPARITY, alpha)`."""
    K_l = np.asarray(K_left, dtype=np.float64)
    D_l = np.asarray(D_left, dtype=np.float64).reshape(4)
    K_r = np.asarray(K_right, dtype=np.float64)
    D_r = np.asarray(D_right, dtype=np.float64).reshape(4)
    T_lr = np.asarray(imgl_T_imgr, dtype=np.float64)
    w, h = int(resolution_wh[0]), int(resolution_wh[1])
    if T_lr.shape != (4, 4) or not np.isfinite(T_lr).all():
        raise ValueError("Invalid 4x4 stereo extrinsic imgl_T_imgr")
    T_rl = np.linalg.inv(T_lr)
    try:
        import cv2
    except ImportError:
        R_rect, K_rect = _stereo_rectify_left_bouguet_np(
            K_l, D_l, K_r, D_r, T_rl[:3, :3], T_rl[:3, 3:4], (w, h), alpha=float(alpha)
        )
    else:
        R1, _, P1, _, _, _, _ = cv2.stereoRectify(
            K_l,
            D_l,
            K_r,
            D_r,
            (w, h),
            T_rl[:3, :3],
            T_rl[:3, 3:4],
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=float(alpha),
        )
        K_rect = np.asarray(P1[:3, :3], dtype=np.float64)
        R_rect = np.asarray(R1, dtype=np.float64)
    _validate_camera_rectification_params(K_l, D_l, R_rect, K_rect, (w, h))
    return R_rect, K_rect


@lru_cache(maxsize=8)
def _cached_rectify_lut(
    k_raw_bytes: bytes,
    d_raw_bytes: bytes,
    r_rect_bytes: bytes,
    k_rect_bytes: bytes,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K_r = np.frombuffer(k_raw_bytes, dtype=np.float64).reshape(3, 3)
    D_r = np.frombuffer(d_raw_bytes, dtype=np.float64).reshape(4)
    R_c = np.frombuffer(r_rect_bytes, dtype=np.float64).reshape(3, 3)
    K_c = np.frombuffer(k_rect_bytes, dtype=np.float64).reshape(3, 3)

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x_rect = (u_grid - K_c[0, 2]) / K_c[0, 0]
    y_rect = (v_grid - K_c[1, 2]) / K_c[1, 1]
    rays_rect = np.stack([x_rect, y_rect, np.ones_like(x_rect)], axis=-1)
    # R_rect maps raw -> rect, so R_rect^T maps rect -> raw: rays_rect @ R_c == (R_c^T @ rays_rect^T)^T
    rays_raw = rays_rect @ R_c
    z_raw = rays_raw[..., 2]
    z_valid = z_raw > NON_TUNABLE_RECTIFY_Z_EPS
    z_safe = np.where(z_valid, z_raw, 1.0)
    x = rays_raw[..., 0] / z_safe
    y = rays_raw[..., 1] / z_safe

    k1, k2, p1, p2 = float(D_r[0]), float(D_r[1]), float(D_r[2]), float(D_r[3])
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
    x_d = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    y_d = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    map_x = (K_r[0, 0] * x_d + K_r[0, 2]).astype(np.float32)
    map_y = (K_r[1, 1] * y_d + K_r[1, 2]).astype(np.float32)
    in_bounds = z_valid & (map_x >= 0.0) & (map_x <= float(w - 1)) & (map_y >= 0.0) & (map_y <= float(h - 1))
    return map_x, map_y, in_bounds


def rectify_pinhole_radtan_rgb_np(
    raw_rgb: np.ndarray,
    *,
    K_raw: np.ndarray,
    dist_coeffs: np.ndarray,
    R_rect: np.ndarray,
    K_rect: np.ndarray,
) -> np.ndarray:
    """
    Pure-NumPy bilinear pinhole + Brown-Conrady (`radtan` `[k1, k2, p1, p2]`) stereo rectification
    mapping raw un-rectified Left-RGB into the rectified Left-RGB camera coordinate frame (`uint8` HWC -> `uint8` HWC).
    """
    arr = np.asarray(raw_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError(f"Expected HxWx3 RGB frame for rectification, got shape={arr.shape}")
    h, w, _ = arr.shape
    K_r, D_r, R_c, K_c, _ = _validate_camera_rectification_params(K_raw, dist_coeffs, R_rect, K_rect, (w, h))
    map_x, map_y, in_bounds = _cached_rectify_lut(
        np.ascontiguousarray(K_r, dtype=np.float64).tobytes(),
        np.ascontiguousarray(D_r, dtype=np.float64).tobytes(),
        np.ascontiguousarray(R_c, dtype=np.float64).tobytes(),
        np.ascontiguousarray(K_c, dtype=np.float64).tobytes(),
        w,
        h,
    )

    mx = np.clip(map_x, 0.0, float(w - 1))
    my = np.clip(map_y, 0.0, float(h - 1))
    x0 = np.floor(mx).astype(np.int32)
    y0 = np.floor(my).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (mx - x0)[..., None]
    wy = (my - y0)[..., None]

    src_f = arr.astype(np.float32)
    Ia = src_f[y0, x0]
    Ib = src_f[y0, x1]
    Ic = src_f[y1, x0]
    Id = src_f[y1, x1]
    interp = (1.0 - wy) * ((1.0 - wx) * Ia + wx * Ib) + wy * ((1.0 - wx) * Ic + wx * Id)
    interp = np.where(in_bounds[..., None], interp, 0.0)
    return np.clip(np.rint(interp), 0.0, 255.0).astype(np.uint8)


def validate_strictly_monotonic_timestamps(ts: np.ndarray, stream_name: str) -> np.ndarray:
    """Fail-closed validation that main-clock timestamps `*/t` are 1D, non-empty, finite, and strictly increasing."""
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Stream {stream_name} timestamps must be non-empty finite 1D float64")
    if arr.size > 1 and not bool(np.all(np.diff(arr) > 0.0)):
        raise ValueError(f"Stream {stream_name} timestamps are not strictly monotonically increasing")
    return arr


def match_nearest_monotonic_timestamp(
    ts_array: np.ndarray,
    target_ts: float,
    *,
    max_residual_ms: float,
    stream_name: str,
) -> tuple[int, float, float] | None:
    """
    Match `target_ts` (seconds) against a validated monotonic main-clock timestamp vector `ts_array`.
    Returns `(best_idx, matched_ts_sec, residual_ms)` if `residual_ms <= max_residual_ms`, else `None`.
    """
    if not math.isfinite(target_ts) or max_residual_ms <= 0.0:
        raise ValueError(f"Invalid target_ts={target_ts} or max_residual_ms={max_residual_ms}")
    ts = validate_strictly_monotonic_timestamps(ts_array, stream_name)
    pos = int(np.searchsorted(ts, target_ts, side="left"))
    if pos <= 0:
        best_idx = 0
    elif pos >= ts.size:
        best_idx = int(ts.size - 1)
    else:
        lo_idx, hi_idx = pos - 1, pos
        best_idx = lo_idx if abs(float(ts[lo_idx]) - target_ts) <= abs(float(ts[hi_idx]) - target_ts) else hi_idx
    matched_ts = float(ts[best_idx])
    residual_ms = abs(matched_ts - target_ts) * 1000.0
    if residual_ms > float(max_residual_ms):
        return None
    return best_idx, matched_ts, residual_ms


def _cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.ndim != 1 or vb.ndim != 1 or va.size == 0 or va.shape != vb.shape:
        raise ValueError(f"Embedding shape mismatch in _cosine_sim: {va.shape} vs {vb.shape}")
    if not (np.isfinite(va).all() and np.isfinite(vb).all()):
        raise ValueError("Non-finite NaN/Inf detected in scene caption embedding (fail-closed)")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= eps or nb <= eps:
        raise ValueError("Zero-norm scene caption embedding encountered in _cosine_sim (fail-closed)")
    return float(np.dot(va, vb) / (na * nb))


def _select_cross_bag_subset(
    pool: list[dict],
    count: int,
    *,
    max_kw_overlap: int,
    max_embed_cos: float,
    min_distinct_bags: int = 4,
) -> list[dict] | None:
    """Select `count` frames across `>= min_distinct_bags` bags where every frame has >= 3 cross-bag distractors."""
    n_wrong = len(LETTERS) - 1
    eff_min_bags = max(n_wrong + 1, int(min_distinct_bags))
    m = len(pool)
    if m < count or count < eff_min_bags:
        return None
    bags = [str(it["bag_id"]) for it in pool]
    if len(set(bags)) < eff_min_bags:
        return None

    kws = [content_keywords(it["caption"]) for it in pool]
    embs = [np.asarray(it["embedding"], dtype=np.float64).reshape(-1) for it in pool]
    adj: list[set[int]] = [set() for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            if bags[i] == bags[j]:
                continue
            if len(kws[i] & kws[j]) > max_kw_overlap:
                continue
            if _cosine_sim(embs[i], embs[j]) > max_embed_cos:
                continue
            adj[i].add(j)
            adj[j].add(i)

    def _valid_distinct_bag_degree(node: int, neighbors: set[int]) -> int:
        return len({bags[nb] for nb in neighbors})

    alive = set(range(m))
    while True:
        bad = [i for i in alive if _valid_distinct_bag_degree(i, adj[i]) < n_wrong]
        if not bad:
            break
        for i in bad:
            alive.remove(i)
            for nb in list(adj[i]):
                adj[nb].discard(i)
            adj[i].clear()
        if len(alive) < count or len({bags[i] for i in alive}) < eff_min_bags:
            return None

    if len(alive) == count:
        return [pool[i] for i in sorted(alive)] if len({bags[i] for i in alive}) >= eff_min_bags else None

    bag_counts: dict[str, int] = {}
    for i in alive:
        bag_counts[bags[i]] = bag_counts.get(bags[i], 0) + 1

    while len(alive) > count:
        if len(bag_counts) <= eff_min_bags:
            removable = [i for i in alive if bag_counts[bags[i]] > 1]
            if not removable:
                return None
        else:
            removable = list(alive)
        worst = min(
            removable,
            key=lambda i: (_valid_distinct_bag_degree(i, adj[i]), len(adj[i]), -bag_counts[bags[i]], -i),
        )
        alive.remove(worst)
        b_w = bags[worst]
        if bag_counts[b_w] <= 1:
            del bag_counts[b_w]
        else:
            bag_counts[b_w] -= 1
        for nb in list(adj[worst]):
            adj[nb].discard(worst)
        adj[worst].clear()
    if len(bag_counts) >= eff_min_bags and all(_valid_distinct_bag_degree(i, adj[i]) >= n_wrong for i in alive):
        return [pool[i] for i in sorted(alive)]
    return None


def _attach_cross_bag_questions(
    items: list[dict],
    *,
    split: str,
    modality: str,
    aux_key: str,
    ts_aux_key: str,
    res_aux_key: str,
    seed: int,
    data_cfg: dict,
    octo_cfg: dict,
    shared_questions: dict[str, dict] | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Build deterministic 4-choice VQA samples with distractors drawn strictly from distinct bags in `items`."""
    n_wrong = len(LETTERS) - 1
    max_kw = int(octo_cfg["max_distractor_keyword_overlap"])
    max_cos = float(octo_cfg["max_distractor_embed_cos"])
    kws = [content_keywords(it["caption"]) for it in items]
    embs = [np.asarray(it["embedding"], dtype=np.float64).reshape(-1) for it in items]

    out = []
    q_cache: dict[str, dict] = {} if shared_questions is None else dict(shared_questions)

    for idx, it in enumerate(items):
        fkey = str(it["frame_key"])
        raw_row = {"bag_id": it["bag_id"], "sequence_id": it["bag_id"]}
        base_sample = identify(raw_row, modality, it["rgb"], it[aux_key], data_cfg["group_fields"])
        rect_val = it.get("rgb_rectified", False)
        ouster_val = it.get("ouster_sync_verified", False)
        if type(rect_val) is not bool or type(ouster_val) is not bool:
            raise ValueError("OctoSense rgb_rectified and ouster_sync_verified flags must be strict booleans")
        src_tag = str(it.get("data_source", "synthetic_fixture"))
        if src_tag not in ("official_hf_octosense", "synthetic_fixture"):
            raise ValueError(f"Unknown OctoSense data_source: {src_tag!r}")
        base_sample["prompt_domain"] = "octosense"
        base_sample["data_source"] = src_tag
        base_sample["frame_key"] = fkey
        base_sample["bag_id"] = str(it["bag_id"])
        base_sample["rgb_cal_id"] = it.get("rgb_cal_id")
        base_sample["ouster_sync_verified"] = ouster_val
        base_sample["frame_timestamp"] = float(it.get("timestamp", 0.0))
        base_sample["rgb_rectified"] = rect_val
        base_sample["calib_sha256"] = it.get("calib_sha256")
        base_sample["t_rgb_sec"] = it.get("t_rgb_sec")
        base_sample["t_aux_sec"] = it.get(ts_aux_key)
        base_sample["sync_residual_ms"] = it.get(res_aux_key)

        if shared_questions is not None:
            q_spec = shared_questions[fkey]
            sample = dict(
                base_sample,
                split=split,
                question=q_spec["question"],
                choices=list(q_spec["choices"]),
                choice_source_ids=list(q_spec["choice_source_ids"]),
                true_label_str=q_spec["true_label_str"],
                distractor_str=q_spec["distractor_str"],
                answer_idx=int(q_spec["answer_idx"]),
            )
            out.append(sample)
            continue

        rng = random.Random(f"{seed}:octosense:{split}:{fkey}")
        by_bag: dict[str, list[int]] = {}
        for j in range(len(items)):
            if j == idx or items[j]["bag_id"] == it["bag_id"]:
                continue
            if len(kws[idx] & kws[j]) <= max_kw and _cosine_sim(embs[idx], embs[j]) <= max_cos:
                by_bag.setdefault(str(items[j]["bag_id"]), []).append(j)
        if len(by_bag) < n_wrong:
            raise ValueError(
                f"Fail-closed OctoSense distractor check: frame {fkey} in {split} has only {len(by_bag)} "
                f"distinct bags within kw<={max_kw}, cos<={max_cos} (need {n_wrong})"
            )
        chosen_bags = rng.sample(sorted(by_bag.keys()), n_wrong)
        chosen_idxs = [rng.choice(by_bag[b_id]) for b_id in chosen_bags]
        positive = (it["caption"], fkey)
        negatives = [(items[j]["caption"], str(items[j]["frame_key"])) for j in chosen_idxs]
        q_sample = make_question(base_sample, split, positive, negatives, rng)
        q_cache[fkey] = {
            "question": q_sample["question"],
            "choices": list(q_sample["choices"]),
            "choice_source_ids": list(q_sample["choice_source_ids"]),
            "true_label_str": q_sample["true_label_str"],
            "distractor_str": q_sample["distractor_str"],
            "answer_idx": int(q_sample["answer_idx"]),
        }
        out.append(q_sample)
    return out, q_cache


def build_octosense_splits_from_frames(
    s1_pool: list[dict],
    s2_pool: list[dict],
    test_pool: list[dict],
    *,
    n_train: int,
    n_test: int,
    seed: int,
    data_cfg: dict,
    octo_cfg: dict,
    official_provenance: _VerifiedOctoSenseProvenance | None = None,
    s1_calib_fit_pool: list[dict] | None = None,
    s1_calib_eval_pool: list[dict] | None = None,
    s2_calib_fit_pool: list[dict] | None = None,
    s2_calib_eval_pool: list[dict] | None = None,
) -> dict:
    """
    Deterministic, offline-testable builder taking pre-decoded frame pools (`s1_pool`, `s2_pool`, `test_pool`,
    plus optional external bag-disjoint `calib_fit`/`calib_eval` pools) from strictly disjoint recording bags
    and returning verified Stage-1, Stage-2, (optional external calibration), and co-viewed Test splits.
    """
    validate_data_config(data_cfg)
    if n_train < 4 or n_test < 4 or n_test % 2 != 0:
        raise ValueError("OctoSense splits require n_train >= 4 and even n_test >= 4")

    if official_provenance is not None:
        if (
            not isinstance(official_provenance, _VerifiedOctoSenseProvenance)
            or official_provenance._secret is not _OFFICIAL_PROVENANCE_SECRET
        ):
            raise ValueError(
                "official_provenance must be an unforgeable _VerifiedOctoSenseProvenance from load_and_verify_octosense_metadata"
            )
        prov_dict = official_provenance.payload
        if prov_dict.get("parquet_scalar_schema_verified") is not True or not re.fullmatch(
            r"[0-9a-f]{64}", str(prov_dict.get("metadata_parquet_sha256", ""))
        ):
            raise ValueError("Verified OctoSense provenance requires parquet_scalar_schema_verified=True and Parquet SHA-256")
    else:
        prov_dict = None

    pool_mode = str(octo_cfg.get("calibration_pool_mode", "internal_stage_split"))
    if pool_mode not in ("internal_stage_split", "external_disjoint_train_bags"):
        raise ValueError(f"Unsupported OctoSense calibration_pool_mode: {pool_mode!r}")
    use_ext_calib = pool_mode == "external_disjoint_train_bags"
    ext_pools = (s1_calib_fit_pool, s1_calib_eval_pool, s2_calib_fit_pool, s2_calib_eval_pool)
    if use_ext_calib:
        if any(not isinstance(p, list) for p in ext_pools):
            raise ValueError(
                "external_disjoint_train_bags requires explicit s1/s2 calib_fit and calib_eval frame pools"
            )
        n_cfit = int(octo_cfg["external_calib_fit_samples"])
        n_ceval = int(octo_cfg["external_calib_eval_samples"])
        if n_cfit < 4 or n_ceval < 4:
            raise ValueError("External OctoSense calibration splits require >= 4 samples per split for 4-choice cross-bag VQA")
    else:
        if any(p is not None for p in ext_pools):
            raise ValueError("External calibration pools supplied while calibration_pool_mode is internal_stage_split")
        n_cfit = n_ceval = 0

    min_bags_train = int(octo_cfg["min_bags_per_train_stage"])
    min_bags_test = int(octo_cfg["min_bags_test_pool"])
    min_bags_calib = int(octo_cfg["min_bags_external_calib_split"]) if use_ext_calib else 0
    if min_bags_train < 4 or min_bags_test < 4 or (use_ext_calib and min_bags_calib < 4):
        raise ValueError("OctoSense bag diversity bounds require >= 4 distinct bags per active split")

    seen_rgb, seen_depth, seen_thermal, seen_caps = set(), set(), set(), set()

    def _dedup(
        raw_list: list[dict],
        *,
        need_depth: bool,
        need_thermal: bool,
        expected_split: str,
    ) -> list[dict]:
        clean_list = []
        for it in raw_list:
            src_tag = it.get("data_source", "synthetic_fixture")
            rgb_h = _array_hash(encoder_pixels(it["rgb"]))
            d_h = _array_hash(encoder_pixels(it["depth"])) if need_depth else None
            t_h = _array_hash(encoder_pixels(it["thermal"])) if need_thermal else None
            emb_h = _float32_array_sha256(it["embedding"])
            if src_tag == "official_hf_octosense" or official_provenance is not None:
                if official_provenance is None or src_tag != "official_hf_octosense":
                    raise ValueError("Unverified or mismatched official_hf_octosense frame record rejected")
                tok = it.get("_official_frame_token")
                if (
                    not isinstance(tok, _VerifiedOfficialFrameSource)
                    or tok._secret is not _OFFICIAL_PROVENANCE_SECRET
                    or tok.bag_id != str(it.get("bag_id"))
                    or tok.rgb_cal_id != str(it.get("rgb_cal_id") or "").strip()
                    or tok.calib_sha256 != str(it.get("calib_sha256") or "")
                    or tok.rgb_sha256 != rgb_h
                    or (need_depth and tok.depth_sha256 != d_h)
                    or (need_thermal and tok.thermal_sha256 != t_h)
                    or tok.embedding_sha256 != emb_h
                    or tok.hf_revision != prov_dict["hf_revision"]
                    or tok.metadata_sha256 != prov_dict["metadata_sha256"]
                ):
                    raise ValueError("Forged or tampered official_hf_octosense frame capability rejected")
                official_provenance.verify_bag(tok.bag_id, tok.rgb_cal_id, expected_split=expected_split)
            elif src_tag != "synthetic_fixture":
                raise ValueError(f"Unsupported OctoSense data_source: {src_tag!r}")

            cap = sanitize_octosense_static_caption(it.get("caption", ""))
            ckey = canonical(cap)
            if not ckey or len(cap) < int(data_cfg["min_caption_chars"]) or ckey in seen_caps:
                continue
            if rgb_h in seen_rgb:
                continue
            if (d_h is not None and d_h in seen_depth) or (t_h is not None and t_h in seen_thermal):
                continue
            seen_rgb.add(rgb_h)
            if d_h is not None:
                seen_depth.add(d_h)
            if t_h is not None:
                seen_thermal.add(t_h)
            seen_caps.add(ckey)
            fkey = digest(f"octosense_frame:{it['bag_id']}:{rgb_h}")
            sanitized_row = {k: v for k, v in it.items() if k != "_official_frame_token"}
            sanitized_row.update(caption=cap, frame_key=fkey)
            clean_list.append(sanitized_row)
        return clean_list

    s1_dedup = _dedup(s1_pool, need_depth=True, need_thermal=False, expected_split="train")
    s2_dedup = _dedup(s2_pool, need_depth=False, need_thermal=True, expected_split="train")
    te_dedup = _dedup(test_pool, need_depth=True, need_thermal=True, expected_split="test")
    if use_ext_calib:
        s1_cf_dedup = _dedup(s1_calib_fit_pool, need_depth=True, need_thermal=False, expected_split="train")
        s1_ce_dedup = _dedup(s1_calib_eval_pool, need_depth=True, need_thermal=False, expected_split="train")
        s2_cf_dedup = _dedup(s2_calib_fit_pool, need_depth=False, need_thermal=True, expected_split="train")
        s2_ce_dedup = _dedup(s2_calib_eval_pool, need_depth=False, need_thermal=True, expected_split="train")
        active_bag_sets = [
            ("s1_train", {str(it["bag_id"]) for it in s1_dedup}),
            ("s1_calib_fit", {str(it["bag_id"]) for it in s1_cf_dedup}),
            ("s1_calib_eval", {str(it["bag_id"]) for it in s1_ce_dedup}),
            ("s2_train", {str(it["bag_id"]) for it in s2_dedup}),
            ("s2_calib_fit", {str(it["bag_id"]) for it in s2_cf_dedup}),
            ("s2_calib_eval", {str(it["bag_id"]) for it in s2_ce_dedup}),
            ("test", {str(it["bag_id"]) for it in te_dedup}),
        ]
    else:
        s1_cf_dedup = s1_ce_dedup = s2_cf_dedup = s2_ce_dedup = []
        active_bag_sets = [
            ("s1_train", {str(it["bag_id"]) for it in s1_dedup}),
            ("s2_train", {str(it["bag_id"]) for it in s2_dedup}),
            ("test", {str(it["bag_id"]) for it in te_dedup}),
        ]

    for idx_a in range(len(active_bag_sets)):
        for idx_b in range(idx_a + 1, len(active_bag_sets)):
            lbl_a, bags_a = active_bag_sets[idx_a]
            lbl_b, bags_b = active_bag_sets[idx_b]
            if not bags_a.isdisjoint(bags_b):
                raise ValueError(
                    f"OctoSense recording-bag leak detected across {lbl_a} and {lbl_b} splits"
                )

    max_kw = int(octo_cfg["max_distractor_keyword_overlap"])
    max_cos = float(octo_cfg["max_distractor_embed_cos"])
    s1_sel = _select_cross_bag_subset(
        s1_dedup, n_train, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_train
    )
    s2_sel = _select_cross_bag_subset(
        s2_dedup, n_train, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_train
    )
    te_sel = _select_cross_bag_subset(
        te_dedup, n_test, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_test
    )
    if s1_sel is None or s2_sel is None or te_sel is None:
        raise ValueError(
            f"Insufficient disjoint OctoSense bags/frames satisfying distractor & bag-diversity bounds "
            f"(got s1={len(s1_dedup)}f/{len({x['bag_id'] for x in s1_dedup})}b->{s1_sel is not None} [min_bags={min_bags_train}], "
            f"s2={len(s2_dedup)}f/{len({x['bag_id'] for x in s2_dedup})}b->{s2_sel is not None} [min_bags={min_bags_train}], "
            f"test={len(te_dedup)}f/{len({x['bag_id'] for x in te_dedup})}b->{te_sel is not None} [min_bags={min_bags_test}]; "
            f"requested {n_train}/{n_test})"
        )
    if (
        len({r["bag_id"] for r in s1_sel}) < min_bags_train
        or len({r["bag_id"] for r in s2_sel}) < min_bags_train
        or len({r["bag_id"] for r in te_sel}) < min_bags_test
    ):
        raise ValueError("Selected OctoSense train/test subset violated configured minimum distinct bag count")

    if use_ext_calib:
        s1_cf_sel = _select_cross_bag_subset(
            s1_cf_dedup, n_cfit, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_calib
        )
        s1_ce_sel = _select_cross_bag_subset(
            s1_ce_dedup, n_ceval, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_calib
        )
        s2_cf_sel = _select_cross_bag_subset(
            s2_cf_dedup, n_cfit, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_calib
        )
        s2_ce_sel = _select_cross_bag_subset(
            s2_ce_dedup, n_ceval, max_kw_overlap=max_kw, max_embed_cos=max_cos, min_distinct_bags=min_bags_calib
        )
        if any(sel is None for sel in (s1_cf_sel, s1_ce_sel, s2_cf_sel, s2_ce_sel)):
            raise ValueError(
                f"Insufficient disjoint OctoSense calibration bags/frames satisfying distractor & bag-diversity bounds "
                f"(s1_cf={len(s1_cf_dedup)}f/{len({x['bag_id'] for x in s1_cf_dedup})}b->{s1_cf_sel is not None}, "
                f"s1_ce={len(s1_ce_dedup)}f/{len({x['bag_id'] for x in s1_ce_dedup})}b->{s1_ce_sel is not None}, "
                f"s2_cf={len(s2_cf_dedup)}f/{len({x['bag_id'] for x in s2_cf_dedup})}b->{s2_cf_sel is not None}, "
                f"s2_ce={len(s2_ce_dedup)}f/{len({x['bag_id'] for x in s2_ce_dedup})}b->{s2_ce_sel is not None}; "
                f"requested {n_cfit}/{n_ceval}, min_bags={min_bags_calib})"
            )
        if any(
            len({r["bag_id"] for r in sel}) < min_bags_calib
            for sel in (s1_cf_sel, s1_ce_sel, s2_cf_sel, s2_ce_sel)
        ):
            raise ValueError("Selected OctoSense external calibration subset violated min_bags_external_calib_split")
        s1_cfit, _ = _attach_cross_bag_questions(
            s1_cf_sel,
            split="calib_fit",
            modality="depth",
            aux_key="depth",
            ts_aux_key="t_depth_sec",
            res_aux_key="rgb_depth_residual_ms",
            seed=seed + 101,
            data_cfg=data_cfg,
            octo_cfg=octo_cfg,
        )
        s1_ceval, _ = _attach_cross_bag_questions(
            s1_ce_sel,
            split="calib_eval",
            modality="depth",
            aux_key="depth",
            ts_aux_key="t_depth_sec",
            res_aux_key="rgb_depth_residual_ms",
            seed=seed + 102,
            data_cfg=data_cfg,
            octo_cfg=octo_cfg,
        )
        s2_cfit, _ = _attach_cross_bag_questions(
            s2_cf_sel,
            split="calib_fit",
            modality="thermal",
            aux_key="thermal",
            ts_aux_key="t_ir_sec",
            res_aux_key="ir_rgb_residual_ms",
            seed=seed + 201,
            data_cfg=data_cfg,
            octo_cfg=octo_cfg,
        )
        s2_ceval, _ = _attach_cross_bag_questions(
            s2_ce_sel,
            split="calib_eval",
            modality="thermal",
            aux_key="thermal",
            ts_aux_key="t_ir_sec",
            res_aux_key="ir_rgb_residual_ms",
            seed=seed + 202,
            data_cfg=data_cfg,
            octo_cfg=octo_cfg,
        )
    else:
        s1_cfit = s1_ceval = s2_cfit = s2_ceval = None

    s1_train, _ = _attach_cross_bag_questions(
        s1_sel,
        split="train",
        modality="depth",
        aux_key="depth",
        ts_aux_key="t_depth_sec",
        res_aux_key="rgb_depth_residual_ms",
        seed=seed,
        data_cfg=data_cfg,
        octo_cfg=octo_cfg,
    )
    s2_train, _ = _attach_cross_bag_questions(
        s2_sel,
        split="train",
        modality="thermal",
        aux_key="thermal",
        ts_aux_key="t_ir_sec",
        res_aux_key="ir_rgb_residual_ms",
        seed=seed,
        data_cfg=data_cfg,
        octo_cfg=octo_cfg,
    )
    s1_test, shared_test_q = _attach_cross_bag_questions(
        te_sel,
        split="test",
        modality="depth",
        aux_key="depth",
        ts_aux_key="t_depth_sec",
        res_aux_key="rgb_depth_residual_ms",
        seed=seed,
        data_cfg=data_cfg,
        octo_cfg=octo_cfg,
    )
    s2_test, _ = _attach_cross_bag_questions(
        te_sel,
        split="test",
        modality="thermal",
        aux_key="thermal",
        ts_aux_key="t_ir_sec",
        res_aux_key="ir_rgb_residual_ms",
        seed=seed,
        data_cfg=data_cfg,
        octo_cfg=octo_cfg,
        shared_questions=shared_test_q,
    )

    s1_test.sort(key=lambda r: str(r["frame_key"]))
    s2_test.sort(key=lambda r: str(r["frame_key"]))
    for d_row, t_row in zip(s1_test, s2_test, strict=True):
        if (
            d_row["frame_key"] != t_row["frame_key"]
            or d_row["group_id"] != t_row["group_id"]
            or d_row["question"] != t_row["question"]
            or d_row["answer_idx"] != t_row["answer_idx"]
            or d_row["rgb_sha256"] != t_row["rgb_sha256"]
        ):
            raise RuntimeError("Co-viewed OctoSense test triplet invariant violated")

    max_d_sync = float(octo_cfg["max_rgb_lidar_sync_ms"])
    max_t_sync = float(octo_cfg["max_ir_rgb_sync_ms"])
    depth_manifest = check_splits(
        s1_train,
        s1_test,
        require_groups=True,
        max_keyword_overlap=max_kw,
        max_sync_residual_ms=max_d_sync,
        provenance_meta=prov_dict,
        calib_fit=s1_cfit,
        calib_eval=s1_ceval,
    )
    thermal_manifest = check_splits(
        s2_train,
        s2_test,
        require_groups=True,
        max_keyword_overlap=max_kw,
        max_sync_residual_ms=max_t_sync,
        provenance_meta=prov_dict,
        calib_fit=s2_cfit,
        calib_eval=s2_ceval,
    )
    out = {
        "s1_train": s1_train,
        "s2_train": s2_train,
        "s1_test": s1_test,
        "s2_test": s2_test,
        "splits": {
            "depth": depth_manifest,
            "thermal": thermal_manifest,
        },
    }
    if use_ext_calib:
        out.update(
            s1_calib_fit=s1_cfit,
            s1_calib_eval=s1_ceval,
            s2_calib_fit=s2_cfit,
            s2_calib_eval=s2_ceval,
        )
    return out


def _decode_video_selected_indices(mp4_path: Path, target_indices: set[int]) -> tuple[dict[int, np.ndarray], int]:
    """Multi-threaded sequential PyAV decode early-stopping at `max(target_indices)` + exact container frame count."""
    import av

    captured: dict[int, np.ndarray] = {}
    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        header_total = int(stream.frames) if stream.frames is not None else 0
        if header_total > 0:
            if target_indices:
                max_target = max(target_indices)
                for idx, frame in enumerate(container.decode(stream)):
                    if idx in target_indices:
                        captured[idx] = frame.to_ndarray(format="rgb24")
                    if idx >= max_target:
                        del frame
                        break
            return captured, header_total
        total = 0
        for idx, frame in enumerate(container.decode(stream)):
            total = idx + 1
            if idx in target_indices:
                captured[idx] = frame.to_ndarray(format="rgb24")
    return captured, total


def extract_octosense_bag_windows_from_handles(
    *,
    bag_id: str,
    captions_h5,
    gt_h5,
    data_h5,
    decode_rgb_fn,
    decode_ir_fn,
    need_depth: bool,
    need_thermal: bool,
    data_cfg: dict,
    octo_cfg: dict,
    rgb_cal_id: str | None = None,
    data_source: str = "synthetic_fixture",
    official_provenance: _VerifiedOctoSenseProvenance | None = None,
    expected_split: str | None = None,
) -> list[dict]:
    """
    Testable, zero-network core extractor operating on open HDF5 handles and frame-index video decoders:
      1. Reads PPS main-clock `img/left/t`, `ouster/t` (and `infrared/t` when `need_thermal`) + stereo calibration from `data_h5`.
      2. Mandatory cross-check of left-camera stereo rectification `(R_rect, K_rect)` against official `gt_h5["K_rect", "R3"]`
         plus mandatory `gt_h5["raw_res"]` and dual-source LiDAR timestamps `ouster/t[lidar_indices] == gt_h5["timestamps"]`.
      3. Matches finite monotonic caption windows (`<= max_window_lidar_sync_sec`) -> LiDAR keyframe `j_scan` -> main-clock
         `img/left/t[rgb_idx]` (`<= max_rgb_lidar_sync_ms`) and nearest `infrared/t[ir_idx]` (`<= max_ir_rgb_sync_ms`).
      4. Rectifies raw Left-RGB frames via `rectify_pinhole_radtan_rgb_np` BEFORE spatial resizing.
    """
    if official_provenance is not None:
        if (
            not isinstance(official_provenance, _VerifiedOctoSenseProvenance)
            or official_provenance._secret is not _OFFICIAL_PROVENANCE_SECRET
        ):
            raise ValueError("official_provenance must be an authentic _VerifiedOctoSenseProvenance capability")
        official_provenance.verify_bag(bag_id, rgb_cal_id, expected_split=expected_split)
        eff_data_source = "official_hf_octosense"
    else:
        if data_source != "synthetic_fixture":
            raise ValueError(
                "official_hf_octosense records require an unforgeable _VerifiedOctoSenseProvenance capability"
            )
        eff_data_source = "synthetic_fixture"
    max_frames = int(octo_cfg["max_frames_per_bag"])
    min_spacing = float(octo_cfg["min_window_spacing_sec"])
    max_win_lidar_sec = float(octo_cfg["max_window_lidar_sync_sec"])
    min_valid_d = float(octo_cfg["min_valid_depth_fraction"])
    max_rgb_lidar_ms = float(octo_cfg["max_rgb_lidar_sync_ms"])
    max_ir_rgb_ms = float(octo_cfg["max_ir_rgb_sync_ms"])
    alpha = float(octo_cfg["rectify_stereo_alpha"])
    size = tuple(data_cfg["image_size"])

    raw_caps = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in captions_h5["captions"][:]]
    embs = np.asarray(captions_h5["embeddings"][:], dtype=np.float32)
    win_meta = captions_h5["metadata"][:]
    if len(raw_caps) == 0:
        return []
    if len(win_meta) != len(raw_caps):
        raise ValueError(f"captions.h5 metadata length {len(win_meta)} != captions length {len(raw_caps)} on {bag_id}")
    if embs.ndim != 2 or embs.shape[0] != len(raw_caps) or not np.isfinite(embs).all():
        raise ValueError(f"Invalid or non-finite embeddings in captions.h5 for bag {bag_id}")
    win_ts_arr = np.asarray([float(win_meta[i]["timestamp"]) for i in range(len(raw_caps))], dtype=np.float64)
    if not np.isfinite(win_ts_arr).all() or (win_ts_arr.size > 1 and np.any(np.diff(win_ts_arr) < -1.0e-6)):
        raise ValueError(f"Non-finite or non-monotonic caption window timestamps in captions.h5 for bag {bag_id}")

    rgb_t = validate_strictly_monotonic_timestamps(data_h5["img/left/t"][:], f"{bag_id}:img/left/t")
    ouster_t = validate_strictly_monotonic_timestamps(data_h5["ouster/t"][:], f"{bag_id}:ouster/t")
    K_left = np.asarray(data_h5["img/left/intrinsics"][:], dtype=np.float64)
    D_left = np.asarray(data_h5["img/left/dist_coeffs"][:], dtype=np.float64).reshape(4)
    res_left = tuple(int(v) for v in np.asarray(data_h5["img/left/resolution"][:]).reshape(2))
    K_right = np.asarray(data_h5["img/right/intrinsics"][:], dtype=np.float64)
    D_right = np.asarray(data_h5["img/right/dist_coeffs"][:], dtype=np.float64).reshape(4)
    imgl_T_imgr = np.asarray(data_h5["calib/imgl_T_imgr"][:], dtype=np.float64)

    R_rect, K_rect = compute_left_stereo_rectification(
        K_left, D_left, K_right, D_right, imgl_T_imgr, res_left, alpha=alpha
    )
    if "K_rect" not in gt_h5 or "R3" not in gt_h5:
        raise ValueError(f"Missing mandatory official rectification anchor K_rect/R3 in GT H5 on bag {bag_id}")
    gt_K_rect = np.asarray(gt_h5["K_rect"][:], dtype=np.float64)
    gt_R_rect = np.asarray(gt_h5["R3"][:], dtype=np.float64)
    if np.max(np.abs(gt_K_rect - K_rect)) > 1.0e-2 or np.max(np.abs(gt_R_rect - R_rect)) > 1.0e-4:
        raise ValueError(f"Stereo rectification disagrees with rgb_left_rect_depth.h5 K_rect/R3 on bag {bag_id}")
    if "raw_res" not in gt_h5:
        raise ValueError(f"Missing mandatory official raw_res in GT H5 on bag {bag_id}")
    gt_raw_res = tuple(int(v) for v in np.asarray(gt_h5["raw_res"][:]).reshape(2))
    if gt_raw_res != res_left:
        raise ValueError(f"GT raw_res {gt_raw_res} != data.h5 img/left/resolution {res_left} on bag {bag_id}")
    K_rect = gt_K_rect
    R_rect = gt_R_rect
    cal_sha = calibration_fingerprint(K_left, D_left, R_rect, K_rect, res_left)

    ir_t = (
        validate_strictly_monotonic_timestamps(data_h5["infrared/t"][:], f"{bag_id}:infrared/t")
        if need_thermal
        else None
    )

    scan_ts = validate_strictly_monotonic_timestamps(gt_h5["timestamps"][:], f"{bag_id}:scan_timestamps")
    if "lidar_indices" not in gt_h5:
        raise ValueError(f"Missing mandatory lidar_indices for dual-source ouster/t verification on bag {bag_id}")
    lidar_indices = np.asarray(gt_h5["lidar_indices"][:], dtype=np.int64)
    if (
        lidar_indices.shape != scan_ts.shape
        or int(lidar_indices[0]) < 0
        or int(lidar_indices[-1]) >= ouster_t.size
        or (lidar_indices.size > 1 and not np.all(np.diff(lidar_indices) > 0))
    ):
        raise ValueError(f"Invalid or non-monotonic lidar_indices vs ouster/t on bag {bag_id}")
    if float(np.max(np.abs(ouster_t[lidar_indices] - scan_ts)) * 1000.0) > 1.0e-2:
        raise ValueError(f"GT scan timestamps disagree with data.h5 ouster/t main clock on bag {bag_id}")

    left_indices = np.asarray(gt_h5["left_img_indices"][:], dtype=np.int64)
    if left_indices.shape != scan_ts.shape or (left_indices.size > 1 and np.any(np.diff(left_indices) < 0)):
        raise ValueError(f"left_img_indices shape or monotonicity mismatch on bag {bag_id}")

    chosen_windows = []
    last_kept_ts = -math.inf
    for w_idx in range(len(raw_caps)):
        cap_clean = sanitize_octosense_static_caption(raw_caps[w_idx])
        if len(cap_clean) < int(data_cfg["min_caption_chars"]):
            continue
        w_ts = float(win_ts_arr[w_idx])
        if w_ts - last_kept_ts < min_spacing:
            continue
        j_scan = int(np.argmin(np.abs(scan_ts - w_ts)))
        t_scan = float(scan_ts[j_scan])
        if abs(t_scan - w_ts) > max_win_lidar_sec:
            continue
        rgb_idx = int(left_indices[j_scan])
        if rgb_idx < 0 or rgb_idx >= rgb_t.size:
            raise ValueError(f"Out-of-bounds left_img_indices[{j_scan}]={rgb_idx} vs len(img/left/t)={rgb_t.size}")
        t_rgb = float(rgb_t[rgb_idx])
        rgb_depth_res_ms = abs(t_rgb - t_scan) * 1000.0
        if rgb_depth_res_ms > max_rgb_lidar_ms:
            continue

        ir_idx = None
        t_ir = None
        ir_rgb_res_ms = None
        if need_thermal:
            ir_match = match_nearest_monotonic_timestamp(
                ir_t, t_rgb, max_residual_ms=max_ir_rgb_ms, stream_name=f"{bag_id}:infrared/t"
            )
            if ir_match is None:
                continue
            ir_idx, t_ir, ir_rgb_res_ms = ir_match

        if need_depth:
            d_plane = np.asarray(gt_h5["depth_cm"][j_scan])
            if d_plane.shape != (res_left[1], res_left[0]):
                raise ValueError(f"Depth GT resolution {d_plane.shape} != expected {(res_left[1], res_left[0])}")
            if float(np.mean(d_plane > 0)) < min_valid_d:
                continue
        else:
            d_plane = None

        chosen_windows.append(
            (w_idx, t_scan, rgb_idx, t_rgb, rgb_depth_res_ms, ir_idx, t_ir, ir_rgb_res_ms, cap_clean, d_plane)
        )
        last_kept_ts = w_ts
        if len(chosen_windows) >= max_frames:
            break

    if not chosen_windows:
        return []

    rgb_targets = {item[2] for item in chosen_windows}
    rgb_frames, n_rgb_decoded = decode_rgb_fn(rgb_targets)
    if n_rgb_decoded != rgb_t.size:
        raise ValueError(
            f"Decoded img_left.mp4 frame count {n_rgb_decoded} != data.h5 img/left/t count {rgb_t.size} on {bag_id}"
        )

    ir_frames = {}
    if need_thermal:
        ir_targets = {item[5] for item in chosen_windows if item[5] is not None}
        ir_frames, n_ir_decoded = decode_ir_fn(ir_targets)
        if n_ir_decoded != ir_t.size:
            raise ValueError(
                f"Decoded img_infrared.mp4 frame count {n_ir_decoded} != data.h5 infrared/t count {ir_t.size} on {bag_id}"
            )

    extracted = []
    for (
        w_idx,
        t_scan,
        rgb_idx,
        t_rgb,
        rgb_depth_res_ms,
        ir_idx,
        t_ir,
        ir_rgb_res_ms,
        cap_clean,
        d_plane,
    ) in chosen_windows:
        if rgb_idx not in rgb_frames:
            raise ValueError(f"Missing decoded RGB frame {rgb_idx} on bag {bag_id}")
        raw_rgb_frame = rgb_frames[rgb_idx]
        if raw_rgb_frame.shape[:2] != (res_left[1], res_left[0]):
            raise ValueError(
                f"Raw RGB frame shape {raw_rgb_frame.shape[:2]} != calibration {(res_left[1], res_left[0])}"
            )
        rect_rgb_u8 = rectify_pinhole_radtan_rgb_np(
            raw_rgb_frame, K_raw=K_left, dist_coeffs=D_left, R_rect=R_rect, K_rect=K_rect
        )
        rgb_arr = pil_to_float_rgb(Image.fromarray(rect_rgb_u8), size)

        cal_norm = str(rgb_cal_id).strip() if isinstance(rgb_cal_id, str) and rgb_cal_id.strip() else None
        entry = {
            "bag_id": bag_id,
            "data_source": eff_data_source,
            "rgb_cal_id": cal_norm,
            "ouster_sync_verified": True,
            "rgb_frame_idx": int(rgb_idx),
            "ir_frame_idx": int(ir_idx) if (need_thermal and ir_idx is not None) else None,
            "timestamp": t_rgb,
            "t_rgb_sec": t_rgb,
            "t_depth_sec": t_scan if need_depth else None,
            "rgb_depth_residual_ms": rgb_depth_res_ms if need_depth else None,
            "t_ir_sec": t_ir if need_thermal else None,
            "ir_rgb_residual_ms": ir_rgb_res_ms if need_thermal else None,
            "rgb_rectified": True,
            "calib_sha256": cal_sha,
            "caption": cap_clean,
            "embedding": embs[w_idx],
            "rgb": rgb_arr,
        }
        if need_depth:
            entry["depth"] = pool_sparse_metric_depth_to_pseudo_normal_rgb(
                d_plane, config=data_cfg, min_valid_fraction=min_valid_d
            )
        if need_thermal:
            if ir_idx not in ir_frames:
                raise ValueError(f"Missing decoded IR frame {ir_idx} on bag {bag_id}")
            ir_pil = Image.fromarray(ir_frames[ir_idx])
            entry["thermal"] = encode_thermal_intensity_rgb(ir_pil, size=size, config=data_cfg)
        if official_provenance is not None:
            entry["_official_frame_token"] = _VerifiedOfficialFrameSource(
                _OFFICIAL_PROVENANCE_SECRET,
                provenance=official_provenance,
                bag_id=bag_id,
                rgb_cal_id=str(cal_norm),
                calib_sha256=cal_sha,
                rgb_sha256=_array_hash(encoder_pixels(rgb_arr)),
                depth_sha256=_array_hash(encoder_pixels(entry["depth"])) if need_depth else None,
                thermal_sha256=_array_hash(encoder_pixels(entry["thermal"])) if need_thermal else None,
                embedding_sha256=_float32_array_sha256(embs[w_idx]),
            )
        extracted.append(entry)
    return extracted


def _resolve_octosense_window_cache_dir() -> Path | None:
    if os.environ.get("OMNI_DISABLE_OCTOSENSE_WINDOW_CACHE", "").strip().lower() in ("1", "true", "yes"):
        return None
    env_dir = os.environ.get("OMNI_OCTOSENSE_WINDOW_CACHE", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    ws = Path("/workspace")
    if ws.is_dir() and os.access(ws, os.W_OK):
        p = ws / "octosense_window_cache"
        p.mkdir(parents=True, exist_ok=True)
        return p
    return None


def _octosense_bag_cache_key(
    *,
    hf_id: str,
    revision: str | None,
    metadata_sha256: str = "",
    metadata_parquet_sha256: str = "",
    platform: str,
    session: str,
    bag_id: str,
    rgb_cal_id: str,
    need_depth: bool,
    need_thermal: bool,
    data_cfg: dict,
    octo_cfg: dict,
) -> str:
    spec = {
        "schema": "octosense_window_cache_v3",
        "hf_id": hf_id,
        "revision": revision or "",
        "metadata_sha256": metadata_sha256,
        "metadata_parquet_sha256": metadata_parquet_sha256,
        "platform": platform,
        "session": session,
        "bag_id": bag_id,
        "rgb_cal_id": rgb_cal_id,
        "need_depth": bool(need_depth),
        "need_thermal": bool(need_thermal),
        "data_cfg": {
            "image_size": [int(v) for v in data_cfg["image_size"]],
            "depth_percentiles": [float(v) for v in data_cfg["depth_percentiles"]],
            "thermal_percentiles": [float(v) for v in data_cfg["thermal_percentiles"]],
            "depth_gradient_gain": float(data_cfg["depth_gradient_gain"]),
            "normalization_eps": float(data_cfg["normalization_eps"]),
            "min_caption_chars": int(data_cfg["min_caption_chars"]),
        },
        "octosense_extract": {
            "max_frames_per_bag": int(octo_cfg["max_frames_per_bag"]),
            "min_window_spacing_sec": float(octo_cfg["min_window_spacing_sec"]),
            "max_window_lidar_sync_sec": float(octo_cfg["max_window_lidar_sync_sec"]),
            "min_valid_depth_fraction": float(octo_cfg["min_valid_depth_fraction"]),
            "max_rgb_lidar_sync_ms": float(octo_cfg["max_rgb_lidar_sync_ms"]),
            "max_ir_rgb_sync_ms": float(octo_cfg["max_ir_rgb_sync_ms"]),
            "rectify_stereo_alpha": float(octo_cfg["rectify_stereo_alpha"]),
        },
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _is_finite_real(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _valid_pixel_stack(arr: np.ndarray | None, n_rows: int, expected_hw: tuple[int, int] | None) -> bool:
    if arr is None or arr.ndim != 4 or arr.shape[0] != n_rows or arr.shape[3] != 3:
        return False
    if expected_hw is not None and arr.shape[1:3] != tuple(expected_hw):
        return False
    return bool(np.isfinite(arr).all() and float(arr.min()) >= -1.0e-6 and float(arr.max()) <= 1.0 + 1.0e-6)


def _cache_manifest_digest(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _load_cached_bag_windows(
    cache_dir: Path,
    key: str,
    *,
    need_depth: bool,
    need_thermal: bool,
    expected_bag_id: str | None = None,
    expected_rgb_cal_id: str | None = None,
    expected_hw: tuple[int, int] | None = None,
    expected_split: str | None = None,
    max_rgb_lidar_sync_ms: float | None = None,
    max_ir_rgb_sync_ms: float | None = None,
    official_provenance: _VerifiedOctoSenseProvenance | None = None,
) -> list[dict] | None:
    meta_path = cache_dir / f"{key}.json"
    npz_path = cache_dir / f"{key}.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != "octosense_window_cache_v3":
            return None
        if payload.get("manifest_sha256") != _cache_manifest_digest(payload):
            return None
        npz_bytes = npz_path.read_bytes()
        if hashlib.sha256(npz_bytes).hexdigest() != payload.get("npz_sha256"):
            return None
        if expected_bag_id is not None and payload.get("bag_id") != expected_bag_id:
            return None
        if expected_rgb_cal_id is not None and payload.get("rgb_cal_id") != expected_rgb_cal_id:
            return None
        if expected_hw is not None and payload.get("expected_hw") != list(expected_hw):
            return None
        if official_provenance is not None:
            if (
                not isinstance(official_provenance, _VerifiedOctoSenseProvenance)
                or official_provenance._secret is not _OFFICIAL_PROVENANCE_SECRET
            ):
                return None
            p = official_provenance.payload
            exp_prov = {
                k: p[k] for k in ("hf_id", "hf_revision", "metadata_sha256", "metadata_parquet_sha256")
            }
            if payload.get("provenance") != exp_prov:
                return None
            if expected_bag_id is None or expected_rgb_cal_id is None:
                return None
            bag_info = official_provenance.verify_bag(
                expected_bag_id, expected_rgb_cal_id, expected_split=expected_split
            )
            if payload.get("bag_split") != bag_info.get("split"):
                return None

        rows_meta = payload.get("rows")
        row_digests = payload.get("row_digests")
        if not isinstance(rows_meta, list) or not isinstance(row_digests, list) or len(rows_meta) != len(row_digests):
            return None
        if not rows_meta:
            return []
        with np.load(npz_path, allow_pickle=False) as z:
            embs = np.asarray(z["embeddings"], dtype=np.float32)
            rgbs = np.asarray(z["rgb"], dtype=np.float32)
            depths = np.asarray(z["depth"], dtype=np.float32) if need_depth else None
            thermals = np.asarray(z["thermal"], dtype=np.float32) if need_thermal else None
        n_rows = len(rows_meta)
        if embs.ndim != 2 or embs.shape[0] != n_rows or not np.isfinite(embs).all():
            return None
        if not _valid_pixel_stack(rgbs, n_rows, expected_hw):
            return None
        if need_depth and not _valid_pixel_stack(depths, n_rows, expected_hw):
            return None
        if need_thermal and not _valid_pixel_stack(thermals, n_rows, expected_hw):
            return None

        out: list[dict] = []
        for idx, (rm, rd) in enumerate(zip(rows_meta, row_digests, strict=True)):
            if not isinstance(rm, dict) or not isinstance(rd, dict):
                return None
            row_bag = rm.get("bag_id")
            row_cap = rm.get("caption")
            if not isinstance(row_bag, str) or not row_bag.strip():
                return None
            if expected_bag_id is not None and row_bag != expected_bag_id:
                return None
            if not isinstance(row_cap, str) or not row_cap.strip():
                return None
            rgb_h = _array_hash(encoder_pixels(rgbs[idx]))
            emb_h = _float32_array_sha256(embs[idx])
            if rd.get("rgb_sha256") != rgb_h or rd.get("embedding_sha256") != emb_h:
                return None
            d_h: str | None = None
            t_h: str | None = None
            src_tag = rm.get("data_source", "synthetic_fixture")
            item = dict(rm, embedding=embs[idx], rgb=rgbs[idx])
            if need_depth:
                assert depths is not None
                d_h = _array_hash(encoder_pixels(depths[idx]))
                if rd.get("depth_sha256") != d_h:
                    return None
                item["depth"] = depths[idx]
            if need_thermal:
                assert thermals is not None
                t_h = _array_hash(encoder_pixels(thermals[idx]))
                if rd.get("thermal_sha256") != t_h:
                    return None
                item["thermal"] = thermals[idx]
            if src_tag == "official_hf_octosense" or official_provenance is not None:
                if official_provenance is None or src_tag != "official_hf_octosense":
                    return None
                cal_sha = rm.get("calib_sha256")
                if (
                    rm.get("rgb_cal_id") != expected_rgb_cal_id
                    or rm.get("rgb_rectified") is not True
                    or rm.get("ouster_sync_verified") is not True
                    or not isinstance(cal_sha, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", cal_sha)
                    or not _is_finite_real(rm.get("t_rgb_sec"))
                ):
                    return None
                if need_depth and not (
                    _is_finite_real(rm.get("t_depth_sec"))
                    and _is_finite_real(rm.get("rgb_depth_residual_ms"))
                    and 0.0 <= float(rm["rgb_depth_residual_ms"]) <= (
                        float(max_rgb_lidar_sync_ms) if max_rgb_lidar_sync_ms is not None else 50.0
                    ) + 1e-6
                ):
                    return None
                if need_thermal and not (
                    _is_finite_real(rm.get("t_ir_sec"))
                    and _is_finite_real(rm.get("ir_rgb_residual_ms"))
                    and 0.0 <= float(rm["ir_rgb_residual_ms"]) <= (
                        float(max_ir_rgb_sync_ms) if max_ir_rgb_sync_ms is not None else 50.0
                    ) + 1e-6
                ):
                    return None
                item["_official_frame_token"] = _VerifiedOfficialFrameSource(
                    _OFFICIAL_PROVENANCE_SECRET,
                    provenance=official_provenance,
                    bag_id=row_bag,
                    rgb_cal_id=str(expected_rgb_cal_id),
                    calib_sha256=cal_sha,
                    rgb_sha256=rgb_h,
                    depth_sha256=d_h,
                    thermal_sha256=t_h,
                    embedding_sha256=emb_h,
                )
            elif src_tag != "synthetic_fixture":
                return None
            out.append(item)
        return out
    except (OSError, ValueError, KeyError, TypeError, PermissionError):
        return None


def _save_cached_bag_windows(
    cache_dir: Path,
    key: str,
    extracted: list[dict],
    *,
    need_depth: bool,
    need_thermal: bool,
    expected_bag_id: str | None = None,
    expected_rgb_cal_id: str | None = None,
    expected_hw: tuple[int, int] | None = None,
    official_provenance: _VerifiedOctoSenseProvenance | None = None,
) -> None:
    pid_tag = f"{os.getpid()}_{random.getrandbits(32):08x}"
    tmp_npz = cache_dir / f".{key}.{pid_tag}.tmp.npz"
    tmp_meta = cache_dir / f".{key}.{pid_tag}.tmp.json"
    npz_path = cache_dir / f"{key}.npz"
    meta_path = cache_dir / f"{key}.json"
    arrays: dict[str, np.ndarray] = {}
    rows_meta: list[dict] = []
    row_digests: list[dict] = []
    if extracted:
        arrays["embeddings"] = np.stack([np.asarray(r["embedding"], dtype=np.float32) for r in extracted], axis=0)
        arrays["rgb"] = np.stack([np.asarray(r["rgb"], dtype=np.float32) for r in extracted], axis=0)
        if need_depth:
            arrays["depth"] = np.stack([np.asarray(r["depth"], dtype=np.float32) for r in extracted], axis=0)
        if need_thermal:
            arrays["thermal"] = np.stack([np.asarray(r["thermal"], dtype=np.float32) for r in extracted], axis=0)
        excluded_keys = {"embedding", "rgb", "depth", "thermal", "_official_frame_token"}
        rows_meta = [{k: v for k, v in r.items() if k not in excluded_keys} for r in extracted]
        for r in extracted:
            row_digests.append(
                {
                    "rgb_sha256": _array_hash(encoder_pixels(r["rgb"])),
                    "depth_sha256": _array_hash(encoder_pixels(r["depth"])) if need_depth else None,
                    "thermal_sha256": _array_hash(encoder_pixels(r["thermal"])) if need_thermal else None,
                    "embedding_sha256": _float32_array_sha256(r["embedding"]),
                }
            )
    prov_summary = None
    bag_split = None
    if official_provenance is not None:
        p = official_provenance.payload
        prov_summary = {
            k: p[k] for k in ("hf_id", "hf_revision", "metadata_sha256", "metadata_parquet_sha256")
        }
        if expected_bag_id is not None and expected_rgb_cal_id is not None:
            b_info = official_provenance.verify_bag(expected_bag_id, expected_rgb_cal_id)
            bag_split = str(b_info["split"])
    meta_doc = {
        "schema": "octosense_window_cache_v3",
        "bag_id": expected_bag_id,
        "bag_split": bag_split,
        "rgb_cal_id": expected_rgb_cal_id,
        "expected_hw": list(expected_hw) if expected_hw is not None else None,
        "provenance": prov_summary,
        "rows": rows_meta,
        "row_digests": row_digests,
    }
    try:
        np.savez_compressed(tmp_npz, **arrays)
        meta_doc["npz_sha256"] = hashlib.sha256(tmp_npz.read_bytes()).hexdigest()
        meta_doc["manifest_sha256"] = _cache_manifest_digest(meta_doc)
        os.replace(tmp_npz, npz_path)
        tmp_meta.write_text(
            json.dumps(meta_doc, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_meta, meta_path)
    finally:
        for p in (tmp_npz, tmp_meta):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def _extract_bag_windows(
    bag_meta: dict,
    *,
    hf_id: str,
    revision: str | None,
    official_provenance: _VerifiedOctoSenseProvenance,
    need_depth: bool,
    need_thermal: bool,
    data_cfg: dict,
    octo_cfg: dict,
) -> list[dict]:
    """
    Download compact video/GT slices for one OctoSense bag into an ephemeral directory while HTTP Range-reading
    only `< 512 KB` of main-clock timestamps & stereo calibration from `data.h5` (skipping 4.8 GB raw point clouds).
    """
    import h5py
    import hdf5plugin  # noqa: F401 - registers compressed HDF5 filters
    from huggingface_hub import HfFileSystem, hf_hub_download

    if (
        not isinstance(official_provenance, _VerifiedOctoSenseProvenance)
        or official_provenance._secret is not _OFFICIAL_PROVENANCE_SECRET
    ):
        raise ValueError("_extract_bag_windows requires a verified _VerifiedOctoSenseProvenance capability")

    platform = str(bag_meta["platform"])
    session = str(bag_meta["session"])
    bag_id = str(bag_meta["bag_id"])
    exp_bag_split = str(bag_meta["split"]).strip()
    rgb_cal_id = str(bag_meta["rgb_cal_id"]).strip()
    if not rgb_cal_id:
        raise ValueError(f"Missing official rgb_cal_id in metadata for bag {bag_id}")
    official_provenance.verify_bag(bag_id, rgb_cal_id, expected_split=exp_bag_split)
    prov_payload = official_provenance.payload
    expected_hw = (int(data_cfg["image_size"][1]), int(data_cfg["image_size"][0]))

    cache_dir = _resolve_octosense_window_cache_dir()
    cache_key = (
        _octosense_bag_cache_key(
            hf_id=hf_id,
            revision=revision,
            metadata_sha256=str(prov_payload["metadata_sha256"]),
            metadata_parquet_sha256=str(prov_payload["metadata_parquet_sha256"]),
            platform=platform,
            session=session,
            bag_id=bag_id,
            rgb_cal_id=rgb_cal_id,
            need_depth=need_depth,
            need_thermal=need_thermal,
            data_cfg=data_cfg,
            octo_cfg=octo_cfg,
        )
        if cache_dir is not None
        else None
    )
    if cache_dir is not None and cache_key is not None:
        cached = _load_cached_bag_windows(
            cache_dir,
            cache_key,
            need_depth=need_depth,
            need_thermal=need_thermal,
            expected_bag_id=bag_id,
            expected_rgb_cal_id=rgb_cal_id,
            expected_hw=expected_hw,
            expected_split=exp_bag_split,
            max_rgb_lidar_sync_ms=float(octo_cfg["max_rgb_lidar_sync_ms"]),
            max_ir_rgb_sync_ms=float(octo_cfg["max_ir_rgb_sync_ms"]),
            official_provenance=official_provenance,
        )
        if cached is not None:
            return cached

    prefix = f"{platform}/{session}/{bag_id}"
    repo_ref = f"datasets/{hf_id}@{revision}" if revision else f"datasets/{hf_id}"
    gt_h5_uri = f"{repo_ref}/{prefix}/rgb_left_rect_depth.h5"
    data_h5_uri = f"{repo_ref}/{prefix}/data.h5"

    last_io_err: Exception | None = None
    for attempt in range(4):
        try:
            with tempfile.TemporaryDirectory(prefix="octo_bag_") as tmp_dir:
                tmp_root = Path(tmp_dir)

                def _fetch(fname: str) -> Path:
                    return Path(
                        hf_hub_download(
                            repo_id=hf_id,
                            repo_type="dataset",
                            filename=f"{prefix}/{fname}",
                            revision=revision,
                            local_dir=tmp_root,
                            etag_timeout=30,
                        )
                    )

                cap_h5_local = _fetch("captions.h5")
                rgb_mp4 = _fetch("img_left.mp4")
                ir_mp4 = _fetch("img_infrared.mp4") if need_thermal else None

                # Serialize h5py (`phil`) + HfFileSystem (`fsspec.asyn`) Range reads via `_H5_RANGE_IO_LOCK`
                # so parallel MP4 download threads never trigger libhdf5 <-> fsspec AB-BA lock inversion.
                with _H5_RANGE_IO_LOCK:
                    fs = HfFileSystem(skip_instance_cache=True)
                    with (
                        h5py.File(cap_h5_local, "r") as cf,
                        fs.open(gt_h5_uri, "rb") as gt_fd,
                        h5py.File(gt_fd, "r") as gf,
                        fs.open(data_h5_uri, "rb") as data_fd,
                        h5py.File(data_fd, "r") as df,
                    ):
                        extracted = extract_octosense_bag_windows_from_handles(
                            bag_id=bag_id,
                            captions_h5=cf,
                            gt_h5=gf,
                            data_h5=df,
                            decode_rgb_fn=lambda idxs: _decode_video_selected_indices(rgb_mp4, idxs),
                            decode_ir_fn=(
                                (lambda idxs: _decode_video_selected_indices(ir_mp4, idxs))
                                if ir_mp4 is not None
                                else (lambda _idxs: ({}, 0))
                            ),
                            need_depth=need_depth,
                            need_thermal=need_thermal,
                            data_cfg=data_cfg,
                            octo_cfg=octo_cfg,
                            rgb_cal_id=rgb_cal_id,
                            official_provenance=official_provenance,
                            expected_split=exp_bag_split,
                        )
            if cache_dir is not None and cache_key is not None:
                _save_cached_bag_windows(
                    cache_dir,
                    cache_key,
                    extracted,
                    need_depth=need_depth,
                    need_thermal=need_thermal,
                    expected_bag_id=bag_id,
                    expected_rgb_cal_id=rgb_cal_id,
                    expected_hw=expected_hw,
                    official_provenance=official_provenance,
                )
            return extracted
        except ValueError:
            raise
        except OSError as exc:
            last_io_err = exc
            if attempt == 3:
                raise
            time.sleep(float(2**attempt))
    assert last_io_err is not None
    raise last_io_err


REQUIRED_OCTOSENSE_METADATA_COLS = (
    "bag_id",
    "platform",
    "session",
    "split",
    "has_seg",
    "is_daytime",
    "duration_s",
    "rgb_cal_id",
    "sensor_dropout",
)


def _normalize_optional_meta_str(val) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    return None if s.lower() in ("", "nan", "none", "null") else s


def validate_octosense_metadata_rows(rows: list[dict], *, target_platform: str | None = None) -> list[dict]:
    """Fail-closed schema, type, and uniqueness validation for OctoSense bag-level metadata."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("OctoSense metadata table is empty")
    seen_bags: set[tuple[str, str, str]] = set()
    normalized: list[dict] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or not set(REQUIRED_OCTOSENSE_METADATA_COLS).issubset(row.keys()):
            missing = sorted(set(REQUIRED_OCTOSENSE_METADATA_COLS) - set(row.keys() if isinstance(row, dict) else ()))
            raise ValueError(f"OctoSense metadata row {idx} missing required columns: {missing}")
        bag_id = _normalize_optional_meta_str(row["bag_id"])
        platform = _normalize_optional_meta_str(row["platform"])
        session = _normalize_optional_meta_str(row["session"])
        split = _normalize_optional_meta_str(row["split"])
        rgb_cal_id = _normalize_optional_meta_str(row["rgb_cal_id"])
        has_seg = row["has_seg"]
        is_day = row["is_daytime"]
        dur_raw = row["duration_s"]
        is_target = target_platform is not None and platform == target_platform
        if (
            not bag_id
            or not platform
            or not session
            or (split is not None and split not in ("train", "val", "test"))
            or (has_seg is not None and type(has_seg) is not bool)
            or (is_day is not None and type(is_day) is not bool)
            or (is_target and split in ("train", "test") and (not rgb_cal_id or type(has_seg) is not bool or type(is_day) is not bool))
            or not isinstance(dur_raw, (int, float))
            or isinstance(dur_raw, bool)
            or not math.isfinite(float(dur_raw))
            or float(dur_raw) <= 0.0
        ):
            raise ValueError(f"Invalid field types or values in OctoSense metadata row {idx} ({bag_id!r})")
        key = (platform, session, bag_id)
        if key in seen_bags:
            raise ValueError(f"Duplicate (platform, session, bag_id) in OctoSense metadata: {key}")
        seen_bags.add(key)
        normalized.append(
            {
                **row,
                "bag_id": bag_id,
                "platform": platform,
                "session": session,
                "split": split,
                "has_seg": has_seg,
                "is_daytime": is_day,
                "rgb_cal_id": rgb_cal_id,
                "duration_s": float(dur_raw),
            }
        )
    return normalized


def load_and_verify_octosense_metadata(
    hf_id: str,
    revision: str,
    *,
    target_platform: str = "car",
) -> tuple[list[dict], _VerifiedOctoSenseProvenance]:
    """
    Load bag-level metadata at pinned 40-char `revision`, validate schema, compute SHA-256 provenance,
    mandatorily cross-verify scalar columns against canonical `metadata.parquet` via PyArrow,
    and mint an unforgeable `_VerifiedOctoSenseProvenance` capability.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Official OctoSense loader requires pyarrow for canonical metadata.parquet verification"
        ) from exc
    from huggingface_hub import hf_hub_download

    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"OctoSense OctoSense loader requires a pinned 40-hex HF revision, got {revision!r}")

    with tempfile.TemporaryDirectory(prefix="octo_meta_") as meta_dir:
        meta_root = Path(meta_dir)
        meta_file = Path(
            hf_hub_download(
                repo_id=hf_id,
                repo_type="dataset",
                filename="metadata.jsonl",
                revision=revision,
                local_dir=meta_root,
            )
        )
        raw_bytes = meta_file.read_bytes()
        meta_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        jsonl_rows = validate_octosense_metadata_rows(
            [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()],
            target_platform=target_platform,
        )

        pq_file = Path(
            hf_hub_download(
                repo_id=hf_id,
                repo_type="dataset",
                filename="metadata.parquet",
                revision=revision,
                local_dir=meta_root,
            )
        )
        pq_bytes = pq_file.read_bytes()
        pq_sha256 = hashlib.sha256(pq_bytes).hexdigest()
        pq_tbl = pq.read_table(pq_file, columns=list(REQUIRED_OCTOSENSE_METADATA_COLS))
        pq_rows = validate_octosense_metadata_rows(pq_tbl.to_pylist(), target_platform=target_platform)

    if len(pq_rows) != len(jsonl_rows):
        raise ValueError(f"metadata.parquet row count {len(pq_rows)} != metadata.jsonl {len(jsonl_rows)}")
    by_key_jsonl = {(r["platform"], r["session"], r["bag_id"]): r for r in jsonl_rows}
    for pr in pq_rows:
        k = (pr["platform"], pr["session"], pr["bag_id"])
        jr = by_key_jsonl.get(k)
        if jr is None:
            raise ValueError(f"metadata.parquet key {k} missing in metadata.jsonl")
        for col in ("split", "has_seg", "is_daytime", "rgb_cal_id"):
            if pr[col] != jr[col]:
                raise ValueError(f"metadata.parquet vs metadata.jsonl mismatch on {k}.{col}")
        if _normalize_optional_meta_str(pr.get("sensor_dropout")) != _normalize_optional_meta_str(
            jr.get("sensor_dropout")
        ):
            raise ValueError(f"metadata.parquet vs metadata.jsonl mismatch on {k}.sensor_dropout")
        if abs(float(pr["duration_s"]) - float(jr["duration_s"])) > 1.0e-3:
            raise ValueError(f"metadata.parquet vs metadata.jsonl duration_s mismatch on {k}")

    allowed_bags: dict[str, dict] = {}
    for row in jsonl_rows:
        if row["platform"] != target_platform:
            continue
        bid = str(row["bag_id"])
        if bid in allowed_bags:
            raise ValueError(f"Duplicate target-platform bag_id in OctoSense metadata: {bid!r}")
        allowed_bags[bid] = {
            "platform": row["platform"],
            "session": row["session"],
            "split": row["split"],
            "rgb_cal_id": row["rgb_cal_id"],
        }

    provenance = {
        "data_source": "official_hf_octosense",
        "hf_id": hf_id,
        "hf_revision": revision,
        "metadata_file": "metadata.jsonl",
        "metadata_sha256": meta_sha256,
        "metadata_parquet_sha256": pq_sha256,
        "parquet_scalar_schema_verified": True,
        "total_repo_bags": len(jsonl_rows),
    }
    return jsonl_rows, _VerifiedOctoSenseProvenance(_OFFICIAL_PROVENANCE_SECRET, provenance, allowed_bags)


def stratify_octosense_train_bags(train_bags: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Deterministic `(session, duration_s, bag_id)` stratified alternation so Stage 1 and Stage 2 receive
    1:1 balanced recording sessions/routes and bag durations.
    """
    ordered = sorted(
        train_bags,
        key=lambda b: (str(b["session"]), round(float(b["duration_s"]), 3), str(b["bag_id"])),
    )
    return ordered[0::2], ordered[1::2]


def partition_stage_train_bags_for_external_calibration(
    stage_bags: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Deterministic `(session, duration_s, bag_id)`-sorted 4-stride bag partition within one stage's official
    `train` pool: `{0, 1} mod 4` -> `adapt` (50%), `2 mod 4` -> `calib_fit` (25%), `3 mod 4` -> `calib_eval` (25%).
    """
    ordered = sorted(
        stage_bags,
        key=lambda b: (str(b["session"]), round(float(b["duration_s"]), 3), str(b["bag_id"])),
    )
    adapt = [b for idx, b in enumerate(ordered) if idx % 4 in (0, 1)]
    calib_fit = [b for idx, b in enumerate(ordered) if idx % 4 == 2]
    calib_eval = [b for idx, b in enumerate(ordered) if idx % 4 == 3]
    return adapt, calib_fit, calib_eval


def build_octosense_splits(
    hf_id: str,
    n_train: int,
    n_test: int,
    seed: int,
    *,
    data_cfg: dict,
    octo_cfg: dict,
    revision: str | None = None,
) -> dict:
    """Stream compact recording bags from `anthonytec2/OctoSense` and construct synchronized OctoSense splits."""
    eff_rev = str(revision or octo_cfg["hf_revision"]).strip()
    min_dur = float(octo_cfg["min_bag_duration_sec"])
    hr_ratio = float(octo_cfg["candidate_headroom_ratio"])
    hr_min = int(octo_cfg["candidate_headroom_min_extra"])
    min_bags_train = int(octo_cfg["min_bags_per_train_stage"])
    min_bags_test = int(octo_cfg["min_bags_test_pool"])
    pool_mode = str(octo_cfg.get("calibration_pool_mode", "internal_stage_split"))
    if pool_mode not in ("internal_stage_split", "external_disjoint_train_bags"):
        raise ValueError(f"Unsupported OctoSense calibration_pool_mode: {pool_mode!r}")
    use_ext_calib = pool_mode == "external_disjoint_train_bags"

    all_bags, meta_prov = load_and_verify_octosense_metadata(
        hf_id, eff_rev, target_platform=str(octo_cfg["platform"])
    )

    def _clean_dropout(val) -> bool:
        if val is None:
            return True
        if isinstance(val, float) and math.isnan(val):
            return True
        return isinstance(val, str) and val.strip().lower() in ("", "nan", "null", "none")

    eligible = [
        b
        for b in all_bags
        if b.get("platform") == octo_cfg["platform"]
        and b.get("has_seg") is True
        and b.get("is_daytime") is True
        and _clean_dropout(b.get("sensor_dropout"))
        and float(b.get("duration_s") or 0.0) >= min_dur
    ]
    train_bags = [b for b in eligible if b.get("split") == "train"]
    test_bags = sorted(
        [b for b in eligible if b.get("split") == "test"],
        key=lambda b: (str(b["session"]), round(float(b["duration_s"]), 3), str(b["bag_id"])),
    )
    s1_all_bags, s2_all_bags = stratify_octosense_train_bags(train_bags)

    headroom_train = int(n_train) + max(hr_min, int(math.ceil(int(n_train) * hr_ratio)))
    headroom_test = int(n_test) + max(hr_min, int(math.ceil(int(n_test) * hr_ratio)))

    def _interleave_by_session(bags: list[dict]) -> list[dict]:
        """Round-robin across sessions so top-K candidate pool draws proportionally from every recording session."""
        by_sess: dict[str, list[dict]] = {}
        for b in bags:
            by_sess.setdefault(str(b["session"]), []).append(b)
        sess_keys = sorted(by_sess.keys())
        rr: list[dict] = []
        max_len = max((len(v) for v in by_sess.values()), default=0)
        for i in range(max_len):
            for sk in sess_keys:
                if i < len(by_sess[sk]):
                    rr.append(by_sess[sk][i])
        return rr

    if use_ext_calib:
        s1_bags_raw, s1_cf_bags_raw, s1_ce_bags_raw = partition_stage_train_bags_for_external_calibration(s1_all_bags)
        s2_bags_raw, s2_cf_bags_raw, s2_ce_bags_raw = partition_stage_train_bags_for_external_calibration(s2_all_bags)
        s1_bags = _interleave_by_session(s1_bags_raw)
        s1_cf_bags = _interleave_by_session(s1_cf_bags_raw)
        s1_ce_bags = _interleave_by_session(s1_ce_bags_raw)
        s2_bags = _interleave_by_session(s2_bags_raw)
        s2_cf_bags = _interleave_by_session(s2_cf_bags_raw)
        s2_ce_bags = _interleave_by_session(s2_ce_bags_raw)
    else:
        s1_bags = _interleave_by_session(s1_all_bags)
        s2_bags = _interleave_by_session(s2_all_bags)
        s1_cf_bags = s1_ce_bags = s2_cf_bags = s2_ce_bags = []
    test_bags = _interleave_by_session(test_bags)

    if len(s1_bags) < min_bags_train or len(s2_bags) < min_bags_train or len(test_bags) < min_bags_test:
        raise ValueError(
            f"Pre-download OctoSense bag supply insufficient for configured diversity bounds: "
            f"s1={len(s1_bags)}/{min_bags_train}, s2={len(s2_bags)}/{min_bags_train}, test={len(test_bags)}/{min_bags_test}"
        )
    if use_ext_calib:
        min_bags_calib_pre = int(octo_cfg["min_bags_external_calib_split"])
        if any(len(b) < min_bags_calib_pre for b in (s1_cf_bags, s1_ce_bags, s2_cf_bags, s2_ce_bags)):
            raise ValueError(
                f"Pre-download external calibration bag supply insufficient (< {min_bags_calib_pre} bags): "
                f"s1_cf={len(s1_cf_bags)}, s1_ce={len(s1_ce_bags)}, s2_cf={len(s2_cf_bags)}, s2_ce={len(s2_ce_bags)}"
            )

    def _collect_stage_pool(
        stage_label: str,
        bags: list[dict],
        *,
        target_rows: int,
        min_bags: int,
        need_depth: bool,
        need_thermal: bool,
    ) -> list[dict]:
        pool: list[dict] = []
        batch_size = 4
        for start in range(0, len(bags), batch_size):
            chunk = bags[start : start + batch_size]
            with ThreadPoolExecutor(max_workers=min(batch_size, len(chunk))) as ex:
                futures = [
                    ex.submit(
                        _extract_bag_windows,
                        bag,
                        hf_id=hf_id,
                        revision=eff_rev,
                        official_provenance=meta_prov,
                        need_depth=need_depth,
                        need_thermal=need_thermal,
                        data_cfg=data_cfg,
                        octo_cfg=octo_cfg,
                    )
                    for bag in chunk
                ]
                batch_results = [fut.result() for fut in futures]
            for extracted in batch_results:
                pool.extend(extracted)
                distinct_cnt = len({x["bag_id"] for x in pool})
                if len(pool) >= target_rows and distinct_cnt >= min_bags:
                    print(
                        f"[OctoSense OctoSense] {stage_label}: ready ({len(pool)} windows across {distinct_cnt} bags)",
                        flush=True,
                    )
                    return pool
            print(
                f"[OctoSense OctoSense] {stage_label}: {len(pool)}/{target_rows} windows across "
                f"{len({x['bag_id'] for x in pool})}/{min_bags} bags",
                flush=True,
            )
        return pool

    s1_pool = _collect_stage_pool(
        "Stage-1 Adapt (RGB+Depth)",
        s1_bags,
        target_rows=headroom_train,
        min_bags=min_bags_train,
        need_depth=True,
        need_thermal=False,
    )
    s2_pool = _collect_stage_pool(
        "Stage-2 Adapt (RGB+Thermal)",
        s2_bags,
        target_rows=headroom_train,
        min_bags=min_bags_train,
        need_depth=False,
        need_thermal=True,
    )
    te_pool = _collect_stage_pool(
        "Test (RGB+Depth+Thermal)",
        test_bags,
        target_rows=headroom_test,
        min_bags=min_bags_test,
        need_depth=True,
        need_thermal=True,
    )

    if use_ext_calib:
        n_cfit = int(octo_cfg["external_calib_fit_samples"])
        n_ceval = int(octo_cfg["external_calib_eval_samples"])
        min_bags_calib = int(octo_cfg["min_bags_external_calib_split"])
        headroom_cfit = n_cfit + max(hr_min, int(math.ceil(n_cfit * hr_ratio)))
        headroom_ceval = n_ceval + max(hr_min, int(math.ceil(n_ceval * hr_ratio)))
        s1_cfit_pool = _collect_stage_pool(
            "Stage-1 Calib-Fit (RGB+Depth)",
            s1_cf_bags,
            target_rows=headroom_cfit,
            min_bags=min_bags_calib,
            need_depth=True,
            need_thermal=False,
        )
        s1_ceval_pool = _collect_stage_pool(
            "Stage-1 Calib-Eval (RGB+Depth)",
            s1_ce_bags,
            target_rows=headroom_ceval,
            min_bags=min_bags_calib,
            need_depth=True,
            need_thermal=False,
        )
        s2_cfit_pool = _collect_stage_pool(
            "Stage-2 Calib-Fit (RGB+Thermal)",
            s2_cf_bags,
            target_rows=headroom_cfit,
            min_bags=min_bags_calib,
            need_depth=False,
            need_thermal=True,
        )
        s2_ceval_pool = _collect_stage_pool(
            "Stage-2 Calib-Eval (RGB+Thermal)",
            s2_ce_bags,
            target_rows=headroom_ceval,
            min_bags=min_bags_calib,
            need_depth=False,
            need_thermal=True,
        )
        if any(
            len({x["bag_id"] for x in p}) < min_bags_calib
            for p in (s1_cfit_pool, s1_ceval_pool, s2_cfit_pool, s2_ceval_pool)
        ):
            raise ValueError(
                f"Fail-closed external calibration bag diversity check (< {min_bags_calib} distinct bags): "
                f"s1_cfit={len({x['bag_id'] for x in s1_cfit_pool})}, "
                f"s1_ceval={len({x['bag_id'] for x in s1_ceval_pool})}, "
                f"s2_cfit={len({x['bag_id'] for x in s2_cfit_pool})}, "
                f"s2_ceval={len({x['bag_id'] for x in s2_ceval_pool})}"
            )
    else:
        s1_cfit_pool = s1_ceval_pool = s2_cfit_pool = s2_ceval_pool = None

    if (
        len({x["bag_id"] for x in s1_pool}) < min_bags_train
        or len({x["bag_id"] for x in s2_pool}) < min_bags_train
        or len({x["bag_id"] for x in te_pool}) < min_bags_test
    ):
        raise ValueError(
            f"Fail-closed bag diversity check: distinct bags "
            f"(s1={len({x['bag_id'] for x in s1_pool})}/{min_bags_train}, "
            f"s2={len({x['bag_id'] for x in s2_pool})}/{min_bags_train}, "
            f"test={len({x['bag_id'] for x in te_pool})}/{min_bags_test})"
        )

    return build_octosense_splits_from_frames(
        s1_pool,
        s2_pool,
        te_pool,
        n_train=n_train,
        n_test=n_test,
        seed=seed,
        data_cfg=data_cfg,
        octo_cfg=octo_cfg,
        official_provenance=meta_prov,
        s1_calib_fit_pool=s1_cfit_pool,
        s1_calib_eval_pool=s1_ceval_pool,
        s2_calib_fit_pool=s2_cfit_pool,
        s2_calib_eval_pool=s2_ceval_pool,
    )
