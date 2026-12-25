"""Sensor transforms. The historical public API reads the same frozen defaults as the runner."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml


def validate_data_config(config):
    size = config["image_size"]
    if len(size) != 2 or any(type(d) is not int or d < 2 for d in size):
        raise ValueError("image_size must contain two pixel dimensions >= 2 for the gradient")
    for name in ("depth_percentiles", "thermal_percentiles"):
        low, high = config[name]
        if not 0 <= low < high <= 100:
            raise ValueError(f"Invalid percentile range in {name}")
    for name in ("depth_gradient_gain", "normalization_eps"):
        if not np.isfinite(config[name]) or not config[name] > 0:
            raise ValueError(f"Expected finite positive {name}")
    if not 0 < config["min_foreground_fraction"] <= 1:
        raise ValueError("Invalid min_foreground_fraction")
    for name, minimum in (("min_caption_chars", 1), ("max_keyword_overlap", 0)):
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"Invalid {name}")
    fields = config["group_fields"]
    if not isinstance(fields, list) or not fields or any(not isinstance(k, str) or not k.strip() for k in fields):
        raise ValueError("Expected nonempty group_fields")


def encoder_pixels(arr):
    """Exactly the RGB bytes passed to the native image processor, including for 16-bit sensors."""
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite image pixels")
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def pil_to_float_rgb(image, size):
    return np.asarray(image.convert("RGB").resize(tuple(size)), dtype=np.float32) / np.iinfo(np.uint8).max


def _normalized_plane(image, size, config, percentiles):
    if config is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "nyu_flir_2b.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))["data"]
    arr = np.asarray(image.resize(tuple(size or config["image_size"])), dtype=np.float32)
    gray = np.mean(arr, axis=-1) if arr.ndim == 3 else arr
    if gray.ndim != 2 or not np.isfinite(gray).all():
        raise ValueError("Sensor plane must be finite")
    lo, hi = (float(np.percentile(gray, p)) for p in config[percentiles])
    plane = np.clip((gray - lo) / max(hi - lo, config["normalization_eps"]), 0, 1)
    return plane, config


def encode_depth_pseudo_normal_rgb(pil_depth, size=None, *, config=None):
    plane, config = _normalized_plane(pil_depth, size, config, "depth_percentiles")
    gy, gx = np.gradient(plane)
    gain = config["depth_gradient_gain"]
    # Map signed surface gradients to channels centered at the mid-point of [0, 1].
    return np.stack([plane, np.clip(0.5 + gain * gx, 0, 1), np.clip(0.5 + gain * gy, 0, 1)], axis=-1).astype(np.float32)


def encode_thermal_intensity_rgb(pil_thermal, size=None, *, config=None):
    plane, _ = _normalized_plane(pil_thermal, size, config, "thermal_percentiles")
    return np.repeat(plane[..., None], 3, axis=-1).astype(np.float32)


def decode_nyu_1indexed_label_mask(raw_label_img):
    """Decode the original palette indices directly. Label 0 denotes the void border."""
    arr = np.asarray(raw_label_img, dtype=np.int32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2 or not arr.size:
        raise ValueError("Missing NYU label plane")
    return arr - 1
