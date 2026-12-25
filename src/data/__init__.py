"""Public API for the split-aware 2B dataset adapters."""
from .encoding import (decode_nyu_1indexed_label_mask, encode_depth_pseudo_normal_rgb,
                       encode_thermal_intensity_rgb, validate_data_config)
from .flir_thermal import build_flir_vqa_samples
from .nyu_depth import build_nyu_vqa_samples
from .octosense_trimodal import (
    build_octosense_splits,
    build_octosense_splits_from_frames,
    calibration_fingerprint,
    compute_left_stereo_rectification,
    extract_octosense_bag_windows_from_handles,
    fill_holes_nearest_spatial_valid_2d,
    match_nearest_monotonic_timestamp,
    pool_sparse_metric_depth_to_pseudo_normal_rgb,
    rectify_pinhole_radtan_rgb_np,
    sanitize_octosense_static_caption,
    validate_strictly_monotonic_timestamps,
)
from .split_manager import NYU_FOREGROUND_CLASSES, check_splits, verify_split_manifest

__all__ = [
    "NYU_FOREGROUND_CLASSES", "check_splits", "verify_split_manifest", "validate_data_config",
    "build_flir_vqa_samples", "build_nyu_vqa_samples", "decode_nyu_1indexed_label_mask",
    "encode_depth_pseudo_normal_rgb", "encode_thermal_intensity_rgb",
    "build_octosense_splits", "build_octosense_splits_from_frames",
    "calibration_fingerprint", "compute_left_stereo_rectification",
    "extract_octosense_bag_windows_from_handles", "fill_holes_nearest_spatial_valid_2d",
    "match_nearest_monotonic_timestamp", "pool_sparse_metric_depth_to_pseudo_normal_rgb",
    "rectify_pinhole_radtan_rgb_np", "sanitize_octosense_static_caption",
    "validate_strictly_monotonic_timestamps",
]
