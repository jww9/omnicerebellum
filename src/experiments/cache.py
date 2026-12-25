"""Stage-local feature cache with strict separation between model bundles and scorer-only corruption masks."""
from __future__ import annotations

import numpy as np
import torch

from src.config import load_config
from src.coordination.reliability import (
    align_scorer_mask_to_token_blocks_np,
    compute_2d_token_coords_yx,
    compute_unit_token_summary_np,
    extract_2d_token_reliability_descriptors,
    extract_aligned_patch_physics_descriptors,
    extract_semantic_reliability_descriptor,
    slice_image_to_token_pixel_blocks,
    validate_token_grid_thw,
)
from .corruption import (
    degrade_aux_raw_sensor_fault,
    degrade_aux_sensor_fault,
    degrade_rgb_dark_low_light,
    degrade_rgb_local_glare,
    degrade_rgb_whiteout_glare_fog,
    sample_corruption_rng,
)


def _ensure_grid_metadata(
    bundle: dict,
    key: str,
    eps: float,
    *,
    raw_image: np.ndarray | None = None,
    phys_cfg: dict | None = None,
) -> None:
    """Ensure lightweight test doubles also satisfy the explicit 2D grid and pre-ViT patch physics contract."""
    tensor = bundle[key]
    patches = tensor.detach().float().cpu().numpy()
    n_tok = patches.shape[0]
    if "token_grid_thw" not in bundle:
        raise ValueError(f"Visual bundle missing required token_grid_thw for {key} (n={n_tok})")
    grid = validate_token_grid_thw(n_tok, bundle["token_grid_thw"])
    bundle["token_grid_thw"] = grid
    if "token_coords_yx" not in bundle:
        bundle["token_coords_yx"] = compute_2d_token_coords_yx(grid)
    if "token_desc" not in bundle:
        bundle["token_desc"] = extract_2d_token_reliability_descriptors(patches, grid, eps=eps)
    if "token_pixel_blocks" not in bundle and raw_image is not None:
        bundle["token_pixel_blocks"] = slice_image_to_token_pixel_blocks(raw_image, grid)
        bundle.setdefault("patch_alignment_mode", "synthetic_uniform_grid")
    if "patch_phys_desc" not in bundle and "token_pixel_blocks" in bundle:
        if not phys_cfg:
            raise ValueError("Missing required patch_physics configuration for patch_phys_desc extraction")
        bundle["patch_phys_desc"] = extract_aligned_patch_physics_descriptors(
            bundle["token_pixel_blocks"], grid, eps=eps, **phys_cfg
        )


@torch.no_grad()
def encode_split(
    rows,
    backbone,
    corruption,
    *,
    seed: int,
    stage: int,
    split: str,
    return_scorer_masks: bool = False,
    rel_cfg: dict | None = None,
):
    if split not in ("train", "calib_fit", "calib_eval", "test") or not rows:
        raise ValueError("Expected a nonempty train, calib_fit, calib_eval, or test split")
    eff_rel = rel_cfg or getattr(backbone, "reliability", None) or load_config()["method"]["log_reliability"]
    eps = float(eff_rel["numerical_eps"])
    phys_cfg = eff_rel["patch_physics"]
    cached = []
    scorer_masks: dict[str, dict[str, list[float]]] = {}

    for row in rows:
        if row["split"] != split:
            raise ValueError("Unexpected split")
        sid = str(row["sample_id"])
        rng_dark = sample_corruption_rng(seed, stage, split, sid, "dark")
        rng_glare = sample_corruption_rng(seed, stage, split, sid, "glare")
        rng_local_glare = sample_corruption_rng(seed, stage, split, sid, "local_glare")
        rng_raw_fault = sample_corruption_rng(seed, stage, split, sid, "raw_fault")
        rng_fault = sample_corruption_rng(seed, stage, split, sid, "fault")

        sample = {k: row[k] for k in ("sample_id", "modality", "split", "question", "answer_idx")}
        sample["group_id"] = row.get("group_id", sid)
        sample["group_ids"] = dict(row.get("group_ids") or {})
        if "frame_key" in row:
            sample["frame_key"] = str(row["frame_key"])
        if split == "test":
            sample.update({k: row[k] for k in ("true_label_str", "distractor_str", "group_id")})

        local_glare_img, local_glare_mask_hw = degrade_rgb_local_glare(
            row["rgb"], rng_local_glare, **corruption["local_glare"]
        )
        for regime, image in (
            ("clean", row["rgb"]),
            ("dark", degrade_rgb_dark_low_light(row["rgb"], rng_dark, **corruption["dark"])),
            ("glare", degrade_rgb_whiteout_glare_fog(row["rgb"], rng_glare, **corruption["glare"])),
            ("local_glare", local_glare_img),
        ):
            feat = backbone.extract_vlm_vis_bundle(image)
            _ensure_grid_metadata(feat, "embeds", eps, raw_image=image, phys_cfg=phys_cfg)
            if split in ("train", "calib_fit", "calib_eval"):
                one = torch.ones((), device=backbone.device)
                logits = backbone.forward_vlm_4choice(feat, [], row["question"], one, "none", False)
                feat["unimodal_true_prob"] = logits.float().softmax(-1)[row["answer_idx"]].item()
            sample["rgb_" + regime] = feat

        if split == "test":
            lg_grid = sample["rgb_local_glare"]["token_grid_thw"]
            lg_blk = sample["rgb_local_glare"]["token_pixel_blocks"].shape[1:3]
            pooled_glare_mask = align_scorer_mask_to_token_blocks_np(
                local_glare_mask_hw, lg_grid, block_hw=(int(lg_blk[0]), int(lg_blk[1]))
            ).reshape(-1)
            scorer_masks[sid] = {
                "local_glare_token_mask": [round(float(v), 6) for v in pooled_glare_mask.tolist()],
            }

        aux_clean = backbone.extract_aux_bundle(row["aux"])
        _ensure_grid_metadata(aux_clean, "aux_patches", eps, raw_image=row["aux"], phys_cfg=phys_cfg)

        raw_fault_img, raw_fault_mask_hw = degrade_aux_raw_sensor_fault(
            row["aux"], rng_raw_fault, **corruption["raw_fault"]
        )
        aux_raw_fault = backbone.extract_aux_bundle(raw_fault_img)
        _ensure_grid_metadata(aux_raw_fault, "aux_patches", eps, raw_image=raw_fault_img, phys_cfg=phys_cfg)
        if split == "test":
            af_grid = aux_raw_fault["token_grid_thw"]
            af_blk = aux_raw_fault["token_pixel_blocks"].shape[1:3]
            pooled_fault_mask = align_scorer_mask_to_token_blocks_np(
                raw_fault_mask_hw, af_grid, block_hw=(int(af_blk[0]), int(af_blk[1]))
            ).reshape(-1)
            scorer_masks[sid]["raw_fault_token_mask"] = [round(float(v), 6) for v in pooled_fault_mask.tolist()]

        fault_np = degrade_aux_sensor_fault(
            aux_clean["aux_patches"].float().numpy(), rng_fault, **corruption["fault"]
        )
        aux_grid = aux_clean["token_grid_thw"]
        sample["aux_clean"] = aux_clean
        sample["aux_raw_fault"] = aux_raw_fault
        sample["aux_fault"] = dict(
            aux_patches=torch.from_numpy(fault_np).to(aux_clean["aux_patches"].dtype),
            token_grid_thw=aux_grid,
            token_coords_yx=aux_clean["token_coords_yx"],
            token_pixel_blocks=aux_clean["token_pixel_blocks"].copy(),
            desc=extract_semantic_reliability_descriptor(fault_np, eps=eps),
            token_desc=extract_2d_token_reliability_descriptors(fault_np, aux_grid, eps=eps),
            patch_phys_desc=aux_clean["patch_phys_desc"].copy(),
            summary=compute_unit_token_summary_np(fault_np, eps=eps),
        )
        cached.append(sample)

    if return_scorer_masks:
        return cached, scorer_masks
    return cached
