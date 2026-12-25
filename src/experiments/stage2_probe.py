"""Stage-2 Thermal Readability & Interface Probe."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from functools import partial
import math
import os
from pathlib import Path
import random
from statistics import fmean
import time

import numpy as np

try:
    import torch
    from torch.nn import functional as F
    from src.sensors import ModalityResidualAdapter, ReliabilityHead, compute_dataset_rgb_rms
    from src.training.calibration import (
        REGIME_NAMES,
        fit_decoupled_reliability_heads,
        fit_stage_head_calibrators,
        fit_standardizer,
        fit_token_standardizers,
        sample_regime_blind_reliability_weights,
        score_decoupled_head,
        score_token_intrinsic_head,
        split_stage_train_and_calibration,
    )
    from .runner import resolve_revisions
except ImportError:  # pragma: no cover - allows offline aggregation/verification without local PyTorch
    torch = None  # type: ignore
    F = None  # type: ignore

from src.config import resolve_stage_budget
from src.coordination.reliability import (
    compute_2d_token_coords_yx,
    compute_unit_token_summary_np,
    extract_2d_token_reliability_descriptors,
    extract_aligned_patch_physics_descriptors,
    extract_semantic_reliability_descriptor,
    factor_2d_budget,
    slice_image_to_token_pixel_blocks,
    validate_token_grid_thw,
)
from src.data import check_splits, build_flir_vqa_samples, verify_split_manifest
from .corruption import (
    degrade_aux_raw_sensor_fault,
    degrade_aux_sensor_fault,
    degrade_rgb_dark_low_light,
    degrade_rgb_local_glare,
    degrade_rgb_whiteout_glare_fog,
    sample_corruption_rng,
)
from .manifest import build_manifest, canonical, fingerprint, new_run, write
from .registry import PROBE_CONDITIONS


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _ensure_bundle_grid(bundle: dict, key: str, eps: float, *, raw_image: np.ndarray, phys_cfg: dict) -> None:
    patches = bundle[key].detach().float().cpu().numpy()
    grid = validate_token_grid_thw(patches.shape[0], bundle["token_grid_thw"])
    bundle["token_grid_thw"] = grid
    if "token_coords_yx" not in bundle:
        bundle["token_coords_yx"] = compute_2d_token_coords_yx(grid)
    if "token_desc" not in bundle:
        bundle["token_desc"] = extract_2d_token_reliability_descriptors(patches, grid, eps=eps)
    if "token_pixel_blocks" not in bundle:
        bundle["token_pixel_blocks"] = slice_image_to_token_pixel_blocks(raw_image, grid)
    if "patch_phys_desc" not in bundle:
        bundle["patch_phys_desc"] = extract_aligned_patch_physics_descriptors(
            bundle["token_pixel_blocks"], grid, eps=eps, **phys_cfg
        )


def _encode_flir_with_native_thermal(rows, backbone, corruption, *, seed: int, split: str, rel_cfg: dict):
    """Encode RGB (clean/dark/glare/local_glare) AND native thermal `[ir, ir, ir]` with hash-derived RNG."""
    eps = float(rel_cfg["numerical_eps"])
    phys_cfg = rel_cfg["patch_physics"]
    one = torch.ones((), device=backbone.device)
    cached = []
    for row in rows:
        sid = str(row["sample_id"])
        rng_dark = sample_corruption_rng(seed, 2, split, sid, "dark")
        rng_glare = sample_corruption_rng(seed, 2, split, sid, "glare")
        rng_local = sample_corruption_rng(seed, 2, split, sid, "local_glare")
        rng_raw_fault = sample_corruption_rng(seed, 2, split, sid, "raw_fault")
        rng_fault = sample_corruption_rng(seed, 2, split, sid, "fault")
        item = {k: row[k] for k in ("sample_id", "modality", "split", "question", "answer_idx")}
        item["group_id"] = row.get("group_id", sid)
        item["group_ids"] = dict(row.get("group_ids") or {})

        local_glare_img, _ = degrade_rgb_local_glare(row["rgb"], rng_local, **corruption["local_glare"])
        for regime, img in (
            ("clean", row["rgb"]),
            ("dark", degrade_rgb_dark_low_light(row["rgb"], rng_dark, **corruption["dark"])),
            ("glare", degrade_rgb_whiteout_glare_fog(row["rgb"], rng_glare, **corruption["glare"])),
            ("local_glare", local_glare_img),
        ):
            rb = backbone.extract_vlm_vis_bundle(img)
            _ensure_bundle_grid(rb, "embeds", eps, raw_image=img, phys_cfg=phys_cfg)
            if split == "train":
                lg = backbone.forward_vlm_4choice(rb, [], row["question"], one, "none", False)
                rb["unimodal_true_prob"] = lg.float().softmax(-1)[row["answer_idx"]].item()
            item["rgb_" + regime] = rb

        native_ir = backbone.extract_vlm_vis_bundle(row["aux"])
        _ensure_bundle_grid(native_ir, "embeds", eps, raw_image=row["aux"], phys_cfg=phys_cfg)
        aux_clean = {
            "aux_patches": native_ir["embeds"],
            "token_grid_thw": native_ir["token_grid_thw"],
            "token_coords_yx": native_ir["token_coords_yx"],
            "token_pixel_blocks": native_ir["token_pixel_blocks"],
            "desc": native_ir["desc"],
            "token_desc": native_ir["token_desc"],
            "patch_phys_desc": native_ir["patch_phys_desc"],
            "summary": native_ir["summary"],
        }

        raw_fault_img, _ = degrade_aux_raw_sensor_fault(row["aux"], rng_raw_fault, **corruption["raw_fault"])
        raw_ir = backbone.extract_vlm_vis_bundle(raw_fault_img)
        _ensure_bundle_grid(raw_ir, "embeds", eps, raw_image=raw_fault_img, phys_cfg=phys_cfg)
        aux_raw_fault = {
            "aux_patches": raw_ir["embeds"],
            "token_grid_thw": raw_ir["token_grid_thw"],
            "token_coords_yx": raw_ir["token_coords_yx"],
            "token_pixel_blocks": raw_ir["token_pixel_blocks"],
            "desc": raw_ir["desc"],
            "token_desc": raw_ir["token_desc"],
            "patch_phys_desc": raw_ir["patch_phys_desc"],
            "summary": raw_ir["summary"],
        }

        fault_np = degrade_aux_sensor_fault(aux_clean["aux_patches"].float().numpy(), rng_fault, **corruption["fault"])
        aux_fault = {
            "aux_patches": torch.from_numpy(fault_np).to(aux_clean["aux_patches"].dtype),
            "token_grid_thw": aux_clean["token_grid_thw"],
            "token_coords_yx": aux_clean["token_coords_yx"],
            "token_pixel_blocks": aux_clean["token_pixel_blocks"].copy(),
            "desc": extract_semantic_reliability_descriptor(fault_np, eps=eps),
            "token_desc": extract_2d_token_reliability_descriptors(fault_np, aux_clean["token_grid_thw"], eps=eps),
            "patch_phys_desc": aux_clean["patch_phys_desc"].copy(),
            "summary": compute_unit_token_summary_np(fault_np, eps=eps),
        }
        item["native_ir"] = native_ir
        item["aux_clean"] = aux_clean
        item["aux_raw_fault"] = aux_raw_fault
        item["aux_fault"] = aux_fault
        cached.append(item)
    return cached


def _emit_row(emit, probe: str, row: dict, logits: torch.Tensor, tokens: int, weights=(), peer_id: str | None = None):
    if logits.shape != (4,) or not torch.isfinite(logits).all():
        raise ValueError(f"Non-finite or invalid 4-choice logits on {probe}")
    rec = {
        "probe": probe,
        "sample_id": row["sample_id"],
        "answer": int(row["answer_idx"]),
        "logits": logits.detach().float().cpu().tolist(),
        "tokens": int(tokens),
        "weights": [float(w) for w in weights],
    }
    if peer_id is not None:
        rec["peer_id"] = peer_id
    emit(rec)


def execute_stage2_probe(cfg, seed: int, backbone, flir_loader, emit):
    """Run T0..T3 and A2..A5 on disjoint FLIR train/test splits under regime-blind training."""
    train_cfg = cfg["training"]
    rel_cfg = cfg["method"]["log_reliability"]
    graft_cfg = cfg["method"]["ortho_graft"]
    dorm_cfg = cfg["method"]["dormancy"]
    dream_cfg = cfg["method"]["counterfactual_dream"]

    n_tr, n_te, n_epochs = resolve_stage_budget(cfg)
    k_act = dorm_cfg["active_tokens"]
    k_shell = dorm_cfg["shell_tokens"]
    pool_2d = bool(graft_cfg["spatial_pool_2d"])
    use_tok_spatial = bool(rel_cfg["learned_head"] and rel_cfg["token_spatial_reliability"])
    use_patch_phys_rgb = bool(use_tok_spatial and rel_cfg["use_patch_physics_rgb"])
    use_patch_phys_aux = bool(use_tok_spatial and rel_cfg["use_patch_physics_aux"])
    base_tok_dim = int(rel_cfg["token_descriptor_dim"])
    phys_tok_dim = int(rel_cfg["patch_physics_descriptor_dim"])
    rgb_tok_dim = base_tok_dim + (phys_tok_dim if use_patch_phys_rgb else 0)
    ir_tok_dim = base_tok_dim + (phys_tok_dim if use_patch_phys_aux else 0)
    gate_ds_tok = bool(rel_cfg["gate_deepstack_tokenwise"] and use_tok_spatial)
    ds_power = float(rel_cfg["deepstack_gate_power"])
    use_cal_split = bool(rel_cfg["calibration_split_enabled"])
    use_sharpen = bool(rel_cfg["routing_sharpen_enabled"])

    source = cfg["datasets"]["stage2_thermal"]["hf_id"]
    raw_train, raw_test = flir_loader(source, n_tr, n_te, seed, config=cfg["data"])
    if (len(raw_train), len(raw_test)) != (n_tr, n_te):
        raise ValueError("Unexpected FLIR split size")
    raw_train = sorted(raw_train, key=lambda r: str(r["sample_id"]))
    raw_test = sorted(raw_test, key=lambda r: str(r["sample_id"]))
    split_manifest = check_splits(
        raw_train,
        raw_test,
        require_groups=cfg["eval"]["require_verified_groups"],
        max_keyword_overlap=cfg["data"]["max_keyword_overlap"],
    )

    tr_data = _encode_flir_with_native_thermal(
        raw_train, backbone, cfg["corruption"], seed=seed, split="train", rel_cfg=rel_cfg
    )
    te_data = _encode_flir_with_native_thermal(
        raw_test, backbone, cfg["corruption"], seed=seed, split="test", rel_cfg=rel_cfg
    )
    del raw_train, raw_test

    tr_data = sorted(tr_data, key=lambda r: str(r["sample_id"]))
    cal_cfg = rel_cfg["calibration"]
    adapt_data, calib_data, _ = split_stage_train_and_calibration(
        tr_data,
        enabled=use_cal_split,
        split_fraction=float(cal_cfg["split_fraction"]),
        min_samples=int(cal_cfg["min_samples"]),
        seed=seed,
        stage=2,
        require_group_disjoint=bool(cfg["eval"]["require_verified_groups"]),
        min_mandatory_group_samples=int(cal_cfg["min_mandatory_group_disjoint_samples"]),
    )
    one = torch.ones((), device=backbone.device)
    num_eps = float(rel_cfg["numerical_eps"])
    native_rgb_rms = compute_dataset_rgb_rms(adapt_data, eps=num_eps)
    route_mode = rel_cfg["routing_mode"] if rel_cfg["inject_attention"] else "none"
    cross_visual = bool(rel_cfg["bias_cross_stream_visual"])
    gate_ds_cfg = bool(rel_cfg["gate_deepstack_residuals"])
    learned_head = bool(rel_cfg["learned_head"])
    min_eps = float(rel_cfg["min_precision_eps"])

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        adapter = ModalityResidualAdapter(
            backbone.d_aux,
            backbone.d_model,
            graft_cfg["adapter_rank"],
            k_act,
            k_shell,
            native_rgb_rms=native_rgb_rms,
            query_init_std=train_cfg["query_init_std"],
            max_log_rms_drift=graft_cfg["max_log_rms_drift"],
            max_attn_mix=graft_cfg["adapter_max_attn_mix"],
            numerical_eps=num_eps,
        ).to(backbone.device)
        rgb_head = ReliabilityHead(
            rel_cfg["intrinsic_descriptor_dim"], train_cfg["reliability_hidden_dim"], min_eps
        ).to(backbone.device)
        ir_head = ReliabilityHead(
            rel_cfg["intrinsic_descriptor_dim"], train_cfg["reliability_hidden_dim"], min_eps
        ).to(backbone.device)
        peer_head = ReliabilityHead(
            rel_cfg["peer_descriptor_dim"], train_cfg["reliability_hidden_dim"], min_eps
        ).to(backbone.device)
        rgb_tok_head = (
            ReliabilityHead(rgb_tok_dim, train_cfg["reliability_hidden_dim"], min_eps).to(backbone.device)
            if use_tok_spatial else None
        )
        ir_tok_head = (
            ReliabilityHead(ir_tok_dim, train_cfg["reliability_hidden_dim"], min_eps).to(backbone.device)
            if use_tok_spatial else None
        )

    def _proj_aux(aux_b, k):
        p = aux_b["aux_patches"].to(device=backbone.device, dtype=torch.float32)
        return adapter(p, k, spatial_pool_2d=pool_2d, token_grid_thw=aux_b["token_grid_thw"])

    # 1. Pre-training zero-shot probes
    adapter.eval()
    mismatch_shift = max(1, len(te_data) // 2)
    with torch.no_grad():
        for idx, row in enumerate(te_data):
            peer = te_data[(idx + mismatch_shift) % len(te_data)]
            q = row["question"]
            _emit_row(emit, "T0_Text_Only", row, backbone.forward_vlm_4choice(None, [], q, one, "none", False), 0)
            for tag, rk in (("T1_RGB_Clean", "rgb_clean"), ("T1_RGB_Dark", "rgb_dark"), ("T1_RGB_Glare", "rgb_glare")):
                lg = backbone.forward_vlm_4choice(row[rk], [], q, one, "none", False)
                _emit_row(emit, tag, row, lg, len(row[rk]["embeds"]))
            lg_t2 = backbone.forward_vlm_4choice(row["native_ir"], [], q, one, "none", False)
            _emit_row(emit, "T2_Native_Thermal", row, lg_t2, len(row["native_ir"]["embeds"]))
            lg_t3 = backbone.forward_vlm_4choice(peer["native_ir"], [], q, one, "none", False)
            _emit_row(emit, "T3_Native_Thermal_Mismatch", row, lg_t3, len(peer["native_ir"]["embeds"]), peer_id=peer["sample_id"])

            toks_a2 = _proj_aux(row["aux_clean"], k_act)
            lg_a2 = backbone.forward_vlm_4choice(None, [(toks_a2, one)], q, one, "none", False)
            _emit_row(emit, "A2_Aux_ZeroInit", row, lg_a2, len(toks_a2), (1.0,))

    # 2. regime-blind adapter training (zero regime -> pi branching!)
    adapter.train().requires_grad_(True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=train_cfg["adapter_lr"], weight_decay=train_cfg["weight_decay"])
    opt.zero_grad()
    p_reg = dream_cfg["regime_probs"]
    reg_weights = [p_reg[name] for name in REGIME_NAMES]
    accum = train_cfg["grad_accum_steps"]
    count = len(adapt_data)
    offset = train_cfg["conflict_offset"] % count or 1
    total_steps = count * n_epochs
    step = 0
    for ep in range(n_epochs):
        order = list(range(count))
        random.Random(seed + ep * 31).shuffle(order)
        for i in order:
            row = adapt_data[i]
            peer_row = adapt_data[(i + offset) % count]
            rng = random.Random(step * 17 + seed + ep * 131)
            regime = rng.choices(REGIME_NAMES, weights=reg_weights, k=1)[0]
            if regime == "clean_concordant":
                rgb_src, aux_src = row["rgb_clean"], row["aux_clean"]
            elif regime == "dark_low_light_rgb":
                rgb_src, aux_src = row["rgb_dark"], row["aux_clean"]
            elif regime == "whiteout_glare_fog_rgb":
                rgb_src, aux_src = row["rgb_glare"], row["aux_clean"]
            elif regime == "local_glare_rgb":
                rgb_src, aux_src = row["rgb_local_glare"], row["aux_clean"]
            elif regime == "raw_sensor_fault_aux":
                rgb_src, aux_src = row["rgb_clean"], row["aux_raw_fault"]
            elif regime == "aux_sensor_fault_shuffle":
                rgb_src, aux_src = row["rgb_clean"], row["aux_fault"]
            else:
                rgb_src, aux_src = row["rgb_clean"], peer_row["aux_clean"]

            u_drop = rng.random()
            u_cont_r = rng.random()
            u_cont_a = rng.random()
            u_spatial = rng.random()
            u_side = rng.random()
            u_spatial_aux = rng.random()
            u_side_aux = rng.random()
            rgb_in = {k: v for k, v in rgb_src.items() if k != "unimodal_true_prob"}
            toks = _proj_aux(aux_src, k_act)
            pi_r, pi_a, gate_ds, pi_rgb_tok, pi_aux_tok = sample_regime_blind_reliability_weights(
                train_cfg,
                u_drop,
                u_cont_r,
                u_cont_a,
                learned=learned_head,
                gate_ds_cfg=gate_ds_cfg,
                device=backbone.device,
                n_rgb_tokens=len(rgb_in["embeds"]),
                n_aux_tokens=len(toks),
                u_spatial=u_spatial,
                u_side=u_side,
                u_spatial_aux=u_spatial_aux,
                u_side_aux=u_side_aux,
                token_spatial=use_tok_spatial,
            )

            aux_entry_tr = (toks, pi_a, pi_aux_tok) if pi_aux_tok is not None else (toks, pi_a)
            logits = backbone.forward_vlm_4choice(
                rgb_in,
                [aux_entry_tr],
                row["question"],
                pi_r,
                route_mode,
                gate_ds,
                bias_cross_stream_visual=cross_visual,
                pi_rgb_tokens=pi_rgb_tok,
                gate_deepstack_tokenwise=gate_ds_tok,
                deepstack_gate_power=ds_power,
            )
            target = torch.tensor([row["answer_idx"]], device=backbone.device, dtype=torch.long)
            loss = F.cross_entropy(logits.unsqueeze(0), target)
            block = min(accum, total_steps - (step // accum) * accum)
            (loss / block).backward()
            step += 1
            if step % accum == 0 or step == total_steps:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), train_cfg["grad_clip_norm"], error_if_nonfinite=True)
                opt.step()
                opt.zero_grad()
    adapter.eval().requires_grad_(False)

    # 3. Decoupled outcome-proxy + peer + optional 2D-token calibration on adaptation/calibration splits
    standardizer = fit_standardizer(adapt_data, rel_cfg, train_cfg["conflict_offset"])
    rgb_tstd, ir_tstd = (
        fit_token_standardizers(
            adapt_data,
            rel_cfg,
            use_patch_physics_rgb=use_patch_phys_rgb,
            use_patch_physics_aux=use_patch_phys_aux,
        )
        if use_tok_spatial else (None, None)
    )
    probe_cals = None
    if learned_head:
        fit_decoupled_reliability_heads(
            train_data=adapt_data,
            standardizer=standardizer,
            rgb_head=rgb_head,
            aux_head=ir_head,
            peer_head=peer_head,
            project_tokens_fn=_proj_aux,
            predict_fn=backbone.forward_vlm_4choice,
            cfg=cfg,
            device=backbone.device,
            rgb_tok_std=rgb_tstd,
            aux_tok_std=ir_tstd,
            rgb_token_head=rgb_tok_head,
            aux_token_head=ir_tok_head,
            use_patch_physics_rgb=use_patch_phys_rgb,
            use_patch_physics_aux=use_patch_phys_aux,
        )
    for m in (rgb_head, ir_head, peer_head, rgb_tok_head, ir_tok_head):
        if m is not None:
            m.eval().requires_grad_(False)
    if learned_head:
        probe_cals = fit_stage_head_calibrators(
            calib_data=calib_data,
            standardizer=standardizer,
            rgb_head=rgb_head,
            aux_head=ir_head,
            peer_head=peer_head,
            project_tokens_fn=_proj_aux,
            predict_fn=backbone.forward_vlm_4choice,
            cfg=cfg,
            device=backbone.device,
            fit_platt=use_cal_split,
            sharpen_enabled=use_sharpen,
            rgb_tok_std=rgb_tstd,
            aux_tok_std=ir_tstd,
            rgb_token_head=rgb_tok_head,
            aux_token_head=ir_tok_head,
            use_patch_physics_rgb=use_patch_phys_rgb,
            use_patch_physics_aux=use_patch_phys_aux,
        )

    def _pool_ir_tok_pi(raw_pi: torch.Tensor, grid_thw) -> torch.Tensor:
        if pool_2d:
            _, h_in, w_in = grid_thw
            h_out, w_out = factor_2d_budget(k_act)
            if (h_in, w_in) == (h_out, w_out):
                return raw_pi
            return F.adaptive_avg_pool2d(raw_pi.reshape(1, 1, h_in, w_in), (h_out, w_out)).reshape(k_act)
        return F.adaptive_avg_pool1d(raw_pi.view(1, 1, -1), k_act).reshape(k_act)

    # 4. Post-training probes: A3, A3_Mismatch, A4, A5
    with torch.no_grad():
        for idx, row in enumerate(te_data):
            peer = te_data[(idx + mismatch_shift) % len(te_data)]
            q = row["question"]
            toks = _proj_aux(row["aux_clean"], k_act)
            toks_mis = _proj_aux(peer["aux_clean"], k_act)

            _emit_row(emit, "A3_Aux_Trained", row, backbone.forward_vlm_4choice(None, [(toks, one)], q, one, "none", False), len(toks), (1.0,))
            _emit_row(
                emit, "A3_Aux_Mismatch", row,
                backbone.forward_vlm_4choice(None, [(toks_mis, one)], q, one, "none", False),
                len(toks_mis), (1.0,), peer_id=peer["sample_id"],
            )

            for tag_eq, tag_lr, rk in (
                ("A4_Fused_EqualWeight_Dark", "A5_Fused_LogRelBias_Dark", "rgb_dark"),
                ("A4_Fused_EqualWeight_Glare", "A5_Fused_LogRelBias_Glare", "rgb_glare"),
            ):
                rb = row[rk]
                ab = row["aux_clean"]
                lg_eq = backbone.forward_vlm_4choice(rb, [(toks, one)], q, one, "none", False)
                _emit_row(emit, tag_eq, row, lg_eq, len(toks), (1.0, 1.0))

                rgb_tok_pi = aux_tok_pi = None
                if learned_head:
                    pr = score_decoupled_head(
                        standardizer,
                        rgb_head,
                        peer_head,
                        rb,
                        ab,
                        rel_cfg,
                        backbone.device,
                        intrinsic_calibrator=probe_cals["rgb"] if probe_cals else None,
                        peer_calibrator=probe_cals["peer"] if probe_cals else None,
                    )
                    pa = score_decoupled_head(
                        standardizer,
                        ir_head,
                        peer_head,
                        ab,
                        rb,
                        rel_cfg,
                        backbone.device,
                        intrinsic_calibrator=probe_cals["aux"] if probe_cals else None,
                        peer_calibrator=probe_cals["peer"] if probe_cals else None,
                    )
                    if use_tok_spatial:
                        rgb_tok_pi = torch.clamp(
                            score_token_intrinsic_head(
                                rgb_tstd,
                                rgb_tok_head,
                                rb,
                                backbone.device,
                                modality="rgb",
                                use_patch_physics=use_patch_phys_rgb,
                                base_dim=base_tok_dim,
                                phys_dim=phys_tok_dim,
                                token_calibrator=probe_cals["rgb_token"] if probe_cals else None,
                            ),
                            min=min_eps,
                            max=1.0,
                        )
                        ir_raw_pi = torch.clamp(
                            score_token_intrinsic_head(
                                ir_tstd,
                                ir_tok_head,
                                ab,
                                backbone.device,
                                modality="aux",
                                use_patch_physics=use_patch_phys_aux,
                                base_dim=base_tok_dim,
                                phys_dim=phys_tok_dim,
                                token_calibrator=probe_cals["aux_token"] if probe_cals else None,
                            ),
                            min=min_eps,
                            max=1.0,
                        )
                        aux_tok_pi = torch.clamp(_pool_ir_tok_pi(ir_raw_pi, ab["token_grid_thw"]), min=min_eps, max=1.0)
                else:
                    pr, pa = one, one
                aux_entry = (toks, pa, aux_tok_pi) if aux_tok_pi is not None else (toks, pa)
                lg_lr = backbone.forward_vlm_4choice(
                    rb,
                    [aux_entry],
                    q,
                    pr,
                    route_mode,
                    gate_ds_cfg,
                    bias_cross_stream_visual=cross_visual,
                    pi_rgb_tokens=rgb_tok_pi,
                    gate_deepstack_tokenwise=gate_ds_tok,
                    deepstack_gate_power=ds_power,
                )
                _emit_row(emit, tag_lr, row, lg_lr, len(toks), (pr, pa))

    return {"thermal": split_manifest}


def aggregate_stage2_probe(rows: list[dict], splits: dict, cfg: dict, seed: int) -> dict:
    """Recompute all Stage-2 diagnostic accuracies and paired deltas with full intervention schema verification."""
    if set(splits) != {"thermal"}:
        raise ValueError("Stage-2 probe expects a single 'thermal' split manifest")
    info = verify_split_manifest(
        splits["thermal"],
        require_groups=cfg["eval"]["require_verified_groups"],
        max_keyword_overlap=cfg["data"]["max_keyword_overlap"],
    )
    n_tr, n_te, _ = resolve_stage_budget(cfg)
    expected_counts = {"train": n_tr, "test": n_te}
    if info["counts"] != expected_counts:
        raise ValueError("Unexpected FLIR sample counts in probe manifest")

    test_list = [s for s in info["samples"] if s["split"] == "test"]
    test_samples = {s["sample_id"]: s["answer_idx"] for s in test_list}
    mismatch_shift = max(1, len(test_list) // 2)
    expected_peer = {
        s["sample_id"]: test_list[(idx + mismatch_shift) % len(test_list)]["sample_id"]
        for idx, s in enumerate(test_list)
    }
    k_act = cfg["method"]["dormancy"]["active_tokens"]
    min_eps = cfg["method"]["log_reliability"]["min_precision_eps"]

    seen = set()
    native_tokens: dict[str, int] = {}
    by_probe = defaultdict(list)
    for row in rows:
        p, sid = row["probe"], row["sample_id"]
        if p not in PROBE_CONDITIONS or sid not in test_samples or (p, sid) in seen:
            raise ValueError(f"Invalid or duplicate Stage-2 probe record: {(p, sid)}")
        if type(row.get("answer")) is not int or row["answer"] != test_samples[sid]:
            raise ValueError("Gold answer mismatch in Stage-2 probe")
        logits = row.get("logits")
        if not isinstance(logits, list) or len(logits) != 4 or not all(_number(v) for v in logits):
            raise ValueError("Invalid or non-finite 4-choice logits")
        tokens = row.get("tokens")
        weights = row.get("weights")
        if type(tokens) is not int or not isinstance(weights, list) or not all(_number(w) for w in weights):
            raise ValueError("Invalid token count or reliability weight list")

        if p in ("T3_Native_Thermal_Mismatch", "A3_Aux_Mismatch"):
            if row.get("peer_id") != expected_peer[sid]:
                raise ValueError(f"Mismatched probe {p} has invalid deterministic peer_id")
        elif "peer_id" in row:
            raise ValueError(f"Unexpected peer_id in non-mismatch probe {p}")

        if p == "T0_Text_Only":
            if tokens != 0 or weights != []:
                raise ValueError("T0_Text_Only must have 0 visual tokens and empty weights")
        elif p in ("T1_RGB_Clean", "T1_RGB_Dark", "T1_RGB_Glare", "T2_Native_Thermal", "T3_Native_Thermal_Mismatch"):
            if tokens <= 0 or weights != []:
                raise ValueError(f"Native single-image probe {p} must have >0 tokens and empty weights")
            ref_sid = expected_peer[sid] if p == "T3_Native_Thermal_Mismatch" else sid
            if native_tokens.setdefault(ref_sid, tokens) != tokens:
                raise ValueError(f"Inconsistent native image token count for sample {ref_sid}")
        elif p in ("A2_Aux_ZeroInit", "A3_Aux_Trained", "A3_Aux_Mismatch"):
            if tokens != k_act or weights != [1.0]:
                raise ValueError(f"Unimodal auxiliary probe {p} must use {k_act} tokens and neutral weight [1.0]")
        elif p in ("A4_Fused_EqualWeight_Dark", "A4_Fused_EqualWeight_Glare"):
            if tokens != k_act or weights != [1.0, 1.0]:
                raise ValueError(f"Equal-weight probe {p} must use {k_act} tokens and weights [1.0, 1.0]")
        elif p in ("A5_Fused_LogRelBias_Dark", "A5_Fused_LogRelBias_Glare"):
            if tokens != k_act or len(weights) != 2 or not all(min_eps - 1e-6 <= w <= 1.0 for w in weights):
                raise ValueError(f"Log-reliability probe {p} has out-of-range tokens or weights")

        seen.add((p, sid))
        pred = max(range(4), key=logits.__getitem__)
        by_probe[p].append(pred == row["answer"])

    expected_total = len(PROBE_CONDITIONS) * len(test_samples)
    if len(seen) != expected_total:
        raise ValueError(f"Incomplete Stage-2 probe observations: {len(seen)} != {expected_total}")

    acc = {p: round(fmean(by_probe[p]), 4) for p in PROBE_CONDITIONS}
    t1_deg = round(0.5 * (acc["T1_RGB_Dark"] + acc["T1_RGB_Glare"]), 4)
    a4_deg = round(0.5 * (acc["A4_Fused_EqualWeight_Dark"] + acc["A4_Fused_EqualWeight_Glare"]), 4)
    a5_deg = round(0.5 * (acc["A5_Fused_LogRelBias_Dark"] + acc["A5_Fused_LogRelBias_Glare"]), 4)
    acc["T1_RGB_Degraded_Avg"] = t1_deg
    acc["A4_Fused_EqualWeight_Degraded_Avg"] = a4_deg
    acc["A5_Fused_LogRelBias_Degraded_Avg"] = a5_deg

    deltas = {
        "T2_minus_T0_text_gain": round(acc["T2_Native_Thermal"] - acc["T0_Text_Only"], 4),
        "T2_minus_T3_mismatch_gain": round(acc["T2_Native_Thermal"] - acc["T3_Native_Thermal_Mismatch"], 4),
        "A2_minus_T2_zeroinit_interface_gap": round(acc["A2_Aux_ZeroInit"] - acc["T2_Native_Thermal"], 4),
        "A3_minus_T2_trained_interface_gap": round(acc["A3_Aux_Trained"] - acc["T2_Native_Thermal"], 4),
        "A3_minus_A3_mismatch_gain": round(acc["A3_Aux_Trained"] - acc["A3_Aux_Mismatch"], 4),
        "A5_minus_T1_degraded_gain": round(a5_deg - t1_deg, 4),
        "A5_minus_A4_logrel_routing_gain": round(a5_deg - a4_deg, 4),
    }
    gates = cfg["probe_gates_s2"]
    diagnostics = {
        "D01_no_severe_text_shortcut": bool(acc["T0_Text_Only"] <= gates["max_text_only_acc"]),
        "D02_native_thermal_informative": bool(
            deltas["T2_minus_T0_text_gain"] >= gates["min_native_thermal_gain_over_text"]
            and deltas["T2_minus_T3_mismatch_gain"] >= gates["min_native_thermal_gain_over_mismatch"]
        ),
        "D03a_aux_interface_preserves_signal": bool(
            deltas["A3_minus_T2_trained_interface_gap"] >= gates["min_trained_aux_vs_native_gap"]
            and deltas["A3_minus_A3_mismatch_gain"] > gates["min_trained_aux_gain_over_mismatch"]
        ),
        "D03b_logrel_fusion_beats_degraded_rgb": bool(
            deltas["A5_minus_T1_degraded_gain"] >= gates["min_logrel_gain_over_degraded_rgb"]
        ),
    }
    diagnostics["STAGE2_DIAGNOSTIC_PASSED"] = all(diagnostics.values())
    return {
        "mode": "probe_stage2",
        "seed": seed,
        "observations": expected_total,
        "accuracies": acc,
        "paired_deltas": deltas,
        "diagnostics": diagnostics,
        "group_verified": bool(info["group_verified"]),
    }


def run_stage2_probe(cfg, seed: int, output_dir: Path, require_clean: bool = False) -> dict:
    """Execute the Stage-2 thermal diagnostic probe on a remote CUDA GPU."""
    from src.backbone import FrozenBackbone
    from src.evaluation.verify import verify_run
    from src.cli import enforce_cuda_runtime_guard

    enforce_cuda_runtime_guard(False)
    if not torch.cuda.is_available():
        raise RuntimeError("Stage-2 probe requires CUDA")
    manifest = build_manifest(cfg, "probe_stage2", seed)
    if require_clean and (not manifest["source"]["commit"] or manifest["source"]["dirty"] is not False):
        raise RuntimeError("Package the run from a clean Git revision (--require-clean).")

    run = new_run(output_dir, prefix="STAGE2-PROBE")
    print("Stage-2 Probe Run directory:", run, flush=True)
    manifest.update(run_id=run.name, request_id=os.environ.get("OMNI_REQUEST_ID", run.name), status="RUNNING")
    write(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.cuda.reset_peak_memory_stats()
        revisions = resolve_revisions(cfg)
        manifest["revisions"] = revisions
        write(run / "manifest.json", manifest)

        backbone = FrozenBackbone(cfg, revision=revisions["backbone"])
        rows = []
        with (run / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            def emit(item):
                stream.write(canonical(item) + "\n")
                rows.append(item)

            flir_loader = partial(build_flir_vqa_samples, revision=revisions["stage2_thermal"])
            splits = execute_stage2_probe(cfg, seed, backbone, flir_loader, emit)

        torch.cuda.synchronize()
        write(run / "splits.json", splits)
        summary = aggregate_stage2_probe(rows, splits, cfg, seed)
        write(run / "summary.json", summary)
        manifest.update(
            status="COMPLETED",
            completed_utc=datetime.now(timezone.utc).isoformat(),
            actual_backbone=backbone.vlm_id,
            actual_aux_mode=backbone.aux_mode,
            gpu=torch.cuda.get_device_name(),
            wall_seconds=time.monotonic() - start,
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
            rows_sha256=fingerprint(rows),
            splits_sha256=fingerprint(splits),
            summary_sha256=fingerprint(summary),
        )
        write(run / "manifest.json", manifest)
        verify_run(run, require_clean=require_clean)
        print("[STAGE2-PROBE VERIFIED]", summary["diagnostics"], flush=True)
        return summary
    except BaseException as exc:
        manifest.update(status="INVALID", error_type=type(exc).__name__)
        write(run / "manifest.json", manifest)
        raise
