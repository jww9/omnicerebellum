"""One stage at a time across all arms. Keep test inputs and scorer masks strictly outside training."""
from datetime import datetime, timezone
from functools import partial
import os
import random
from pathlib import Path
import time

import numpy as np
import torch

from src.config import DEFAULT_PROFILE, resolve_backbone_id, resolve_stage_budget
from src.data import check_splits, build_flir_vqa_samples, build_nyu_vqa_samples, build_octosense_splits
from src.evaluation.probes import (
    PAIR_REGIMES,
    after_training,
    after_training_octosense,
    baseline,
    baseline_sync_3s,
    pair,
)
from src.evaluation.scoring import aggregate, aggregate_octosense
from src.training import ArmTrainer
from .cache import encode_split
from .manifest import build_manifest, canonical, fingerprint, new_run, summarize_calibration_diagnostics, write
from .registry import resolve_arms, resolve_octosense_arms


def execute(cfg, seed, backbone, loaders, emit, *, calibration_out: dict | None = None):
    """Shared local-fixture and CUDA execution path; only the CUDA wrapper creates real run artifacts."""
    n, m, _ = resolve_stage_budget(cfg)
    trainers = [ArmTrainer(cfg, backbone, arm, seed) for arm in resolve_arms(cfg)[1:]]
    splits, heldout, scorer_masks = {}, {}, {}
    for stage, (modality, loader) in enumerate(zip(("depth", "thermal"), loaders, strict=True), 1):
        source = cfg["datasets"][f"stage{stage}_{modality}"]["hf_id"]
        raw_train, raw_test = loader(source, n, m, seed, config=cfg["data"])
        if (len(raw_train), len(raw_test)) != (n, m):
            raise ValueError("Unexpected split size")
        raw_train = sorted(raw_train, key=lambda r: str(r["sample_id"]))
        raw_test = sorted(raw_test, key=lambda r: str(r["sample_id"]))
        splits[modality] = check_splits(
            raw_train,
            raw_test,
            require_groups=cfg["eval"]["require_verified_groups"],
            max_keyword_overlap=cfg["data"]["max_keyword_overlap"] if modality == "thermal" else None,
        )
        rel_cfg = cfg["method"]["log_reliability"]
        batch = encode_split(
            raw_train, backbone, cfg["corruption"], seed=seed, stage=stage, split="train", rel_cfg=rel_cfg
        )
        heldout[stage], scorer_masks[stage] = encode_split(
            raw_test,
            backbone,
            cfg["corruption"],
            seed=seed,
            stage=stage,
            split="test",
            return_scorer_masks=True,
            rel_cfg=rel_cfg,
        )
        del raw_train, raw_test
        for item in baseline(backbone, heldout[stage], stage):
            emit(item)
        for trainer in trainers:
            trainer.fit_stage(stage, batch)
            if stage == 1:
                for row in heldout[stage]:
                    for regime in PAIR_REGIMES:
                        emit(pair(trainer, row, stage, regime, before=True))
        del batch
    for trainer in trainers:
        for item in after_training(trainer, heldout[1], heldout[2], seed, scorer_masks=scorer_masks):
            emit(item)
    if calibration_out is not None:
        for trainer in trainers:
            calibration_out[trainer.arm["name"]] = trainer.calibration_reports
    return splits


def execute_octosense(cfg, seed, backbone, split_builder, emit, *, calibration_out: dict | None = None):
    """Execute the 8-arm OctoSense continual + hardware-synchronized same-scene 3-sensor protocol."""
    n, m, _ = resolve_stage_budget(cfg)
    trainers = [ArmTrainer(cfg, backbone, arm, seed) for arm in resolve_octosense_arms(cfg)[1:]]
    bundle = split_builder(
        cfg["octosense_benchmark"]["hf_id"],
        n,
        m,
        seed,
        data_cfg=cfg["data"],
        octo_cfg=cfg["octosense_benchmark"],
    )
    s1_train = sorted(bundle["s1_train"], key=lambda r: str(r["sample_id"]))
    s2_train = sorted(bundle["s2_train"], key=lambda r: str(r["sample_id"]))
    s1_test = sorted(bundle["s1_test"], key=lambda r: str(r["frame_key"]))
    s2_test = sorted(bundle["s2_test"], key=lambda r: str(r["frame_key"]))
    if (len(s1_train), len(s1_test), len(s2_train), len(s2_test)) != (n, m, n, m):
        raise ValueError("Unexpected OctoSense split size")
    if [r["frame_key"] for r in s1_test] != [r["frame_key"] for r in s2_test] or len({r["frame_key"] for r in s1_test}) != m:
        raise ValueError("OctoSense test splits are not 1:1 co-registered on unique synchronized frame_keys")

    octob = cfg["octosense_benchmark"]
    use_ext_calib = octob.get("calibration_pool_mode", "internal_stage_split") == "external_disjoint_train_bags"
    if use_ext_calib:
        n_cfit = int(octob["external_calib_fit_samples"])
        n_ceval = int(octob["external_calib_eval_samples"])
        for req_k in ("s1_calib_fit", "s1_calib_eval", "s2_calib_fit", "s2_calib_eval"):
            if req_k not in bundle:
                raise ValueError(f"Missing required external calibration split {req_k!r} in OctoSense bundle")
        s1_cfit = sorted(bundle["s1_calib_fit"], key=lambda r: str(r["sample_id"]))
        s1_ceval = sorted(bundle["s1_calib_eval"], key=lambda r: str(r["sample_id"]))
        s2_cfit = sorted(bundle["s2_calib_fit"], key=lambda r: str(r["sample_id"]))
        s2_ceval = sorted(bundle["s2_calib_eval"], key=lambda r: str(r["sample_id"]))
        if (len(s1_cfit), len(s1_ceval), len(s2_cfit), len(s2_ceval)) != (n_cfit, n_ceval, n_cfit, n_ceval):
            raise ValueError("Unexpected OctoSense external calibration split sizes")
    else:
        s1_cfit = s1_ceval = s2_cfit = s2_ceval = None

    req_groups = bool(cfg["eval"]["require_verified_groups"])
    max_kw = int(octob["max_distractor_keyword_overlap"])
    max_d_sync = float(octob["max_rgb_lidar_sync_ms"])
    max_t_sync = float(octob["max_ir_rgb_sync_ms"])
    bundle_splits = bundle.get("splits") if isinstance(bundle.get("splits"), dict) else {}
    depth_prov = bundle_splits.get("depth", {}).get("provenance") if isinstance(bundle_splits.get("depth"), dict) else None
    therm_prov = bundle_splits.get("thermal", {}).get("provenance") if isinstance(bundle_splits.get("thermal"), dict) else None
    splits = {
        "depth": check_splits(
            s1_train,
            s1_test,
            require_groups=req_groups,
            max_keyword_overlap=max_kw,
            max_sync_residual_ms=max_d_sync,
            provenance_meta=depth_prov,
            calib_fit=s1_cfit,
            calib_eval=s1_ceval,
        ),
        "thermal": check_splits(
            s2_train,
            s2_test,
            require_groups=req_groups,
            max_keyword_overlap=max_kw,
            max_sync_residual_ms=max_t_sync,
            provenance_meta=therm_prov,
            calib_fit=s2_cfit,
            calib_eval=s2_ceval,
        ),
    }

    rel_cfg = cfg["method"]["log_reliability"]
    heldout, scorer_masks = {}, {}
    stage_inputs = (
        (1, (s1_train, s1_cfit, s1_ceval, s1_test)),
        (2, (s2_train, s2_cfit, s2_ceval, s2_test)),
    )
    for stage, (raw_train, raw_cfit, raw_ceval, raw_test) in stage_inputs:
        batch = encode_split(
            raw_train, backbone, cfg["corruption"], seed=seed, stage=stage, split="train", rel_cfg=rel_cfg
        )
        cfit_batch = (
            encode_split(
                raw_cfit, backbone, cfg["corruption"], seed=seed, stage=stage, split="calib_fit", rel_cfg=rel_cfg
            )
            if raw_cfit is not None
            else None
        )
        ceval_batch = (
            encode_split(
                raw_ceval, backbone, cfg["corruption"], seed=seed, stage=stage, split="calib_eval", rel_cfg=rel_cfg
            )
            if raw_ceval is not None
            else None
        )
        heldout[stage], scorer_masks[stage] = encode_split(
            raw_test,
            backbone,
            cfg["corruption"],
            seed=seed,
            stage=stage,
            split="test",
            return_scorer_masks=True,
            rel_cfg=rel_cfg,
        )
        for item in baseline(backbone, heldout[stage], stage):
            emit(item)
        if stage == 2:
            for item in baseline_sync_3s(backbone, heldout[1], heldout[2]):
                emit(item)
        for trainer in trainers:
            trainer.fit_stage(
                stage,
                batch,
                external_calib_data=cfit_batch,
                external_calib_eval_data=ceval_batch,
            )
            if stage == 1:
                for row in heldout[stage]:
                    for regime in PAIR_REGIMES:
                        emit(pair(trainer, row, stage, regime, before=True))
        del batch, cfit_batch, ceval_batch
    del s1_train, s1_cfit, s1_ceval, s1_test, s2_train, s2_cfit, s2_ceval, s2_test

    for trainer in trainers:
        for item in after_training_octosense(trainer, heldout[1], heldout[2], scorer_masks=scorer_masks):
            emit(item)
    if calibration_out is not None:
        for trainer in trainers:
            calibration_out[trainer.arm["name"]] = trainer.calibration_reports
    return splits


def resolve_revisions(cfg):
    """Resolve once on the authorized CUDA host. Bind every loader to the recorded revision."""
    from huggingface_hub import HfApi
    api = HfApi()
    if "octosense_benchmark" in cfg:
        pinned_rev = str(cfg["octosense_benchmark"]["hf_revision"]).strip()
        resolved_octo_rev = api.dataset_info(cfg["octosense_benchmark"]["hf_id"], revision=pinned_rev).sha
        if resolved_octo_rev != pinned_rev:
            raise RuntimeError(f"OctoSense revision mismatch: resolved {resolved_octo_rev} != pinned {pinned_rev}")
        return {
            "backbone": api.model_info(resolve_backbone_id(cfg)).sha,
            "octosense": resolved_octo_rev,
        }
    return {
        "backbone": api.model_info(resolve_backbone_id(cfg)).sha,
        **{name: api.dataset_info(source["hf_id"]).sha for name, source in cfg["datasets"].items()},
    }


def run_nyu_flir_benchmark(
    cfg,
    seed,
    output_dir: Path,
    require_clean: bool = False,
    *,
    profile: str = DEFAULT_PROFILE,
    ablation_path=None,
):
    from src.backbone import FrozenBackbone
    from src.evaluation.verify import verify_run
    from src.cli import enforce_cuda_runtime_guard

    enforce_cuda_runtime_guard(False)
    if not torch.cuda.is_available():
        raise RuntimeError("2B requires CUDA")
    manifest = build_manifest(cfg, "nyu_flir_2b", seed, profile=profile, ablation_path=ablation_path)
    if require_clean and (not manifest["source"]["commit"] or manifest["source"]["dirty"] is not False):
        raise RuntimeError("Package the run from a clean Git revision (--require-clean).")
    run = new_run(output_dir, prefix="NYU-FLIR-2B")
    print("Run directory", run, flush=True)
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
        if backbone.vlm_id != manifest["backbone_id"] or backbone.aux_mode != manifest["aux_encoder_mode"]:
            raise RuntimeError("Loaded backend does not match the resolved experiment")
        rows = []
        calib_diag = {}
        with (run / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            def emit(item):
                stream.write(canonical(item) + "\n")
                rows.append(item)
            loaders = (partial(build_nyu_vqa_samples, revision=revisions["stage1_depth"]),
                       partial(build_flir_vqa_samples, revision=revisions["stage2_thermal"]))
            splits = execute(cfg, seed, backbone, loaders, emit, calibration_out=calib_diag)
        torch.cuda.synchronize()
        write(run / "splits.json", splits)
        summary = aggregate(rows, splits, cfg, seed, manifest["arms"])
        write(run / "summary.json", summary)
        write(run / "calibration_diagnostics.json", calib_diag)
        manifest.update(status="COMPLETED", completed_utc=datetime.now(timezone.utc).isoformat(),
                        actual_backbone=backbone.vlm_id, actual_aux_mode=backbone.aux_mode,
                        gpu=torch.cuda.get_device_name(), wall_seconds=time.monotonic() - start,
                        peak_vram_bytes=torch.cuda.max_memory_allocated(),
                        calibration_diagnostics_file="calibration_diagnostics.json",
                        calibration_diagnostics_sha256=fingerprint(calib_diag),
                        calibration_summary=summarize_calibration_diagnostics(calib_diag),
                        rows_sha256=fingerprint(rows),
                        splits_sha256=fingerprint(splits), summary_sha256=fingerprint(summary))
        write(run / "manifest.json", manifest)
        verify_run(run, require_clean=require_clean)
        print("Verified diagnostic run", run, "six checks", summary["target_checks"], flush=True)
        return summary
    except BaseException as exc:
        manifest.update(status="INVALID", error_type=type(exc).__name__)
        write(run / "manifest.json", manifest)
        raise


def run_octosense_benchmark(
    cfg,
    seed,
    output_dir: Path,
    require_clean: bool = True,
    *,
    ablation_path=None,
):
    from src.backbone import FrozenBackbone
    from src.evaluation.verify import verify_run
    from src.cli import enforce_cuda_runtime_guard

    enforce_cuda_runtime_guard(False)
    if not torch.cuda.is_available():
        raise RuntimeError("OctoSense requires CUDA")
    manifest = build_manifest(cfg, "octosense_8b", seed, profile=DEFAULT_PROFILE, ablation_path=ablation_path)
    if require_clean and (not manifest["source"]["commit"] or manifest["source"]["dirty"] is not False):
        raise RuntimeError("OctoSense formal benchmark requires a clean Git revision (--require-clean).")
    run = new_run(output_dir, prefix="OCTOSENSE-8B")
    print("Run directory", run, flush=True)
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
        if backbone.vlm_id != manifest["backbone_id"] or backbone.aux_mode != manifest["aux_encoder_mode"]:
            raise RuntimeError("Loaded backend does not match the resolved OctoSense experiment")
        rows = []
        calib_diag = {}
        with (run / "predictions.jsonl").open("x", encoding="utf-8") as stream:
            def emit(item):
                stream.write(canonical(item) + "\n")
                rows.append(item)
            split_builder = partial(build_octosense_splits, revision=revisions["octosense"])
            splits = execute_octosense(cfg, seed, backbone, split_builder, emit, calibration_out=calib_diag)
        torch.cuda.synchronize()
        write(run / "splits.json", splits)
        summary = aggregate_octosense(rows, splits, cfg, seed, manifest["arms"], calibration_diagnostics=calib_diag)
        write(run / "summary.json", summary)
        write(run / "calibration_diagnostics.json", calib_diag)
        manifest.update(
            status="COMPLETED",
            completed_utc=datetime.now(timezone.utc).isoformat(),
            actual_backbone=backbone.vlm_id,
            actual_aux_mode=backbone.aux_mode,
            gpu=torch.cuda.get_device_name(),
            wall_seconds=time.monotonic() - start,
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
            calibration_diagnostics_file="calibration_diagnostics.json",
            calibration_diagnostics_sha256=fingerprint(calib_diag),
            calibration_summary=summarize_calibration_diagnostics(calib_diag),
            rows_sha256=fingerprint(rows),
            splits_sha256=fingerprint(splits),
            summary_sha256=fingerprint(summary),
        )
        write(run / "manifest.json", manifest)
        verify_run(run, require_clean=require_clean)
        print("Verified OctoSense 8-arm synchronized benchmark run", run, "gates", summary["targets_octosense"], flush=True)
        return summary
    except BaseException as exc:
        manifest.update(status="INVALID", error_type=type(exc).__name__)
        write(run / "manifest.json", manifest)
        raise
