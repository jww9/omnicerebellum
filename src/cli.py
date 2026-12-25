"""Unified evaluation CLI (`preflight` | `probe_stage2` | `nyu_flir_2b` | `octosense_8b`)."""
import argparse
from pathlib import Path

from src.config import (
    DEFAULT_PROFILE,
    NYU_FLIR_CONFIG,
    OCTOSENSE_CONFIG,
    REGISTERED_PROFILES,
    load_config,
    load_octosense_config,
)
from src.experiments.manifest import build_manifest, new_run, write


def enforce_cuda_runtime_guard(preflight_only: bool) -> None:
    if preflight_only:
        return
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_cuda = False
    if not has_cuda:
        raise RuntimeError(
            "Full VLM training and evaluation require a CUDA GPU (bf16 SDPA). "
            "Use `--mode preflight` on CPU-only machines to validate configurations and splits."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=NYU_FLIR_CONFIG)
    parser.add_argument(
        "--profile",
        choices=sorted(REGISTERED_PROFILES),
        default=DEFAULT_PROFILE,
        help="2B component profile: 2b_default, 2b_asym, 2b_previt, 2b_stream_cal, 2b_sym, or 2b_scalar",
    )
    parser.add_argument("--ablation", type=Path)
    parser.add_argument(
        "--mode",
        choices=["preflight", "probe_stage2", "nyu_flir_2b", "octosense_8b"],
        default="preflight",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path, help="Output root directory for run artifacts.")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Require a clean git working tree across src/, configs/, tests/, and scripts/",
    )
    args = parser.parse_args(argv)

    cfg_resolved = Path(args.config).resolve()
    is_octo_cfg = cfg_resolved == OCTOSENSE_CONFIG.resolve()
    if args.mode == "octosense_8b":
        if not is_octo_cfg:
            parser.error("--mode octosense_8b requires --config configs/octosense_8b.yaml.")
        if args.profile != DEFAULT_PROFILE:
            parser.error("--mode octosense_8b does not accept 2B --profile overrides.")
    elif args.mode in ("probe_stage2", "nyu_flir_2b") and is_octo_cfg:
        parser.error(f"--mode {args.mode} requires --config configs/nyu_flir_2b.yaml.")

    if args.mode == "probe_stage2" and (args.ablation is not None or args.profile != DEFAULT_PROFILE):
        parser.error("--mode probe_stage2 runs the fixed diagnostic protocol without --ablation or --profile.")
    if args.profile != DEFAULT_PROFILE and args.ablation is not None:
        parser.error("--ablation cannot be combined with a non-default --profile.")

    try:
        if is_octo_cfg:
            cfg = load_octosense_config(args.config, args.ablation, strict_paths=True)
        else:
            cfg = load_config(args.config, args.ablation, profile=args.profile, strict_paths=True)
    except ValueError as err:
        parser.error(str(err))

    seed = cfg["project"]["seed"] if args.seed is None else args.seed
    preflight = args.preflight_only or args.mode == "preflight"
    enforce_cuda_runtime_guard(preflight)

    if preflight:
        if args.mode == "probe_stage2":
            plan_mode = "probe_stage2"
            prefix = "STAGE2-PROBE"
        elif args.mode == "octosense_8b" or is_octo_cfg:
            plan_mode = "octosense_8b"
            prefix = "OCTOSENSE-8B"
        else:
            plan_mode = "preflight"
            prefix = "NYU-FLIR-2B"
        manifest = build_manifest(cfg, plan_mode, seed, profile=args.profile, ablation_path=args.ablation)
        manifest["status"] = "PREFLIGHT_ONLY"
        if args.output_dir:
            run = new_run(args.output_dir / "runs", prefix=prefix)
            write(run / "manifest.json", dict(manifest, run_id=run.name))
            print("Saved preflight", run)
        print(
            "PREFLIGHT ONLY",
            manifest["protocol"]["id"],
            "profile",
            args.profile,
            "seed",
            seed,
            "arms",
            [arm["name"] for arm in manifest["arms"]],
            manifest["config_sha256"],
        )
        return 0

    root = args.output_dir / "runs" if args.output_dir else Path(cfg["runtime"]["output_root"])
    if args.mode == "probe_stage2":
        from src.experiments.stage2_probe import run_stage2_probe

        summary = run_stage2_probe(cfg, seed, root, require_clean=args.require_clean)
        return 0 if summary["diagnostics"]["STAGE2_DIAGNOSTIC_PASSED"] else 2

    if args.mode == "octosense_8b":
        from src.experiments.runner import run_octosense_benchmark

        summary = run_octosense_benchmark(cfg, seed, root, require_clean=True, ablation_path=args.ablation)
        return 0 if bool(summary["publication_ready"]) else 2

    from src.experiments.runner import run_nyu_flir_benchmark

    summary = run_nyu_flir_benchmark(
        cfg, seed, root, require_clean=args.require_clean, profile=args.profile, ablation_path=args.ablation
    )
    return 0 if summary["target_checks"]["ALL_TARGETS_MET"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
