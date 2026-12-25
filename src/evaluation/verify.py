"""Offline verification; no downloads, training or cloud connection."""
import argparse
from datetime import datetime
import json
import math
import re
from pathlib import Path

from src.config import (
    DEFAULT_PROFILE,
    ROOT,
    resolve_stage_budget,
)
from src.experiments.manifest import (
    fingerprint,
    provenance,
    summarize_calibration_diagnostics,
    validate_experiment,
)
from src.experiments.registry import PROBE_CONDITIONS
from .scoring import aggregate, aggregate_octosense


def verify_run(run, require_clean: bool = False, *, allow_historical_source: bool = False):
    """Manifest and artifact internal integrity check plus deterministic offline recomputation."""
    run = Path(run)
    def read(name):
        return json.loads((run / name).read_text(encoding="utf-8"))
    manifest = read("manifest.json")
    mode = manifest["mode"]
    src_info = manifest["source"]
    src_format_ok = (
        isinstance(src_info, dict)
        and (src_info.get("commit") is None or bool(re.fullmatch("[0-9a-f]{40}", str(src_info.get("commit")))))
        and type(src_info.get("dirty")) is bool
        and isinstance(src_info.get("source_sha256"), str)
        and bool(re.fullmatch("[0-9a-f]{64}", src_info["source_sha256"]))
    )
    if (manifest["status"] != "COMPLETED" or mode not in ("nyu_flir_2b", "probe_stage2", "octosense_8b")
            or manifest["run_id"] != run.name
            or not src_format_ok
            or (require_clean and (not src_info["commit"] or src_info["dirty"] is not False))
            or not manifest["request_id"]
            or (not allow_historical_source and src_info != provenance())
            or not manifest["gpu"] or type(manifest["peak_vram_bytes"]) is not int
            or manifest["peak_vram_bytes"] <= 0 or type(manifest["wall_seconds"]) not in (int, float)
            or not math.isfinite(manifest["wall_seconds"]) or manifest["wall_seconds"] <= 0):
        raise ValueError("Incomplete or non-experimental run")
    start, finish = (datetime.fromisoformat(manifest[key]) for key in ("timestamp_utc", "completed_utc"))
    if start.tzinfo is None or finish.tzinfo is None or finish < start:
        raise ValueError("Invalid experiment timestamps")
    versions = manifest["environment"]
    packages = ("python", "platform", "numpy", "torch", "transformers", "datasets", "Pillow", "PyYAML",
                "huggingface_hub")
    if mode == "octosense_8b":
        packages = (*packages, "h5py", "hdf5plugin", "av", "opencv-python-headless", "pyarrow")
    if any(not isinstance(versions.get(key), str) or not versions[key].strip() for key in packages):
        raise ValueError("Incomplete experiment environment")
    revisions = manifest["revisions"]
    expected_rev_keys = {"backbone", "octosense"} if mode == "octosense_8b" else {"backbone", "stage1_depth", "stage2_thermal"}
    if set(revisions) != expected_rev_keys or not all(
            re.fullmatch("[0-9a-f]{40}", value) for value in revisions.values()):
        raise ValueError("Missing model or dataset revisions")
    cfg = manifest["effective_config"]
    if mode == "octosense_8b" and revisions["octosense"] != cfg.get("octosense_benchmark", {}).get("hf_revision"):
        raise ValueError("Manifest octosense revision disagrees with effective_config.octosense_benchmark.hf_revision")
    ab_rel = manifest.get("ablation_file")
    ab_path = (ROOT / ab_rel) if ab_rel else None
    prof = manifest.get("profile", DEFAULT_PROFILE)
    if prof == DEFAULT_PROFILE and manifest.get("ablation"):
        if not ab_rel or not manifest.get("ablation_file_sha256"):
            raise ValueError("Unregistered single-factor ablation missing file provenance in manifest")
    expected_exp = validate_experiment(
        cfg,
        manifest["seed"],
        mode=mode,
        profile=prof,
        ablation_path=ab_path,
    )
    for key, expected in expected_exp.items():
        if fingerprint(manifest.get(key)) != fingerprint(expected):
            raise ValueError(f"Unexpected manifest value for {key}")
    if mode in ("nyu_flir_2b", "octosense_8b"):
        cal_sha = manifest.get("calibration_diagnostics_sha256")
        cal_file = manifest.get("calibration_diagnostics_file")
        cal_path = run / "calibration_diagnostics.json"
        if mode == "octosense_8b" or cal_file is not None or cal_path.is_file():
            if cal_file != "calibration_diagnostics.json" or not cal_path.is_file():
                raise ValueError("Missing standalone calibration_diagnostics.json artifact")
            cal_diag = read("calibration_diagnostics.json")
            if "calibration_summary" in manifest:
                if fingerprint(manifest["calibration_summary"]) != fingerprint(summarize_calibration_diagnostics(cal_diag)):
                    raise ValueError("Manifest calibration_summary disagrees with calibration_diagnostics.json")
        else:
            cal_diag = manifest.get("calibration_diagnostics")
        if not isinstance(cal_diag, dict) or not isinstance(cal_sha, str) or cal_sha != fingerprint(cal_diag):
            raise ValueError("Missing or tampered calibration_diagnostics artifact")
        for arm_plan in expected_exp["arms"]:
            a_name = arm_plan["name"]
            if a_name == "B0":
                continue
            arm_rep = cal_diag.get(a_name)
            if not isinstance(arm_rep, dict):
                raise ValueError(f"Missing calibration_diagnostics for arm {a_name}")
            for st in (1, 2):
                st_rep = arm_rep.get(str(st)) if str(st) in arm_rep else arm_rep.get(st)
                if not isinstance(st_rep, dict) or not isinstance(st_rep.get("descriptor_schema"), dict):
                    raise ValueError(f"Missing stage {st} descriptor_schema in calibration_diagnostics for {a_name}")
                schema = st_rep["descriptor_schema"]
                if (
                    schema.get("rgb_token_dim") != arm_plan["rgb_token_descriptor_dim"]
                    or schema.get("aux_token_dim") != arm_plan["aux_token_descriptor_dim"]
                    or schema.get("use_patch_physics_rgb") != arm_plan["use_patch_physics_rgb"]
                    or schema.get("use_patch_physics_aux") != arm_plan["use_patch_physics_aux"]
                ):
                    raise ValueError(f"Tampered descriptor_schema in calibration_diagnostics for {a_name} stage {st}")
                if mode == "octosense_8b":
                    rms_v = st_rep.get("native_rgb_rms")
                    if not isinstance(rms_v, (int, float)) or isinstance(rms_v, bool) or rms_v <= 0:
                        raise ValueError(f"Missing or invalid stage {st} native_rgb_rms for {a_name}")
                    n_train_cfg = int(resolve_stage_budget(cfg)[0])
                    bench_pool_mode = str(cfg["octosense_benchmark"]["calibration_pool_mode"])
                    exp_pool_mode = arm_plan["calibration_pool_mode"]
                    exp_anc_mode = arm_plan["calibration_anchor_mode"]
                    if (
                        st_rep.get("calibration_pool_mode") != exp_pool_mode
                        or st_rep.get("calibration_anchor_mode") != exp_anc_mode
                        or type(st_rep.get("n_adapt")) is not int
                        or type(st_rep.get("n_calib")) is not int
                        or st_rep.get("external_calib_pool_received") is not (
                            bench_pool_mode == "external_disjoint_train_bags"
                        )
                    ):
                        raise ValueError(
                            f" calibration protocol mismatch in calibration_diagnostics for {a_name} stage {st}"
                        )
                    if bench_pool_mode == "external_disjoint_train_bags":
                        if st_rep["n_adapt"] != n_train_cfg:
                            raise ValueError(
                                f"External calibration protocol requires n_adapt={n_train_cfg} for {a_name} stage {st}"
                            )
                        if arm_plan["use_calibration_split"]:
                            if (
                                st_rep["n_calib"] != int(cfg["octosense_benchmark"]["external_calib_fit_samples"])
                                or st_rep.get("n_calib_eval")
                                != int(cfg["octosense_benchmark"]["external_calib_eval_samples"])
                            ):
                                raise ValueError(
                                    f"External calibration split sizes mismatch config for {a_name} stage {st}"
                                )
                        elif st_rep["n_calib"] != n_train_cfg or "n_calib_eval" in st_rep:
                            raise ValueError(
                                f"Uncalibrated baseline {a_name} stage {st} has unexpected calibration counts"
                            )
                    else:
                        if arm_plan["use_calibration_split"]:
                            if (
                                not (0 < st_rep["n_adapt"] < n_train_cfg)
                                or type(st_rep.get("n_calib_eval")) is not int
                                or (st_rep["n_adapt"] + st_rep["n_calib"] + st_rep["n_calib_eval"]) != n_train_cfg
                            ):
                                raise ValueError(
                                    f"Internal calibration split sizes mismatch config for {a_name} stage {st}"
                                )
                        elif st_rep["n_adapt"] != n_train_cfg:
                            raise ValueError(
                                f"Uncalibrated baseline {a_name} stage {st} failed full-budget adaptation check"
                            )
                    exp_ad_mode = arm_plan["adapter_training_mode"]
                    exp_sf_mode = arm_plan["aux_safety_floor_mode"]
                    grad_iso = st_rep.get("adapter_gradient_isolation")
                    if (
                        st_rep.get("adapter_training_mode") != exp_ad_mode
                        or st_rep.get("aux_safety_floor_mode") != exp_sf_mode
                        or not isinstance(grad_iso, dict)
                        or grad_iso.get("adapter_training_mode") != exp_ad_mode
                    ):
                        raise ValueError(
                            f" decoupling/floor protocol mismatch in calibration_diagnostics for {a_name} stage {st}"
                        )
                    if exp_ad_mode == "concordant_detached_shell":
                        concordant_regimes = (
                            "clean_concordant",
                            "dark_low_light_rgb",
                            "whiteout_glare_fog_rgb",
                            "local_glare_rgb",
                        )
                        exp_sh_ep = int(cfg["octosense_benchmark"]["detached_shell_epochs"])
                        act_hist = grad_iso.get("active_regime_histogram")
                        sh_hist = grad_iso.get("shell_regime_histogram")
                        if (
                            grad_iso.get("fault_or_conflict_adapter_micro_steps") != 0
                            or grad_iso.get("shell_stop_grad_verified") is not True
                            or grad_iso.get("trunk_slot_max_abs_drift_during_shell_fit") != 0.0
                            or grad_iso.get("detached_shell_epochs") != exp_sh_ep
                            or int(grad_iso.get("detached_shell_micro_steps", 0)) != st_rep["n_adapt"] * exp_sh_ep
                            or not isinstance(act_hist, dict)
                            or not act_hist
                            or not set(act_hist).issubset(concordant_regimes)
                            or sum(int(v) for v in act_hist.values())
                            != int(grad_iso.get("active_concordant_micro_steps", -1))
                            or not isinstance(sh_hist, dict)
                            or not sh_hist
                            or not set(sh_hist).issubset(concordant_regimes)
                            or sum(int(v) for v in sh_hist.values())
                            != int(grad_iso.get("detached_shell_micro_steps", -1))
                        ):
                            raise ValueError(
                                f" stop-gradient or concordant isolation violated for {a_name} stage {st}"
                            )
                    base_fl = float(cfg["method"]["dormancy"]["aux_safety_floor"])
                    base_anc = float(cfg["method"]["log_reliability"]["calibration"]["clean_anchor"])
                    min_eps_cfg = float(cfg["method"]["log_reliability"]["min_precision_eps"])
                    if exp_sf_mode == "anchor_relative":
                        aux_head_rep = (st_rep.get("heads") or {}).get("aux") or {}
                        eff_c_aux = aux_head_rep.get("effective_clean_anchor")
                        if (
                            st_rep.get("floor_anchor_head") != "aux_scalar"
                            or not isinstance(eff_c_aux, (int, float))
                            or isinstance(eff_c_aux, bool)
                        ):
                            raise ValueError(
                                f"Missing scalar aux effective_clean_anchor for relative floor on {a_name} stage {st}"
                            )
                        exp_fl = min(1.0, max(min_eps_cfg, (base_fl / base_anc) * float(eff_c_aux)))
                    else:
                        exp_fl = base_fl
                    logged_st_fl = st_rep.get("effective_aux_safety_floor")
                    if (
                        not isinstance(logged_st_fl, (int, float))
                        or isinstance(logged_st_fl, bool)
                        or abs(float(logged_st_fl) - exp_fl) > 1e-5
                    ):
                        raise ValueError(
                            f"Stage {st} effective_aux_safety_floor {logged_st_fl!r} != expected {exp_fl:.6f} for {a_name}"
                        )
                    if arm_plan["use_calibration_split"]:
                        n_ce = st_rep.get("n_calib_eval")
                        h_cal = st_rep.get("heldout_calib_eval")
                        if (
                            st_rep.get("three_way_group_disjoint") is not True
                            or type(n_ce) is not int
                            or n_ce < 2
                            or not isinstance(h_cal, dict)
                            or not {"rgb", "aux"}.issubset(h_cal.keys())
                        ):
                            raise ValueError(
                                f"Missing mandatory 3-way out-of-sample heldout_calib_eval for {a_name} stage {st}"
                            )
                        req_cal_keys = ["rgb", "aux"]
                        if arm_plan["rgb_token_descriptor_dim"] > 0:
                            req_cal_keys.append("rgb_token")
                        if arm_plan["aux_token_descriptor_dim"] > 0:
                            req_cal_keys.append("aux_token")
                        for ck in req_cal_keys:
                            c_sub = h_cal.get(ck)
                            r_after = c_sub.get("routed_after") if isinstance(c_sub, dict) else None
                            if (
                                not isinstance(c_sub, dict)
                                or c_sub.get("calibration_scope") != "heldout_group_disjoint_calib_eval"
                                or not isinstance(r_after, dict)
                                or any(
                                    not isinstance(r_after.get(mk), (int, float))
                                    or isinstance(r_after.get(mk), bool)
                                    or not math.isfinite(float(r_after[mk]))
                                    for mk in ("ece", "brier", "nll")
                                )
                            ):
                                raise ValueError(f"Incomplete heldout_calib_eval[{ck}] structure for {a_name} stage {st}")
                        if arm_plan["use_dormancy"]:
                            h_wake = st_rep.get("heldout_wake_eval")
                            wake_keys = (
                                "clean_wake_rate",
                                "degraded_wake_rate",
                                "raw_fault_false_wake_rate",
                                "feat_fault_false_wake_rate",
                                "all_fault_false_wake_rate",
                            )
                            if not isinstance(h_wake, dict) or any(
                                not isinstance(h_wake.get(wk), (int, float))
                                or isinstance(h_wake.get(wk), bool)
                                or not (0.0 <= float(h_wake[wk]) <= 1.0)
                                for wk in wake_keys
                            ):
                                raise ValueError(
                                    f"Missing or malformed out-of-sample heldout_wake_eval for {a_name} stage {st}"
                                )
    if mode == "probe_stage2" and manifest["protocol"].get("probes") != list(PROBE_CONDITIONS):
        raise ValueError("Registered probe conditions do not match PROBE_CONDITIONS")
    if (manifest["actual_backbone"] != manifest["backbone_id"]
            or manifest["actual_aux_mode"] != manifest["aux_encoder_mode"]):
        raise ValueError("Model mismatch")
    splits, stored = read("splits.json"), read("summary.json")
    with (run / "predictions.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    for key, value in (("rows", rows), ("splits", splits), ("summary", stored)):
        if manifest[key + "_sha256"] != fingerprint(value):
            raise ValueError(f"{key} fingerprint mismatch")
    if mode == "octosense_8b":
        for mod_key in ("depth", "thermal"):
            m_split = splits.get(mod_key) if isinstance(splits, dict) else None
            if not isinstance(m_split, dict):
                raise ValueError(f"Missing {mod_key} split manifest in splits.json")
            if m_split.get("official_dataset_verified") is True or m_split.get("provenance") is not None:
                prov = m_split.get("provenance")
                if not isinstance(prov, dict) or prov.get("hf_revision") != revisions["octosense"]:
                    raise ValueError(f"Split provenance hf_revision mismatch against manifest on {mod_key}")
                if (
                    prov.get("parquet_scalar_schema_verified") is not True
                    or not re.fullmatch(r"[0-9a-f]{64}", str(prov.get("metadata_parquet_sha256", "")))
                ):
                    raise ValueError(f"Missing mandatory metadata_parquet_sha256 provenance in {mod_key} split")
    if mode == "probe_stage2":
        from src.experiments.stage2_probe import aggregate_stage2_probe

        summary = aggregate_stage2_probe(rows, splits, cfg, manifest["seed"])
    elif mode == "octosense_8b":
        summary = aggregate_octosense(
            rows,
            splits,
            cfg,
            manifest["seed"],
            manifest["arms"],
            calibration_diagnostics=cal_diag,
        )
        row_floors = summary.get("effective_safety_floors") or {}
        for arm_plan in expected_exp["arms"]:
            a_name = arm_plan["name"]
            if a_name == "B0" or arm_plan["routing_mode"] == "p2f_prune":
                continue
            for st in (1, 2):
                st_rep = cal_diag[a_name].get(str(st)) if str(st) in cal_diag[a_name] else cal_diag[a_name].get(st)
                exp_st_fl = float(st_rep["effective_aux_safety_floor"])
                obs_st_fl = row_floors.get(f"{a_name}:s{st}")
                if obs_st_fl is None or abs(float(obs_st_fl) - exp_st_fl) > 1e-5:
                    raise ValueError(
                        f"Prediction telemetry effective_aux_safety_floor {obs_st_fl!r} != calibrated {exp_st_fl:.6f} on {a_name}:s{st}"
                    )
    else:
        summary = aggregate(rows, splits, cfg, manifest["seed"], manifest["arms"])
    if fingerprint(stored) != fingerprint(summary):
        raise ValueError("Summary or gates disagree with per-example predictions")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Require run manifest provenance to come from a clean commit across src/, configs/, tests/, and scripts/",
    )
    parser.add_argument("--allow-historical-source", action="store_true",
                        help="Verify an archived run directory recorded under an earlier Git commit")
    args = parser.parse_args(argv)
    try:
        result = verify_run(
            args.run,
            require_clean=args.require_clean,
            allow_historical_source=args.allow_historical_source,
        )
    except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError) as error:
        print(f"INVALID · {error}")
        return 1
    if "targets_octosense" in result:
        print(
            f"VERIFIED · {result['observations']} records · PUBLICATION_READY={bool(result.get('publication_ready'))}"
        )
        return 0 if bool(result.get("publication_ready")) else 2
    print(f"VERIFIED · {result['observations']} records")
    if result.get("mode") == "probe_stage2":
        return 0 if result["diagnostics"]["STAGE2_DIAGNOSTIC_PASSED"] else 2
    return 0 if result["target_checks"]["ALL_TARGETS_MET"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
