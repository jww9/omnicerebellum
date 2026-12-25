"""Exercise the two-stage  path and Stage-2 fast probe offline offline on synthetic fixtures."""
import copy
import importlib.util
import io
from contextlib import redirect_stderr, redirect_stdout
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
    from src.experiments.runner import execute
    from src.experiments.stage2_probe import PROBE_CONDITIONS, aggregate_stage2_probe, execute_stage2_probe
except ImportError:
    torch = None  # type: ignore
    execute = None  # type: ignore
    execute_stage2_probe = None  # type: ignore
    from src.experiments.stage2_probe import PROBE_CONDITIONS, aggregate_stage2_probe  # type: ignore

from src.config import ROOT, load_config, resolve_backbone_id, resolve_stage_budget, validate_config
from src.coordination.reliability import (
    DescriptorStandardizer,
    compute_2d_token_coords_yx,
    extract_2d_token_reliability_descriptors,
    extract_semantic_reliability_descriptor,
)
from src.data import check_splits, build_flir_vqa_samples, build_nyu_vqa_samples
from src.evaluation.scoring import aggregate
from src.evaluation.verify import verify_run
from src.experiments.manifest import build_manifest, canonical, fingerprint, new_run, validate_experiment, write
from src.experiments.registry import protocol, resolve_arms
from src.cli import main
from test_backbone import miniature_qwen
from test_data_isolation import depth, fixture, thermal
from test_training import TinyDecoder


class TinyPipeline(TinyDecoder):
    def extract_vlm_vis_bundle(self, image):
        features = np.asarray(image, dtype=np.float32).reshape(-1, 8)
        # 8x8x3 / 8 = 24 tokens -> exact 2D grid (1, 4, 6)
        grid = (1, 4, 6)
        return dict(
            embeds=torch.from_numpy(features.copy()),
            token_grid_thw=grid,
            token_coords_yx=compute_2d_token_coords_yx(grid),
            summary=features.mean(0),
            desc=extract_semantic_reliability_descriptor(features),
            token_desc=extract_2d_token_reliability_descriptors(features, grid),
            b2_pi=0.5,
        )

    def extract_aux_bundle(self, image):
        result = self.extract_vlm_vis_bundle(image)
        result["aux_patches"] = result.pop("embeds")
        result.pop("b2_pi", None)
        return result


def nyu(source, n, m, seed, *, config):
    with fixture(train=[depth(i, i) for i in range(n)], test=[depth(i + 10, i + 10) for i in range(m)]):
        return build_nyu_vqa_samples("fixture", n, m, seed, config=config)


def flir(source, n, m, seed, *, config):
    with fixture(train=[thermal(i + 20, i % 2) for i in range(n + m)]):
        return build_flir_vqa_samples("fixture", n, m, seed, config=config)


class LightweightProtocolGuardTest(unittest.TestCase):
    """Runs even on lightweight Mac environments without local PyTorch installed."""

    def test_patch_dispatch_and_strict_config(self):
        base = load_config()
        seed = base["project"]["seed"]
        controls = resolve_arms(base)[:-1]
        candidates = set()
        ab_paths = sorted((ROOT / "configs/ablations").glob("*.yaml"))
        self.assertEqual(len(ab_paths), 20)
        for patch_path in ab_paths:
            plan = validate_experiment(load_config(ablation_path=patch_path), seed)
            self.assertEqual(controls, plan["arms"][:-1])
            self.assertEqual(len(plan["ablation"]), 1)
            candidates.add(fingerprint(plan["arms"][-1]))
        self.assertEqual(len(candidates), 20)
        self.assertEqual(protocol("probe_stage2")["probes"], list(PROBE_CONDITIONS))
        self.assertEqual(len(PROBE_CONDITIONS), 13)
        ab_one = ab_paths[0]
        with self.assertRaises(ValueError):
            validate_experiment(load_config(ablation_path=ab_one), seed, mode="probe_stage2")
        with TemporaryDirectory() as folder:
            path = ROOT / folder / "patch.yaml"
            for body in ("training: {adapter_lr: 0.1}", "method: {other: false}",
                         "method: {dormancy: {enabled: true}}",
                         "method: {dormancy: {enabled: false, enabled: true}}",
                         "method: {dormancy: {enabled: false}, ortho_graft: {enabled: false}}"):
                path.write_text(body)
                with self.assertRaises(ValueError):
                    load_config(ablation_path=path)
            valid_patch = (ROOT / "configs/ablations/ablation_plain_slot.yaml").read_text(encoding="utf-8")
            path.write_text(valid_patch, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(ablation_path=path, strict_paths=True)
            ext_cfg = ROOT / folder / "global_copy.yaml"
            ext_cfg.write_text((ROOT / "configs/nyu_flir_2b.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(config_path=ext_cfg, strict_paths=True)

        # Orthogonal  profile disables all 4 spatial-2D/token features simultaneously
        scalar_cfg = load_config(profile="2b_scalar", strict_paths=True)
        scalar_m1 = resolve_arms(scalar_cfg)[-1]
        self.assertFalse(scalar_m1["spatial_pool_2d"])
        self.assertFalse(scalar_m1["token_spatial_reliability"])
        self.assertFalse(scalar_m1["weighted_shell_pool"])
        self.assertFalse(scalar_m1["gate_deepstack_tokenwise"])
        self.assertEqual(scalar_m1["wake_rule"], "fault_safe_utility")
        scalar_plan = validate_experiment(scalar_cfg, seed, profile="2b_scalar")
        self.assertEqual(scalar_plan["profile"], "2b_scalar")
        self.assertIsNotNone(scalar_plan["profile_file_sha256"])

        # Verify all 6 configured profiles preserve exact per-modality descriptor schemas
        expected_dims = {
            "2b_scalar": (0, 0),
            "2b_sym": (4, 4),
            "2b_stream_cal": (0, 0),
            "2b_previt": (7, 7),
            "2b_default": (7, 7),
            "2b_asym": (7, 4),
        }
        for prof_name, (exp_r_dim, exp_a_dim) in expected_dims.items():
            p_cfg = load_config(profile=prof_name, strict_paths=True)
            p_m1 = resolve_arms(p_cfg)[-1]
            self.assertEqual(
                (p_m1["rgb_token_descriptor_dim"], p_m1["aux_token_descriptor_dim"]),
                (exp_r_dim, exp_a_dim),
                f"Unexpected descriptor dims for profile {prof_name}",
            )
            validate_experiment(p_cfg, seed, profile=prof_name)
        with self.assertRaises(ValueError):
            load_config(ablation_path=ab_one, profile="2b_scalar", strict_paths=True)
        with self.assertRaises(ValueError):
            validate_experiment(base, 0)
        # Programmatic single-field mutation not matching any registered YAML in configs/ablations/ must fail closed
        unreg_cfg = copy.deepcopy(base)
        unreg_cfg["method"]["log_reliability"]["deepstack_gate_power"] = 0.73
        with self.assertRaisesRegex(ValueError, "Unregistered single-factor"):
            validate_experiment(unreg_cfg, seed)
        # Tampering pinned configured profile SHA-256 registry must fail closed
        with patch.dict("src.config.PROFILE_EXPECTED_SHA256", {"2b_asym": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_config(profile="2b_asym", strict_paths=True)

    def test_octosense_config_parity_with_2b_asym_base(self):
        from src.config import OCTOSENSE_CONFIG, load_octosense_config, read_yaml, verify_octosense_parity_with_2b_asym

        octo_raw = read_yaml(OCTOSENSE_CONFIG)
        verify_octosense_parity_with_2b_asym(octo_raw)
        self.assertEqual(
            octo_raw["data"]["max_keyword_overlap"],
            octo_raw["octosense_benchmark"]["max_distractor_keyword_overlap"],
        )

        # Unwhitelisted shared hyperparameter drift between nyu_flir_2b.yaml+2b_asym and octosense_8b.yaml fails closed
        drifted = copy.deepcopy(octo_raw)
        drifted["training"]["adapter_lr"] = 9.99e-4
        with self.assertRaisesRegex(ValueError, "drifted from 2b_asym"):
            verify_octosense_parity_with_2b_asym(drifted)

        octo_loaded = load_octosense_config()
        self.assertIn("min_bag_duration_sec", octo_loaded["octosense_benchmark"])
        self.assertIn("max_ir_rgb_sync_ms", octo_loaded["octosense_benchmark"])
        self.assertIn("max_rgb_lidar_sync_ms", octo_loaded["octosense_benchmark"])

    def test_preflight_modes_and_uneven_flir_group_partition(self):
        from pathlib import Path

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(0, main([]))
            self.assertEqual(0, main(["--mode", "probe_stage2", "--preflight-only", "--output-dir", folder]))
            self.assertEqual(0, main(["--mode", "nyu_flir_2b", "--preflight-only", "--output-dir", folder]))
            self.assertEqual(
                0,
                main(["--config", str(ROOT / "configs/octosense_8b.yaml"), "--mode", "octosense_8b", "--preflight-only", "--output-dir", folder]),
            )
            paths = sorted((Path(folder) / "runs").iterdir())
            self.assertEqual(len(paths), 3)
            self.assertTrue(any(p.name.startswith("STAGE2-PROBE-") for p in paths))
            self.assertTrue(any(p.name.startswith("NYU-FLIR-2B-") for p in paths))
            self.assertTrue(any(p.name.startswith("OCTOSENSE-8B-") for p in paths))
            # --mode octosense_8b without --config configs/octosense_8b.yaml must still fail closed
            with self.assertRaises(SystemExit):
                main(["--mode", "octosense_8b", "--preflight-only"])
            with self.assertRaises(SystemExit):
                main(["--mode", "probe_stage2", "--ablation", str(ROOT / "configs/ablations/ablation_plain_slot.yaml"), "--preflight-only"])

        cfg = load_config()
        cfg["data"]["image_size"] = [8, 8]
        uneven_rows = [thermal(i, 0 if i < 6 else 1) for i in range(11)]
        with fixture(train=uneven_rows):
            tr, te = build_flir_vqa_samples("fixture", 4, 4, 42, config=cfg["data"])
        self.assertEqual((len(tr), len(te)), (4, 4))
        self.assertTrue({x["group_id"] for x in tr}.isdisjoint({x["group_id"] for x in te}))
        manifest = check_splits(tr, te, require_groups=True)
        self.assertTrue(manifest["group_verified"])

    def test_unseen_third_stream_feature_has_no_random_effect(self):
        z = DescriptorStandardizer.fit(np.array([[1, 0], [2, 0]], dtype=np.float32), min_std=0.01)
        self.assertEqual(0, z.transform(np.array([3, 1]))[-1])

    def test_main_tier_budget_resolution_and_tier_guard(self):
        cfg = load_config()
        self.assertEqual(resolve_backbone_id(cfg), cfg["backbone"]["smoke_model_id"])
        self.assertEqual(resolve_stage_budget(cfg), (160, 64, 2))
        main_cfg = copy.deepcopy(cfg)
        main_cfg["backbone"]["active_tier"] = "main"
        with self.assertRaises(ValueError):
            validate_config(main_cfg)
        for bad_group_min in (1, 128, 16.0):
            bad_cal_cfg = copy.deepcopy(cfg)
            bad_cal_cfg["method"]["log_reliability"]["calibration"]["min_mandatory_group_disjoint_samples"] = bad_group_min
            with self.assertRaises(ValueError):
                validate_config(bad_cal_cfg)
        validate_config(main_cfg, allow_main_tier=True)
        self.assertEqual(resolve_backbone_id(main_cfg), cfg["backbone"]["main_model_id"])
        self.assertEqual(resolve_stage_budget(main_cfg), (12000, 256, 2))

        for rel_path in ("src/training/trainer.py", "src/experiments/stage2_probe.py"):
            src = (ROOT / rel_path).read_text(encoding="utf-8")
            for banned in ("0.18", "0.82", "0.85"):
                self.assertNotIn(banned, src, f"Magic literal {banned} found in {rel_path}")


@unittest.skipIf(torch is None, "PyTorch optional on lightweight Mac host")
class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = cls.cfg = load_config()
        cls.seed = cfg["project"]["seed"]
        cfg["data"]["image_size"] = [8, 8]
        cfg["training"].update(smoke_train_samples_per_stage=4, smoke_eval_samples_per_split=4,
                               smoke_epochs_per_stage=1, reliability_steps=2)
        cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        cls.arms = resolve_arms(cfg)
        cls.rows = []
        cls.calib_diag = {}
        cls.splits = execute(cfg, cls.seed, TinyPipeline(), (nyu, flir), cls.rows.append, calibration_out=cls.calib_diag)
        cls.summary = aggregate(cls.rows, cls.splits, cfg, cls.seed, cls.arms)

    def test_complete_six_arm_diagnostic(self):
        # 4 test samples:
        # B0: 2 stages * 4 regimes * 4 = 32
        # 5 arms * (S1 before: 6*4=24 + S1 after: (6+2)*4=32 + S2 after: (6+3*3+2)*4=68 + 3S/alert: 4*4=16) = 5 * 140 = 700 -> total 732
        self.assertEqual(732, len(self.rows))
        self.assertEqual(self.summary["observations"], len(self.rows))
        self.assertEqual(set(self.summary["results"]), {"B0", "B1", "B2", "B3", "B4", "M1"})
        self.assertFalse(self.summary["publication_ready"])
        self.assertTrue(self.summary["group_verified"])
        m1 = self.summary["results"]["M1"]
        self.assertEqual(m1["s1_signed_loss"], 0)
        self.assertEqual(m1["s1_clean_forgetting"], 0)
        self.assertEqual(m1["s1_forgetting"], 0)
        self.assertEqual(self.summary["results"]["B3"]["clean_aux_token_reduction"], 0)
        for key in (
            "fixed_budget_swap_drop",
            "fixed_budget_swap_drop_all_glare",
            "spatial_token_perm_drop",
            "false_wake_rate_raw_fault",
            "false_wake_rate_feat_fault",
            "false_wake_rate_all_fault",
            "missed_wake_rate_degraded",
            "missed_wake_rate_local_glare",
            "clean_wake_rate",
            "mean_aux_tokens_clean",
            "local_glare_overall",
            "raw_fault_overall",
            "feat_fault_overall",
            "token_reliability_auroc",
            "token_reliability_auprc",
            "rgb_intrinsic_token_auroc",
            "rgb_intrinsic_token_auprc",
            "aux_fault_token_auroc",
            "aux_fault_token_auprc",
            "max_diagnostic_causality_drop",
        ):
            self.assertIn(key, m1, f"Missing / summary metric: {key}")
        self.assertTrue(self.summary["method_variant"].startswith("LogRel:"))
        self.assertEqual(len(self.summary["target_checks"]), 7)
        self.assertEqual(len(self.summary["targets_spatial"]), 7)
        self.assertTrue(self.summary["targets_spatial"]["spatial_token_active"])

    def test_stage2_probe_end_to_end_execution_and_recompute(self):
        probe_rows = []
        probe_splits = execute_stage2_probe(self.cfg, self.seed, TinyPipeline(), flir, probe_rows.append)
        probe_summary = aggregate_stage2_probe(probe_rows, probe_splits, self.cfg, self.seed)
        self.assertEqual(probe_summary["observations"], len(PROBE_CONDITIONS) * 4)
        self.assertIn("STAGE2_DIAGNOSTIC_PASSED", probe_summary["diagnostics"])
        self.assertIn("A5_minus_T1_degraded_gain", probe_summary["paired_deltas"])

        for target_probe, bad_patch in (
            ("T0_Text_Only", dict(tokens=4)),
            ("T0_Text_Only", dict(peer_id="unexpected")),
            ("T1_RGB_Dark", dict(logits=[0.1, 0.2, 0.3, float("nan")])),
            ("T3_Native_Thermal_Mismatch", dict(peer_id="wrong_peer")),
            ("A3_Aux_Trained", dict(tokens=2)),
            ("A4_Fused_EqualWeight_Dark", dict(weights=[0.5, 0.5])),
            ("A5_Fused_LogRelBias_Glare", dict(weights=[1.5, 0.5])),
        ):
            corrupted = copy.deepcopy(probe_rows)
            next(r for r in corrupted if r["probe"] == target_probe).update(bad_patch)
            with self.assertRaises(ValueError):
                aggregate_stage2_probe(corrupted, probe_splits, self.cfg, self.seed)

        with TemporaryDirectory() as folder, patch("src.experiments.manifest.read_yaml", return_value=self.cfg):
            run = new_run(folder, prefix="STAGE2-PROBE")
            m = build_manifest(self.cfg, "probe_stage2", self.seed)
            m["source"].update(commit="a" * 40, dirty=False)
            with patch("src.evaluation.verify.provenance", return_value=copy.deepcopy(m["source"])):
                m["environment"] = {k: v or "fixture" for k, v in m["environment"].items()}
                m.update(
                    completed_utc=m["timestamp_utc"],
                    request_id=run.name,
                    revisions=dict.fromkeys(["backbone", "stage1_depth", "stage2_thermal"], "b" * 40),
                    status="COMPLETED",
                    run_id=run.name,
                    actual_backbone=m["backbone_id"],
                    actual_aux_mode=m["aux_encoder_mode"],
                    gpu="fixture",
                    peak_vram_bytes=1,
                    wall_seconds=1.0,
                    rows_sha256=fingerprint(probe_rows),
                    splits_sha256=fingerprint(probe_splits),
                    summary_sha256=fingerprint(probe_summary),
                )
                write(run / "manifest.json", m)
                write(run / "splits.json", probe_splits)
                write(run / "summary.json", probe_summary)
                (run / "predictions.jsonl").write_text("".join(canonical(r) + "\n" for r in probe_rows))
                self.assertEqual(verify_run(run, require_clean=True), probe_summary)

        base_acc = probe_summary["accuracies"]
        base_del = probe_summary["paired_deltas"]
        passing_cfg = copy.deepcopy(self.cfg)
        passing_cfg["probe_gates_s2"] = {
            "max_text_only_acc": base_acc["T0_Text_Only"] + 0.05,
            "min_native_thermal_gain_over_text": base_del["T2_minus_T0_text_gain"] - 0.05,
            "min_native_thermal_gain_over_mismatch": base_del["T2_minus_T3_mismatch_gain"] - 0.05,
            "min_trained_aux_vs_native_gap": base_del["A3_minus_T2_trained_interface_gap"] - 0.05,
            "min_trained_aux_gain_over_mismatch": base_del["A3_minus_A3_mismatch_gain"] - 0.05,
            "min_logrel_gain_over_degraded_rgb": base_del["A5_minus_T1_degraded_gain"] - 0.05,
        }
        all_pass = aggregate_stage2_probe(probe_rows, probe_splits, passing_cfg, self.seed)["diagnostics"]
        self.assertTrue(all_pass["STAGE2_DIAGNOSTIC_PASSED"])
        for gate_key, stricter_val, diag_key in (
            ("max_text_only_acc", base_acc["T0_Text_Only"] - 0.05, "D01_no_severe_text_shortcut"),
            ("min_native_thermal_gain_over_text", base_del["T2_minus_T0_text_gain"] + 0.05, "D02_native_thermal_informative"),
            ("min_native_thermal_gain_over_mismatch", base_del["T2_minus_T3_mismatch_gain"] + 0.05, "D02_native_thermal_informative"),
            ("min_trained_aux_vs_native_gap", base_del["A3_minus_T2_trained_interface_gap"] + 0.05, "D03a_aux_interface_preserves_signal"),
            ("min_trained_aux_gain_over_mismatch", base_del["A3_minus_A3_mismatch_gain"] + 0.05, "D03a_aux_interface_preserves_signal"),
            ("min_logrel_gain_over_degraded_rgb", base_del["A5_minus_T1_degraded_gain"] + 0.05, "D03b_logrel_fusion_beats_degraded_rgb"),
        ):
            failing_cfg = copy.deepcopy(passing_cfg)
            failing_cfg["probe_gates_s2"][gate_key] = stricter_val
            verdict = aggregate_stage2_probe(probe_rows, probe_splits, failing_cfg, self.seed)["diagnostics"]
            self.assertFalse(verdict[diag_key], f"{gate_key} did not flip {diag_key}")
            self.assertFalse(verdict["STAGE2_DIAGNOSTIC_PASSED"])

    def test_full_encode_and_train_pipeline_loader_order_invariance(self):
        from src.experiments.cache import encode_split

        raw_tr, _ = nyu("fixture", 4, 4, self.seed, config=self.cfg["data"])
        enc_forward = encode_split(raw_tr, TinyPipeline(), self.cfg["corruption"], seed=self.seed, stage=1, split="train")
        enc_reverse = encode_split(list(reversed(raw_tr)), TinyPipeline(), self.cfg["corruption"], seed=self.seed, stage=1, split="train")
        by_id_fwd = {r["sample_id"]: r for r in enc_forward}
        by_id_rev = {r["sample_id"]: r for r in enc_reverse}
        for sid in by_id_fwd:
            for key in ("rgb_clean", "rgb_dark", "rgb_glare", "rgb_local_glare"):
                torch.testing.assert_close(by_id_fwd[sid][key]["embeds"], by_id_rev[sid][key]["embeds"])
            for akey in ("aux_raw_fault", "aux_fault"):
                torch.testing.assert_close(by_id_fwd[sid][akey]["aux_patches"], by_id_rev[sid][akey]["aux_patches"])

        def reversed_flir(source, n, m, seed, *, config):
            tr, te = flir(source, n, m, seed, config=config)
            return list(reversed(tr)), list(reversed(te))

        def reversed_nyu(source, n, m, seed, *, config):
            tr, te = nyu(source, n, m, seed, config=config)
            return list(reversed(tr)), list(reversed(te))

        rows_a, rows_b = [], []
        sp_a = execute_stage2_probe(self.cfg, self.seed, TinyPipeline(), flir, rows_a.append)
        sp_b = execute_stage2_probe(self.cfg, self.seed, TinyPipeline(), reversed_flir, rows_b.append)
        self.assertEqual(sp_a, sp_b)
        self.assertEqual(rows_a, rows_b)

        rev_rows = []
        rev_splits = execute(self.cfg, self.seed, TinyPipeline(), (reversed_nyu, reversed_flir), rev_rows.append)
        self.assertEqual(rev_splits, self.splits)
        self.assertEqual(rev_rows, self.rows)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Optional offline Transformers smoke")
    def test_six_arms_with_miniature_qwen_and_frozen_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            backbone = miniature_qwen()
            rows = []
            splits = execute(self.cfg, self.seed, backbone, (nyu, flir), rows.append)
        self.assertEqual(splits, self.splits)
        self.assertEqual(aggregate(rows, splits, self.cfg, self.seed, self.arms)["observations"], 732)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in backbone.vlm.parameters()))

    def test_reproducible_paired_inputs_and_predictions(self):
        rows = []
        splits = execute(self.cfg, self.seed, TinyPipeline(), (nyu, flir), rows.append)
        self.assertEqual(self.splits, splits)
        self.assertEqual(self.rows, rows)

    def test_aggregation_rejects_missing_duplicate_corrupt_and_unpaired_rows(self):
        def check(rows):
            with self.assertRaises(ValueError):
                aggregate(rows, self.splits, self.cfg, self.seed, self.arms)
        check(self.rows[:-1])
        check(self.rows + self.rows[:1])
        for probe, update in (
            ("s2_dark", dict(logits=[1, 1, 1, float("nan")])),
            ("s2_clean", dict(answer=9)),
            ("s2_dark_fixed", dict(tokens=2)),
            ("s2_glare_swap", dict(weights=[0, 0])),
            ("s2_dark_fixed", dict(weights=[0, 0])),
            ("s2_local_glare_tokfixed", dict(weights=[0, 0])),
            ("s2_local_glare_tokperm", dict(weights=[0, 0])),
            ("s1_raw_fault", dict(wake_reason="forged_reason")),
            ("s1_raw_fault", dict(wake_rule="legacy_or")),
            ("s1_clean", dict(a_aux_gated=0.01)),
            ("s1_clean", dict(p_rgb_intrinsic=1.2)),
            ("s1_clean", dict(utility_score=9.99)),
            ("s1_clean", dict(p_aux_safe=0.999999)),
            ("alert_mismatch", dict(peer_id="wrong")),
        ):
            rows = copy.deepcopy(self.rows)
            next(r for r in rows if r["arm"] == "M1" and r["probe"] == probe).update(update)
            check(rows)

    def test_recompute_router_and_constant_scores(self):
        for arm, field in (("M1", "tokens"), ("M1", "wake_threshold"), ("M1", "surprise"), ("B3", "weights")):
            rows = copy.deepcopy(self.rows)
            row = next(r for r in rows if r["arm"] == arm and r["probe"] == "s1_clean")
            if field == "tokens":
                row[field] = 2 if row[field] == 4 else 4
                row["selected_tokens"] = row[field]
            elif field == "weights":
                row[field] = [0.3, 0.7]
            else:
                row[field] = float(row[field]) + 0.05
            with self.assertRaises(ValueError):
                aggregate(rows, self.splits, self.cfg, self.seed, self.arms)

    def test_verify_full_serialization_and_recompute(self):
        with self.assertRaises(ValueError):
            validate_experiment(self.cfg, self.seed)
        with TemporaryDirectory() as folder, patch("src.experiments.manifest.read_yaml", return_value=self.cfg):
            run = new_run(folder)
            m = build_manifest(self.cfg, "nyu_flir_2b", self.seed)
            m["source"].update(commit="a" * 40, dirty=False)
            local = patch("src.evaluation.verify.provenance", return_value=copy.deepcopy(m["source"]))
            local.start()
            self.addCleanup(local.stop)
            m["environment"] = {key: version or "fixture" for key, version in m["environment"].items()}
            m.update(completed_utc=m["timestamp_utc"], request_id=run.name,
                     revisions=dict.fromkeys(["backbone", "stage1_depth", "stage2_thermal"], "b" * 40))
            m.update(status="COMPLETED", run_id=run.name, actual_backbone=m["backbone_id"],
                     actual_aux_mode=m["aux_encoder_mode"], gpu="fixture", peak_vram_bytes=1, wall_seconds=1,
                     calibration_diagnostics_file="calibration_diagnostics.json",
                     calibration_diagnostics_sha256=fingerprint(self.calib_diag),
                     rows_sha256=fingerprint(self.rows), splits_sha256=fingerprint(self.splits),
                     summary_sha256=fingerprint(self.summary))
            write(run / "manifest.json", m)
            write(run / "splits.json", self.splits)
            write(run / "summary.json", self.summary)
            write(run / "calibration_diagnostics.json", self.calib_diag)
            data = run / "predictions.jsonl"
            data.write_text("".join(canonical(r) + "\n" for r in self.rows))
            self.assertEqual(verify_run(run), self.summary)
            tampered_cal = copy.deepcopy(self.calib_diag)
            tampered_cal["M1"][2]["descriptor_schema"]["aux_token_dim"] = 4
            for update in (dict(status="RUNNING"), dict(mode="preflight"), dict(actual_backbone="8B"),
                           dict(source={**m["source"], "source_sha256": "x"}), dict(rows_sha256="wrong"),
                           dict(source={**m["source"], "commit": "c" * 40}), dict(environment={}),
                           dict(revisions={}), dict(completed_utc="incorrect"),
                           dict(calibration_diagnostics_sha256="wrong")):
                write(run / "manifest.json", {**m, **update})
                with self.assertRaises(ValueError):
                    verify_run(run)
            write(run / "calibration_diagnostics.json", tampered_cal)
            write(run / "manifest.json", {**m, "calibration_diagnostics_sha256": fingerprint(tampered_cal)})
            with self.assertRaises(ValueError):
                verify_run(run)

    def test_spatial_telemetry_tokperm_invariance_and_scalar_skip(self):
        # 1. aggregate() must reject caller-supplied arm plans that disagree with resolve_arms(cfg)
        tampered_arms = copy.deepcopy(self.arms)
        tampered_arms[-1]["wake_rule"] = "legacy_or"
        with self.assertRaises(ValueError):
            aggregate(self.rows, self.splits, self.cfg, self.seed, tampered_arms)

        # 2. Missing any  spatial/fault telemetry field must fail closed (no silent skip)
        for target_probe, missing_key in (
            ("s1_local_glare", "glare_token_mask"),
            ("s1_local_glare", "modality_attn_mass"),
            ("s1_local_glare", "rgb_token_attn_mass"),
            ("s1_local_glare", "rgb_token_pi"),
            ("s1_local_glare", "rgb_token_pi_intrinsic"),
            ("s1_local_glare_tokfixed", "rgb_token_pi_intrinsic"),
            ("s2_local_glare_tokfixed", "rgb_token_pi"),
            ("s2_local_glare_tokfixed", "rgb_token_pi_intrinsic"),
            ("s2_local_glare_tokperm", "rgb_token_pi"),
            ("s2_local_glare_tokperm", "rgb_token_perm_order"),
            ("s1_raw_fault", "raw_fault_token_mask"),
            ("s1_raw_fault", "aux_token_pi"),
            ("s1_clean", "p_rgb_token_q"),
            ("3S-A", "joint_routing"),
            ("3S-B", "joint_routing"),
        ):
            mutated = copy.deepcopy(self.rows)
            victim = next(r for r in mutated if r["arm"] == "M1" and r["probe"] == target_probe)
            victim.pop(missing_key)
            with self.assertRaises(ValueError, msg=f"Silently skipped missing {missing_key} on {target_probe}"):
                aggregate(mutated, self.splits, self.cfg, self.seed)

        # 3. Tampering tokperm permutation order or replacing tokperm vector with unpermuted tokfixed must fail
        mutated_perm = copy.deepcopy(self.rows)
        tf = next(r for r in mutated_perm if r["arm"] == "M1" and r["probe"] == "s2_local_glare_tokfixed")
        tp = next(r for r in mutated_perm if r["arm"] == "M1" and r["probe"] == "s2_local_glare_tokperm")
        tp["rgb_token_perm_order"] = list(range(len(tf["rgb_token_pi"])))
        with self.assertRaises(ValueError):
            aggregate(mutated_perm, self.splits, self.cfg, self.seed)

        if len(set(tf["rgb_token_pi"])) > 1:
            mutated_vec = copy.deepcopy(self.rows)
            tp2 = next(r for r in mutated_vec if r["arm"] == "M1" and r["probe"] == "s2_local_glare_tokperm")
            tp2["rgb_token_pi"] = list(tf["rgb_token_pi"])
            with self.assertRaises(ValueError):
                aggregate(mutated_vec, self.splits, self.cfg, self.seed)

        # 4.  profile explicitly marks spatial-token gates inapplicable and forbids token vectors
        scalar_cfg = load_config(profile="2b_scalar", strict_paths=True)
        scalar_cfg["data"]["image_size"] = [8, 8]
        scalar_cfg["training"].update(
            smoke_train_samples_per_stage=4, smoke_eval_samples_per_split=4,
            smoke_epochs_per_stage=1, reliability_steps=2,
        )
        scalar_cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        scalar_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        scalar_rows = []
        scalar_splits = execute(scalar_cfg, self.seed, TinyPipeline(), (nyu, flir), scalar_rows.append)
        scalar_summary = aggregate(scalar_rows, scalar_splits, scalar_cfg, self.seed)
        self.assertFalse(scalar_summary["targets_spatial"]["spatial_token_active"])
        self.assertFalse(scalar_summary["targets_spatial"]["SP_T2a_local_glare_beats_b2"]["applicable"])
        self.assertIsNone(scalar_summary["targets_spatial"]["SP_T2a_local_glare_beats_b2"]["passed"])
        self.assertFalse(scalar_summary["targets_spatial"]["SP_T2b_spatial_token_perm_drop"]["applicable"])
        self.assertIsNone(scalar_summary["targets_spatial"]["SP_T2b_spatial_token_perm_drop"]["passed"])
        self.assertIsNone(scalar_summary["results"]["M1"]["token_reliability_auroc"])
        self.assertIsNone(scalar_summary["results"]["M1"]["rgb_intrinsic_token_auroc"])
        self.assertIsNone(scalar_summary["results"]["M1"]["aux_fault_token_auroc"])

        spurious = copy.deepcopy(scalar_rows)
        next(r for r in spurious if r["arm"] == "M1" and r["probe"] == "s1_local_glare")["rgb_token_pi"] = [0.5] * 24
        with self.assertRaises(ValueError):
            aggregate(spurious, scalar_splits, scalar_cfg, self.seed)

        # 5. p_aux_safe clamping: scalar weight, per-token aux_routed_token_pi, AND dormant aux_shell_patch_pi must <= p_aux_safe
        exceed_pa = copy.deepcopy(self.rows)
        r_fault = next(r for r in exceed_pa if r["arm"] == "M1" and r["probe"] == "s1_raw_fault")
        q_orig = float(r_fault["p_rgb_token_q"])
        p_eff = min(0.95, q_orig)
        r_fault["p_rgb_intrinsic"] = 0.95
        r_fault["p_rgb_effective"] = p_eff
        r_fault["p_aux_intrinsic"] = 0.90
        r_fault["peer_agreement_aux"] = 0.02
        r_fault["a_aux_gated"] = (1.0 - 0.95) + 0.95 * 0.02
        r_fault["p_aux_safe"] = min(0.90, r_fault["a_aux_gated"])
        r_fault["utility_score"] = r_fault["p_aux_safe"] * ((1.0 - p_eff) + 0.50 * max(0.0, r_fault["surprise"]))
        r_fault["wake_reason"] = "dormant_aux_unsafe"
        r_fault["tokens"] = r_fault["selected_tokens"] = 2
        r_fault["aux_routed_token_pi"] = [r_fault["p_aux_safe"], r_fault["p_aux_safe"]]
        r_fault["aux_shell_patch_pi"] = [r_fault["p_aux_safe"]] * len(r_fault["rgb_token_pi_intrinsic"])
        r_fault["weights"] = [r_fault["weights"][0], 0.85]  # violates scalar pa <= p_aux_safe!
        with self.assertRaises(ValueError):
            aggregate(exceed_pa, self.splits, self.cfg, self.seed)

        exceed_tok_pa = copy.deepcopy(exceed_pa)
        r_tok_fault = next(r for r in exceed_tok_pa if r["arm"] == "M1" and r["probe"] == "s1_raw_fault")
        r_tok_fault["weights"] = [r_tok_fault["weights"][0], r_tok_fault["p_aux_safe"]]  # scalar compliant
        r_tok_fault["aux_routed_token_pi"] = [r_tok_fault["p_aux_safe"], 0.85]  # violates per-token cap!
        with self.assertRaises(ValueError):
            aggregate(exceed_tok_pa, self.splits, self.cfg, self.seed)

        exceed_shell_pa = copy.deepcopy(exceed_pa)
        r_sh_fault = next(r for r in exceed_shell_pa if r["arm"] == "M1" and r["probe"] == "s1_raw_fault")
        r_sh_fault["weights"] = [r_sh_fault["weights"][0], r_sh_fault["p_aux_safe"]]
        r_sh_fault["aux_shell_patch_pi"] = [r_sh_fault["p_aux_safe"]] * (len(r_sh_fault["rgb_token_pi_intrinsic"]) - 1) + [0.85]
        with self.assertRaises(ValueError):
            aggregate(exceed_shell_pa, self.splits, self.cfg, self.seed)

        # 6. Full-regime (clean/dark/glare/local_glare/3S) p_rgb_token_q provenance & 3S per-token cap fail closed
        for q_probe in (
            "s1_clean",
            "s1_dark",
            "s2_glare",
            "s1_local_glare",
            "s1_local_glare_tokfixed",
            "s2_local_glare",
            "s2_local_glare_tokfixed",
        ):
            bad_q = copy.deepcopy(self.rows)
            q_row = next(r for r in bad_q if r["arm"] == "M1" and r["probe"] == q_probe)
            q_row["p_rgb_token_q"] = min(1.0, float(q_row["p_rgb_token_q"]) + 0.15)
            with self.assertRaises(ValueError, msg=f"Failed to reject tampered p_rgb_token_q on {q_probe}"):
                aggregate(bad_q, self.splits, self.cfg, self.seed)

        bad_joint_q = copy.deepcopy(self.rows)
        jq_row = next(r for r in bad_joint_q if r["arm"] == "M1" and r["probe"] == "3S-B")
        jq_row["joint_routing"]["s1"]["q_rgb_stage_own"] = min(
            1.0, float(jq_row["joint_routing"]["s1"]["q_rgb_stage_own"]) + 0.15
        )
        with self.assertRaises(ValueError):
            aggregate(bad_joint_q, self.splits, self.cfg, self.seed)

        bad_joint_reason = copy.deepcopy(self.rows)
        jr_row = next(r for r in bad_joint_reason if r["arm"] == "M1" and r["probe"] == "3S-A")
        jr_row["joint_routing"]["s1"]["wake_reason"] = "forged_joint_reason"
        with self.assertRaises(ValueError):
            aggregate(bad_joint_reason, self.splits, self.cfg, self.seed)

        bad_joint_cap = copy.deepcopy(self.rows)
        jc_row = next(r for r in bad_joint_cap if r["arm"] == "M1" and r["probe"] == "3S-A")
        jq2 = float(jc_row["joint_routing"]["s2"]["p_rgb_token_q"])
        jp_eff = min(0.95, jq2)
        jc_row["joint_routing"]["s2"]["p_rgb_intrinsic"] = 0.95
        jc_row["joint_routing"]["s2"]["p_rgb_effective"] = jp_eff
        jc_row["joint_routing"]["s2"]["p_aux_intrinsic"] = 0.90
        jc_row["joint_routing"]["s2"]["peer_agreement_aux"] = 0.02
        jc_row["joint_routing"]["s2"]["a_aux_gated"] = (1.0 - 0.95) + 0.95 * 0.02
        jc_row["joint_routing"]["s2"]["p_aux_safe"] = min(0.90, jc_row["joint_routing"]["s2"]["a_aux_gated"])
        jc_row["joint_routing"]["s2"]["utility_score"] = jc_row["joint_routing"]["s2"]["p_aux_safe"] * (
            (1.0 - jp_eff) + 0.50 * max(0.0, jc_row["joint_routing"]["s2"]["surprise"])
        )
        jc_row["joint_routing"]["s2"]["wake_reason"] = "dormant_aux_unsafe"
        jc_row["joint_routing"]["s2"]["selected_tokens"] = 2
        jc_row["joint_routing"]["s2"]["aux_shell_patch_pi"] = [
            jc_row["joint_routing"]["s2"]["p_aux_safe"]
        ] * len(jc_row["joint_routing"]["s2"]["rgb_token_pi_intrinsic"])
        jc_row["joint_routing"]["s2"]["aux_routed_token_pi"] = [
            jc_row["joint_routing"]["s2"]["p_aux_safe"],
            0.85,  # violates per-token aux cap on 3S-A!
        ]
        jc_row["tokens"] = int(jc_row["joint_routing"]["s1"]["selected_tokens"]) + 2
        jc_row["weights"] = [
            jc_row["weights"][0],
            jc_row["weights"][1],
            jc_row["joint_routing"]["s2"]["p_aux_safe"],
        ]
        with self.assertRaises(ValueError):
            aggregate(bad_joint_cap, self.splits, self.cfg, self.seed)

        bad_joint_shell_cap = copy.deepcopy(bad_joint_cap)
        jsc_row = next(r for r in bad_joint_shell_cap if r["arm"] == "M1" and r["probe"] == "3S-A")
        jsc_row["joint_routing"]["s2"]["aux_routed_token_pi"] = [
            jsc_row["joint_routing"]["s2"]["p_aux_safe"],
            jsc_row["joint_routing"]["s2"]["p_aux_safe"],
        ]
        jsc_row["joint_routing"]["s2"]["aux_shell_patch_pi"][-1] = 0.85  # violates joint dormant shell cap!
        with self.assertRaises(ValueError):
            aggregate(bad_joint_shell_cap, self.splits, self.cfg, self.seed)

        # 7. Modality-decoupled  (`2b_asym`) end-to-end execution, recomputation, and schema verification
        asym_cfg = load_config(profile="2b_asym", strict_paths=True)
        asym_cfg["data"]["image_size"] = [8, 8]
        asym_cfg["training"].update(
            smoke_train_samples_per_stage=4, smoke_eval_samples_per_split=4,
            smoke_epochs_per_stage=1, reliability_steps=2,
        )
        asym_cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        asym_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        asym_rows = []
        asym_cal_diag = {}
        asym_splits = execute(asym_cfg, self.seed, TinyPipeline(), (nyu, flir), asym_rows.append, calibration_out=asym_cal_diag)
        asym_summary = aggregate(asym_rows, asym_splits, asym_cfg, self.seed)
        self.assertEqual(asym_summary["observations"], 732)
        self.assertIn("phys_rgb=True:phys_aux=False", asym_summary["method_variant"])
        self.assertEqual(asym_cal_diag["M1"][1]["descriptor_schema"]["rgb_token_dim"], 7)
        self.assertEqual(asym_cal_diag["M1"][1]["descriptor_schema"]["aux_token_dim"], 4)
        self.assertEqual(asym_cal_diag["M1"][2]["descriptor_schema"]["rgb_token_dim"], 7)
        self.assertEqual(asym_cal_diag["M1"][2]["descriptor_schema"]["aux_token_dim"], 4)

        bad_pair_dim = copy.deepcopy(asym_rows)
        next(r for r in bad_pair_dim if r["arm"] == "M1" and r["probe"] == "s2_dark")["aux_token_desc_dim"] = 7
        with self.assertRaises(ValueError):
            aggregate(bad_pair_dim, asym_splits, asym_cfg, self.seed)

        bad_joint_dim = copy.deepcopy(asym_rows)
        next(r for r in bad_joint_dim if r["arm"] == "M1" and r["probe"] == "3S-A")["joint_routing"]["s2"]["aux_token_desc_dim"] = 7
        with self.assertRaises(ValueError):
            aggregate(bad_joint_dim, asym_splits, asym_cfg, self.seed)

    def test_ablation_decoupling_and_aggregation_invariants(self):
        import random
        from src.config import OCTOSENSE_CONFIG, load_octosense_config
        from src.experiments.registry import resolve_octosense_arms

        # B-01: ablation_attention_off.yaml decouples ONLY inject_attention without collapsing spatial token heads
        att_off_path = ROOT / "configs/ablations/ablation_attention_off.yaml"
        base_m1 = resolve_arms(load_config())[-1]
        off_m1 = resolve_arms(load_config(ablation_path=att_off_path, strict_paths=True))[-1]
        diff_keys = {k for k in base_m1 if base_m1[k] != off_m1[k]}
        self.assertEqual(diff_keys, {"inject_attention"})
        self.assertTrue(off_m1["token_spatial_reliability"])
        self.assertEqual((off_m1["rgb_token_descriptor_dim"], off_m1["aux_token_descriptor_dim"]), (7, 7))

        octo_base_m1 = resolve_octosense_arms(load_octosense_config())[-1]
        octo_off_m1 = resolve_octosense_arms(load_octosense_config(ablation_path=att_off_path, strict_paths=True))[-1]
        self.assertEqual({k for k in octo_base_m1 if octo_base_m1[k] != octo_off_m1[k]}, {"inject_attention"})
        self.assertEqual((octo_off_m1["rgb_token_descriptor_dim"], octo_off_m1["aux_token_descriptor_dim"]), (7, 4))

        # B-02: Immutable SHA-256 locks on nyu_flir_2b.yaml, octosense_8b.yaml, and all 20 ablations
        with patch("src.config.NYU_FLIR_CONFIG_EXPECTED_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_config(strict_paths=True)
        with patch("src.config.OCTOSENSE_CONFIG_EXPECTED_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_octosense_config(OCTOSENSE_CONFIG, strict_paths=True)
        with patch.dict("src.config.ABLATION_EXPECTED_SHA256", {"ablation_attention_off.yaml": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_config(ablation_path=att_off_path, strict_paths=True)

        # B-03: aux_shell_patch_pi truncated length rejected even if row's aux_patch_count is co-forged
        dormant_candidates = [
            r for r in self.rows if r["arm"] == "M1" and isinstance(r.get("aux_shell_patch_pi"), list)
        ]
        self.assertTrue(len(dormant_candidates) > 0)
        trunc_rows = copy.deepcopy(self.rows)
        victim = next(r for r in trunc_rows if r["arm"] == "M1" and isinstance(r.get("aux_shell_patch_pi"), list))
        victim["aux_shell_patch_pi"] = victim["aux_shell_patch_pi"][:3]
        with self.assertRaises(ValueError):
            aggregate(trunc_rows, self.splits, self.cfg, self.seed, self.arms)
        coforged_rows = copy.deepcopy(trunc_rows)
        co_victim = next(r for r in coforged_rows if r["arm"] == "M1" and len(r.get("aux_shell_patch_pi") or ()) == 3)
        co_victim["aux_patch_count"] = 3
        with self.assertRaises(ValueError):
            aggregate(coforged_rows, self.splits, self.cfg, self.seed, self.arms)

        # B-04: tokperm intrinsic vector length validation & aggregate() exact row-order permutation invariance
        bad_tokperm = copy.deepcopy(self.rows)
        tp_victim = next(r for r in bad_tokperm if r["arm"] == "M1" and r["probe"] == "s2_local_glare_tokperm")
        tp_victim["rgb_token_pi_intrinsic"] = tp_victim["rgb_token_pi_intrinsic"][:-1]
        with self.assertRaises(ValueError):
            aggregate(bad_tokperm, self.splits, self.cfg, self.seed, self.arms)

        ref_canonical = canonical(self.summary)
        for shuf_seed in (7, 99, 2026):
            shuffled = list(self.rows)
            random.Random(shuf_seed).shuffle(shuffled)
            self.assertEqual(canonical(aggregate(shuffled, self.splits, self.cfg, self.seed, self.arms)), ref_canonical)

    def test_octosense_eight_arm_synchronized_3sensor_protocol(self):
        import json
        from pathlib import Path
        import types
        from src.config import OCTOSENSE_ABLATIONS_DIR, load_octosense_config
        from src.data.octosense_trimodal import (
            build_octosense_splits_from_frames,
            compute_left_stereo_rectification,
            extract_octosense_bag_windows_from_handles,
            load_and_verify_octosense_metadata,
        )
        from src.evaluation.scoring import aggregate_octosense
        from src.experiments.manifest import summarize_calibration_diagnostics
        from src.experiments.registry import resolve_octosense_arms
        from src.experiments.runner import execute_octosense

        octo_cfg = load_octosense_config()
        octo_cfg["data"]["image_size"] = [8, 8]
        octo_cfg["training"].update(
            smoke_train_samples_per_stage=4,
            smoke_eval_samples_per_split=4,
            full_train_samples_per_stage=6,
            full_eval_samples_per_split=4,
            full_epochs_per_stage=1,
            reliability_steps=2,
        )
        octo_cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        octo_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        octo_cfg["method"]["log_reliability"]["calibration"].update(
            min_samples=2,
            min_mandatory_group_disjoint_samples=6,
            split_fraction=0.40,
            eval_split_fraction=0.20,
        )
        octo_cfg["octosense_benchmark"].update(
            external_calib_fit_samples=4,
            external_calib_eval_samples=4,
            min_bags_per_train_stage=4,
            min_bags_test_pool=4,
            min_bags_external_calib_split=4,
        )
        octo_cfg["octosense_benchmark"]["p2f_baseline"]["budget_tokens"] = 3

        captions = [
            "parked red sedans line a narrow cobblestone alley beside vintage lampposts",
            "pedestrians cross a wide downtown boulevard beneath overhead railway arches",
            "delivery trucks unload wooden crates outside an industrial warehouse courtyard",
            "cyclists wait beside concrete barriers near a riverside suspension bridge",
            "school buses stop along a leafy suburban avenue bordered by stone walls",
            "construction cones surround an excavator near a glass office plaza",
            "motorcycles park outside a bakery awning across from a tram shelter",
            "shipping containers stack behind a steel fence along the harbor road",
            "taxis queue beside a marble museum staircase under tall palm trees",
            "fire hydrants and benches border a quiet brick university quadrangle",
            "vans pass beneath a concrete overpass next to soundproof highway panels",
            "shoppers walk past floral kiosks along a sunlit limestone promenade",
            "trams glide along steel rails beside an historic clocktower square",
            "cargo vans wait at a tollgate beneath bright highway signboards",
            "joggers pass wooden benches beside an urban canal footbridge",
            "ambulances park outside an emergency entrance under glass canopies",
            "sailboats moor beside granite bollards along a quiet marina quay",
            "tractors stand outside a timber barn beside harvested wheat fields",
            "forklifts stack pallets beneath steel trusses inside a freight terminal",
            "commuters board a ferry beside a glass lighthouse pavilion",
            "bicyclists pass wrought iron gates outside a botanical conservatory",
            "snowplows park beside a cedar chalet beneath pine covered slopes",
            "streetcars turn past a bronze fountain across from a stone cathedral",
            "mail trucks load parcels beside a clockface post office courtyard",
            "tourists gather around an iron gazebo overlooking a botanical pond",
            "boxcars rest along gravel sidings behind a redbrick signal tower",
            "gardeners trim boxwood hedges beside a terraced conservatory walkway",
            "kayakers paddle beneath stone arches along a willow lined canal",
            "patrons sit beneath striped parasols outside a corner bookshop cafe",
            "cranes hoist timber beams beside a brick railway viaduct",
            "skaters circle a granite plaza beneath frosted globe streetlights",
            "ferries dock beside wooden pilings near a brick customs house",
        ]

        K_id = np.array([[8.0, 0.0, 3.5], [0.0, 8.0, 3.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        D_zero = np.zeros(4, dtype=np.float64)
        T_stereo = np.array(
            [[1.0, 0.0, 0.0, 0.12], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        R_rect_8, K_rect_8 = compute_left_stereo_rectification(
            K_id, D_zero, K_id, D_zero, T_stereo, (8, 8), alpha=float(octo_cfg["octosense_benchmark"]["rectify_stereo_alpha"])
        )

        def _mint_verified_prov_for_bags(bag_specs: list[tuple[str, str]]):
            meta_rows = [
                {
                    "bag_id": bid,
                    "platform": "car",
                    "session": f"sess_{i % 2}",
                    "split": sp,
                    "has_seg": True,
                    "is_daytime": True,
                    "duration_s": 55.0,
                    "rgb_cal_id": "cam_cal_official_01",
                    "sensor_dropout": "nan",
                }
                for i, (bid, sp) in enumerate(bag_specs)
            ]

            def _hf_dl(*, repo_id, repo_type, filename, revision, local_dir):
                target = Path(local_dir) / filename
                if filename == "metadata.jsonl":
                    target.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")
                else:
                    target.write_bytes(b"PAR1_PROTOCOL_OFFICIAL_FIXTURE")
                return str(target)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.hf_hub_download = _hf_dl
            fake_pa = types.ModuleType("pyarrow")
            fake_pq = types.ModuleType("pyarrow.parquet")
            fake_pq.read_table = lambda _p, columns=None: types.SimpleNamespace(
                to_pylist=lambda: [dict(r) for r in meta_rows]
            )
            fake_pa.parquet = fake_pq
            with patch.dict("sys.modules", {"huggingface_hub": fake_hf, "pyarrow": fake_pa, "pyarrow.parquet": fake_pq}):
                _, prov_tok = load_and_verify_octosense_metadata(
                    "anthonytec2/OctoSense", str(octo_cfg["octosense_benchmark"]["hf_revision"]), target_platform="car"
                )
            return prov_tok

        def _extract_one_handle_window(
            *,
            bag: str,
            cap_idx: int,
            seed_idx: int,
            need_depth: bool,
            need_thermal: bool,
            data_cfg: dict,
            octo_bench_cfg: dict,
            prov_tok,
        ) -> dict:
            rng = np.random.default_rng(seed_idx)
            rgb_u8 = rng.integers(20, 235, size=(8, 8, 3), dtype=np.uint8)
            ir_u8 = rng.integers(20, 235, size=(8, 8, 3), dtype=np.uint8)
            depth_cm = rng.integers(150, 1800, size=(1, 8, 8), dtype=np.uint16)
            t0 = 10.0 + 0.25 * cap_idx
            emb = np.zeros((1, 32), dtype=np.float32)
            emb[0, cap_idx] = 1.0
            cap_h5 = {
                "captions": np.array([captions[cap_idx].encode("utf-8")]),
                "embeddings": emb,
                "metadata": np.array([(t0,)], dtype=[("timestamp", "<f8")]),
            }
            gt_h5 = {
                "timestamps": np.array([t0, t0 + 0.1], dtype=np.float64),
                "lidar_indices": np.array([0, 1], dtype=np.int64),
                "left_img_indices": np.array([0, 1], dtype=np.int64),
                "raw_res": np.array([8, 8], dtype=np.int32),
                "depth_cm": np.concatenate([depth_cm, depth_cm], axis=0),
                "K_rect": K_rect_8,
                "R3": R_rect_8,
            }
            dat_h5 = {
                "ouster/t": np.array([t0, t0 + 0.1], dtype=np.float64),
                "img/left/t": np.array([t0 + 0.003, t0 + 0.103], dtype=np.float64),
                "img/left/intrinsics": K_id,
                "img/left/dist_coeffs": D_zero,
                "img/left/resolution": np.array([8, 8], dtype=np.int64),
                "img/right/intrinsics": K_id,
                "img/right/dist_coeffs": D_zero,
                "calib/imgl_T_imgr": T_stereo,
                "infrared/t": np.array([t0 + 0.007, t0 + 0.107], dtype=np.float64),
            }
            rows = extract_octosense_bag_windows_from_handles(
                bag_id=bag,
                captions_h5=cap_h5,
                gt_h5=gt_h5,
                data_h5=dat_h5,
                decode_rgb_fn=lambda idxs: ({i: rgb_u8 for i in idxs}, 2),
                decode_ir_fn=lambda idxs: ({i: ir_u8 for i in idxs}, 2),
                need_depth=need_depth,
                need_thermal=need_thermal,
                data_cfg=data_cfg,
                octo_cfg=octo_bench_cfg,
                rgb_cal_id="cam_cal_official_01" if prov_tok is not None else None,
                official_provenance=prov_tok,
            )
            return rows[0]

        def make_synthetic_octosense(*, calibrated: bool, official: bool = False):
            def _loader(source_id, n_tr, n_te, seed, *, data_cfg, octo_cfg):
                use_ext = octo_cfg.get("calibration_pool_mode", "internal_stage_split") == "external_disjoint_train_bags"
                n_cf = int(octo_cfg["external_calib_fit_samples"]) if use_ext else 0
                n_ce = int(octo_cfg["external_calib_eval_samples"]) if use_ext else 0
                bag_plan = [
                    ("s1_tr", int(n_tr), "train", True, False),
                    ("s1_cf", n_cf, "train", True, False),
                    ("s1_ce", n_ce, "train", True, False),
                    ("s2_tr", int(n_tr), "train", False, True),
                    ("s2_cf", n_cf, "train", False, True),
                    ("s2_ce", n_ce, "train", False, True),
                    ("test", int(n_te), "test", True, True),
                ]
                bag_specs = [
                    (f"octo_{tag}_bag_{k:02d}", sp)
                    for tag, cnt, sp, _, _ in bag_plan
                    for k in range(cnt)
                ]
                prov_tok = _mint_verified_prov_for_bags(bag_specs) if (calibrated and official) else None

                pools: dict[str, list[dict]] = {tag: [] for tag, *_ in bag_plan}
                cursor = 0
                for tag, cnt, sp, nd, nt in bag_plan:
                    for k in range(cnt):
                        bag = f"octo_{tag}_bag_{k:02d}"
                        if calibrated:
                            row = _extract_one_handle_window(
                                bag=bag,
                                cap_idx=cursor,
                                seed_idx=500 + cursor,
                                need_depth=nd,
                                need_thermal=nt,
                                data_cfg=data_cfg,
                                octo_bench_cfg=octo_cfg,
                                prov_tok=prov_tok,
                            )
                        else:
                            rng = np.random.default_rng(500 + cursor)
                            row = dict(
                                bag_id=bag,
                                data_source="synthetic_fixture",
                                rgb_cal_id=None,
                                ouster_sync_verified=False,
                                split_pool=sp,
                                frame_key=f"{bag}:f0010",
                                rgb_frame_idx=10,
                                ir_frame_idx=10,
                                rgb_rectified=False,
                                calib_sha256=None,
                                t_rgb_sec=None,
                                t_depth_sec=None,
                                rgb_depth_residual_ms=None,
                                t_ir_sec=None,
                                ir_rgb_residual_ms=None,
                                caption=captions[cursor],
                                embedding=np.eye(32, dtype=np.float32)[cursor],
                                rgb=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                                depth=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                                thermal=rng.uniform(0.1, 0.9, size=(8, 8, 3)).astype(np.float32),
                            )
                        pools[tag].append(row)
                        cursor += 1
                return build_octosense_splits_from_frames(
                    pools["s1_tr"],
                    pools["s2_tr"],
                    pools["test"],
                    n_train=n_tr,
                    n_test=n_te,
                    seed=seed,
                    data_cfg=data_cfg,
                    octo_cfg=octo_cfg,
                    official_provenance=prov_tok,
                    s1_calib_fit_pool=pools["s1_cf"] if use_ext else None,
                    s1_calib_eval_pool=pools["s1_ce"] if use_ext else None,
                    s2_calib_fit_pool=pools["s2_cf"] if use_ext else None,
                    s2_calib_eval_pool=pools["s2_ce"] if use_ext else None,
                )

            return _loader

        octo_arms = resolve_octosense_arms(octo_cfg)
        self.assertEqual([a["name"] for a in octo_arms], ["B0", "B1", "B2", "B3", "B4", "B5_P2F", "M1_stream", "M1"])

        # 1. Calibrated synthetic fixtures (`official=False`) CANNOT claim aligned_same_scene_3sensor or publication_ready
        synth_cal_rows: list[dict] = []
        synth_cal_splits = execute_octosense(
            octo_cfg, self.seed, TinyPipeline(), make_synthetic_octosense(calibrated=True, official=False), synth_cal_rows.append
        )
        synth_cal_summary = aggregate_octosense(synth_cal_rows, synth_cal_splits, octo_cfg, self.seed, octo_arms)
        self.assertTrue(synth_cal_summary["hardware_sync_verified"])
        self.assertFalse(synth_cal_summary["official_dataset_verified"])
        self.assertEqual(synth_cal_summary["three_sensor_evidence"], "calibrated_synthetic_3sensor_fixture")
        self.assertFalse(synth_cal_summary["publication_ready"])

        # 2. Official-provenance calibrated splits unlock aligned_same_scene_3sensor while still binding ALL_OCTOSENSE_TARGETS_MET
        octo_rows = []
        octo_cal = {}
        octo_splits = execute_octosense(
            octo_cfg,
            self.seed,
            TinyPipeline(),
            make_synthetic_octosense(calibrated=True, official=True),
            octo_rows.append,
            calibration_out=octo_cal,
        )
        octo_summary = aggregate_octosense(octo_rows, octo_splits, octo_cfg, self.seed, octo_arms)
        self.assertTrue(octo_summary["group_verified"])
        self.assertTrue(octo_summary["hardware_sync_verified"])
        self.assertTrue(octo_summary["official_dataset_verified"])
        self.assertEqual(
            octo_summary["publication_ready"],
            bool(octo_summary["targets_octosense"]["ALL_OCTOSENSE_TARGETS_MET"]),
        )
        self.assertEqual(octo_summary["three_sensor_evidence"], "aligned_same_scene_3sensor")
        self.assertIn("targets_octosense", octo_summary)
        self.assertEqual(octo_summary["results"]["B5_P2F"]["mean_aux_tokens_clean"], 3.0)
        for arm_name in ("B0", "B1", "B2", "B3", "B4", "B5_P2F", "M1_stream", "M1"):
            self.assertIn("mean_aux_tokens_by_probe", octo_summary["results"][arm_name])
        self.assertIn("sync_3sensor_degraded", octo_summary["results"]["M1"])
        self.assertIn("sync_3sensor_overall", octo_summary["results"]["M1"])

        # Verify swap single-factor causal invariant: _swap preserves RGB intrinsic vector & p_rgb_token_q
        for row_pool, expect_q_float in ((self.rows, True), (octo_rows, False)):
            m1_by_probe_sid = {(r["probe"], r["sample_id"]): r for r in row_pool if r["arm"] == "M1"}
            for base_p, swap_p in (
                ("s2_dark", "s2_dark_swap"),
                ("s2_glare", "s2_glare_swap"),
                ("s2_local_glare", "s2_local_glare_swap"),
                ("s2_local_glare_fixed", "s2_local_glare_fixed_swap"),
            ):
                base_matches = [r for (pr, _), r in m1_by_probe_sid.items() if pr == base_p]
                self.assertGreater(len(base_matches), 0)
                for b_row in base_matches:
                    sw_row = m1_by_probe_sid[(swap_p, b_row["sample_id"])]
                    self.assertEqual(b_row["rgb_token_pi_intrinsic"], sw_row["rgb_token_pi_intrinsic"])
                    if expect_q_float:
                        self.assertIsNotNone(b_row["p_rgb_token_q"])
                        self.assertAlmostEqual(float(b_row["p_rgb_token_q"]), float(sw_row["p_rgb_token_q"]), places=6)
                    else:
                        self.assertIsNone(b_row["p_rgb_token_q"])
                        self.assertIsNone(sw_row["p_rgb_token_q"])

        # Forged p_rgb_token_q on _swap must fail closed both in 2B (`q25`) and  (`q25`)
        forged_2b_swap = copy.deepcopy(self.rows)
        swap_2b_victim = next(r for r in forged_2b_swap if r["arm"] == "M1" and r["probe"] == "s2_local_glare_swap")
        swap_2b_victim["p_rgb_token_q"] = 0.1 if float(swap_2b_victim["p_rgb_token_q"]) >= 0.8 else float(swap_2b_victim["p_rgb_token_q"]) + 0.15
        with self.assertRaises(ValueError):
            aggregate(forged_2b_swap, self.splits, self.cfg, self.seed, self.arms)

        forged_swap_rows = copy.deepcopy(octo_rows)
        swap_victim = next(r for r in forged_swap_rows if r["arm"] == "M1" and r["probe"] == "s2_local_glare_swap")
        swap_victim["p_rgb_token_q"] = 0.25
        with self.assertRaises(ValueError):
            aggregate_octosense(forged_swap_rows, octo_splits, octo_cfg, self.seed, octo_arms)

        with TemporaryDirectory() as folder, patch("src.experiments.manifest.read_yaml", return_value=octo_cfg):
            run = new_run(folder, prefix="OCTOSENSE-8B")
            m = build_manifest(octo_cfg, "octosense_8b", self.seed)
            m["source"].update(commit="d" * 40, dirty=False)
            with patch("src.evaluation.verify.provenance", return_value=copy.deepcopy(m["source"])):
                m["environment"] = {k: v or "fixture" for k, v in m["environment"].items()}
                m.update(
                    completed_utc=m["timestamp_utc"],
                    request_id=run.name,
                    revisions={"backbone": "e" * 40, "octosense": octo_cfg["octosense_benchmark"]["hf_revision"]},
                    status="COMPLETED",
                    run_id=run.name,
                    actual_backbone=m["backbone_id"],
                    actual_aux_mode=m["aux_encoder_mode"],
                    gpu="fixture-48gb",
                    peak_vram_bytes=1,
                    wall_seconds=1.0,
                    calibration_diagnostics_file="calibration_diagnostics.json",
                    calibration_diagnostics_sha256=fingerprint(octo_cal),
                    calibration_summary=summarize_calibration_diagnostics(octo_cal),
                    rows_sha256=fingerprint(octo_rows),
                    splits_sha256=fingerprint(octo_splits),
                    summary_sha256=fingerprint(octo_summary),
                )
                write(run / "manifest.json", m)
                write(run / "splits.json", octo_splits)
                write(run / "summary.json", octo_summary)
                write(run / "calibration_diagnostics.json", octo_cal)
                (run / "predictions.jsonl").write_text("".join(canonical(r) + "\n" for r in octo_rows))
                self.assertEqual(verify_run(run, require_clean=True), octo_summary)

                # Mismatched dataset revision against config/splits provenance MUST fail closed
                write(run / "manifest.json", {**m, "revisions": {"backbone": "e" * 40, "octosense": "f" * 40}})
                with self.assertRaisesRegex(ValueError, "revision"):
                    verify_run(run, require_clean=True)
                bad_rev_splits = copy.deepcopy(octo_splits)
                bad_rev_splits["depth"]["provenance"]["hf_revision"] = "b" * 40
                write(run / "splits.json", bad_rev_splits)
                write(run / "manifest.json", {**m, "splits_sha256": fingerprint(bad_rev_splits)})
                with self.assertRaisesRegex(ValueError, "Split provenance hf_revision mismatch"):
                    verify_run(run, require_clean=True)
                write(run / "splits.json", octo_splits)
                write(run / "manifest.json", m)

                # Tampered  effective_aux_safety_floor or stop-grad isolation MUST fail closed
                bad_floor_cal = copy.deepcopy(octo_cal)
                bad_floor_cal["M1"][1]["effective_aux_safety_floor"] = 0.35
                write(run / "calibration_diagnostics.json", bad_floor_cal)
                write(
                    run / "manifest.json",
                    {
                        **m,
                        "calibration_diagnostics_sha256": fingerprint(bad_floor_cal),
                        "calibration_summary": summarize_calibration_diagnostics(bad_floor_cal),
                    },
                )
                with self.assertRaisesRegex(ValueError, "effective_aux_safety_floor"):
                    verify_run(run, require_clean=True)

                bad_grad_cal = copy.deepcopy(octo_cal)
                bad_grad_cal["M1"][1]["adapter_gradient_isolation"]["fault_or_conflict_adapter_micro_steps"] = 1
                write(run / "calibration_diagnostics.json", bad_grad_cal)
                write(
                    run / "manifest.json",
                    {
                        **m,
                        "calibration_diagnostics_sha256": fingerprint(bad_grad_cal),
                        "calibration_summary": summarize_calibration_diagnostics(bad_grad_cal),
                    },
                )
                with self.assertRaisesRegex(ValueError, "stop-gradient|concordant"):
                    verify_run(run, require_clean=True)
                write(run / "calibration_diagnostics.json", octo_cal)
                write(run / "manifest.json", m)

                # Removing mandatory 3-way heldout_calib_eval from OctoSense calibration_diagnostics.json must fail closed
                no_eval_cal = copy.deepcopy(octo_cal)
                no_eval_cal["M1"][1].pop("heldout_calib_eval")
                write(run / "calibration_diagnostics.json", no_eval_cal)
                write(
                    run / "manifest.json",
                    {
                        **m,
                        "calibration_diagnostics_sha256": fingerprint(no_eval_cal),
                        "calibration_summary": summarize_calibration_diagnostics(no_eval_cal),
                    },
                )
                with self.assertRaisesRegex(ValueError, "heldout_calib_eval"):
                    verify_run(run, require_clean=True)

                # Removing mandatory heldout_wake_eval or native_rgb_rms must also fail closed
                no_wake_cal = copy.deepcopy(octo_cal)
                no_wake_cal["M1"][1].pop("heldout_wake_eval")
                write(run / "calibration_diagnostics.json", no_wake_cal)
                write(
                    run / "manifest.json",
                    {
                        **m,
                        "calibration_diagnostics_sha256": fingerprint(no_wake_cal),
                        "calibration_summary": summarize_calibration_diagnostics(no_wake_cal),
                    },
                )
                with self.assertRaisesRegex(ValueError, "heldout_wake_eval"):
                    verify_run(run, require_clean=True)

                # Tampering  calibration_pool_mode / n_adapt in calibration_diagnostics.json MUST fail closed
                tampered_pool_cal = copy.deepcopy(octo_cal)
                tampered_pool_cal["M1"][1]["calibration_pool_mode"] = "internal_stage_split"
                write(run / "calibration_diagnostics.json", tampered_pool_cal)
                write(
                    run / "manifest.json",
                    {
                        **m,
                        "calibration_diagnostics_sha256": fingerprint(tampered_pool_cal),
                        "calibration_summary": summarize_calibration_diagnostics(tampered_pool_cal),
                    },
                )
                with self.assertRaisesRegex(ValueError, "calibration protocol mismatch"):
                    verify_run(run, require_clean=True)

        # Verify  4-way external calibration counts, equal adaptation budget, & uncalibrated B2/B3 disambiguation
        self.assertEqual(octo_splits["depth"]["counts"], {"train": 6, "calib_fit": 4, "calib_eval": 4, "test": 4})
        self.assertEqual(octo_splits["thermal"]["counts"], {"train": 6, "calib_fit": 4, "calib_eval": 4, "test": 4})
        self.assertEqual(octo_cal["M1"][1]["n_adapt"], 6)
        self.assertEqual(octo_cal["M1"][1]["calibration_pool_mode"], "external_disjoint_train_bags")
        self.assertTrue(octo_cal["M1"][1]["external_calib_pool_received"])
        self.assertEqual(octo_cal["M1"][1]["calibration_anchor_mode"], "self_clean_ref")
        self.assertEqual(
            octo_cal["M1"][1]["heads"]["rgb"]["calibration_scope"],
            "external_bag_disjoint_calib_fit_diagnostic",
        )
        self.assertEqual(octo_cal["B3"][1]["n_adapt"], 6)
        self.assertEqual(octo_cal["B3"][1]["calibration_pool_mode"], "none")
        self.assertTrue(octo_cal["B3"][1]["external_calib_pool_received"])

        # Verify both SHA-256-locked  protocol attribution ablations (`configs/octosense_ablations/`)
        ab_fixed_path = OCTOSENSE_ABLATIONS_DIR / "ablation_fixed_clean_anchor.yaml"
        ab_fixed_cfg = load_octosense_config(ablation_path=ab_fixed_path)
        self.assertEqual(ab_fixed_cfg["octosense_benchmark"]["calibration_anchor_mode"], "fixed_clean_anchor")
        self.assertEqual(ab_fixed_cfg["octosense_benchmark"]["calibration_pool_mode"], "external_disjoint_train_bags")
        m_fixed = build_manifest(ab_fixed_cfg, "octosense_8b", self.seed, ablation_path=ab_fixed_path)
        self.assertEqual(m_fixed["ablation"], {"octosense_benchmark.calibration_anchor_mode": "fixed_clean_anchor"})

        ab_int_path = OCTOSENSE_ABLATIONS_DIR / "ablation_internal_calibration_split.yaml"
        ab_int_cfg = load_octosense_config(ablation_path=ab_int_path)
        self.assertEqual(ab_int_cfg["octosense_benchmark"]["calibration_anchor_mode"], "self_clean_ref")
        self.assertEqual(ab_int_cfg["octosense_benchmark"]["calibration_pool_mode"], "internal_stage_split")
        m_int = build_manifest(ab_int_cfg, "octosense_8b", self.seed, ablation_path=ab_int_path)
        self.assertEqual(m_int["ablation"], {"octosense_benchmark.calibration_pool_mode": "internal_stage_split"})
        ab_int_cfg["data"]["image_size"] = [8, 8]
        ab_int_cfg["training"].update(
            smoke_train_samples_per_stage=4,
            smoke_eval_samples_per_split=4,
            full_train_samples_per_stage=10,
            full_eval_samples_per_split=4,
            full_epochs_per_stage=1,
            reliability_steps=2,
        )
        ab_int_cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        ab_int_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        ab_int_cfg["method"]["log_reliability"]["calibration"].update(
            min_samples=2,
            min_mandatory_group_disjoint_samples=6,
            split_fraction=0.40,
            eval_split_fraction=0.20,
        )
        ab_int_cfg["octosense_benchmark"].update(
            min_bags_per_train_stage=4,
            min_bags_test_pool=4,
            min_bags_external_calib_split=4,
        )
        ab_int_cfg["octosense_benchmark"]["p2f_baseline"]["budget_tokens"] = 3
        int_rows: list[dict] = []
        int_cal: dict = {}
        int_splits = execute_octosense(
            ab_int_cfg,
            self.seed,
            TinyPipeline(),
            make_synthetic_octosense(calibrated=True, official=True),
            int_rows.append,
            calibration_out=int_cal,
        )
        self.assertEqual(int_splits["depth"]["counts"], {"train": 10, "test": 4})
        self.assertEqual(int_cal["M1"][1]["calibration_pool_mode"], "internal_stage_split")
        self.assertEqual(int_cal["M1"][1]["calibration_anchor_mode"], "self_clean_ref")

        # Verify  single-factor protocol attribution ablations (`ablation_legacy_mixed_adapter_training`, `ablation_fixed_safety_floor`)
        for ab_name, exp_delta in (
            ("ablation_legacy_mixed_adapter_training.yaml", {"octosense_benchmark.adapter_training_mode": "legacy_mixed_dream"}),
            ("ablation_fixed_safety_floor.yaml", {"octosense_benchmark.aux_safety_floor_mode": "fixed_absolute"}),
        ):
            ab_p = OCTOSENSE_ABLATIONS_DIR / ab_name
            ab_c = load_octosense_config(ablation_path=ab_p)
            m_ab = build_manifest(ab_c, "octosense_8b", self.seed, ablation_path=ab_p)
            self.assertEqual(m_ab["ablation"], exp_delta)

        # Verify `ablation_legacy_wake_or.yaml` executes end-to-end across BOTH 2B (`joint`) and OctoSense (`joint_sync`) without KeyError
        ab_leg_path = ROOT / "configs" / "ablations" / "ablation_legacy_wake_or.yaml"
        leg_2b_cfg = load_config(ablation_path=ab_leg_path)
        leg_2b_cfg["data"]["image_size"] = [8, 8]
        leg_2b_cfg["training"].update(
            smoke_train_samples_per_stage=4,
            smoke_eval_samples_per_split=4,
            smoke_epochs_per_stage=1,
            reliability_steps=2,
        )
        leg_2b_cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        leg_2b_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        leg_2b_cfg["method"]["log_reliability"]["calibration"]["min_samples"] = 2
        leg_2b_rows: list[dict] = []
        leg_2b_splits = execute(
            leg_2b_cfg,
            self.seed,
            TinyPipeline(),
            (nyu, flir),
            leg_2b_rows.append,
        )
        leg_2b_sum = aggregate(leg_2b_rows, leg_2b_splits, leg_2b_cfg, self.seed, resolve_arms(leg_2b_cfg))
        self.assertIn("zeroshot_3sensor", leg_2b_sum["results"]["M1"])

        leg_octo_cfg = load_octosense_config(ablation_path=ab_leg_path)
        leg_octo_cfg["data"]["image_size"] = [8, 8]
        leg_octo_cfg["training"].update(
            smoke_train_samples_per_stage=4,
            smoke_eval_samples_per_split=4,
            full_train_samples_per_stage=6,
            full_eval_samples_per_split=4,
            full_epochs_per_stage=1,
            reliability_steps=2,
        )
        leg_octo_cfg["method"]["ortho_graft"].update(adapter_rank=2, slot_rank=2)
        leg_octo_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        leg_octo_cfg["method"]["log_reliability"]["calibration"]["min_samples"] = 2
        leg_octo_cfg["octosense_benchmark"].update(
            min_bags_per_train_stage=4,
            min_bags_test_pool=4,
            min_bags_external_calib_split=4,
            external_calib_fit_samples=4,
            external_calib_eval_samples=4,
        )
        leg_octo_cfg["octosense_benchmark"]["p2f_baseline"]["budget_tokens"] = 3
        leg_octo_rows: list[dict] = []
        leg_octo_splits = execute_octosense(
            leg_octo_cfg,
            self.seed,
            TinyPipeline(),
            make_synthetic_octosense(calibrated=True, official=True),
            leg_octo_rows.append,
        )
        leg_octo_sum = aggregate_octosense(leg_octo_rows, leg_octo_splits, leg_octo_cfg, self.seed, resolve_octosense_arms(leg_octo_cfg))
        self.assertIn("sync_3sensor_degraded", leg_octo_sum["results"]["M1"])


if __name__ == "__main__":
    unittest.main()
