"""
Mathematical, Architectural, Anti-Leakage &  Guardrail Suite
(`omnicerebellum/tests/test_preflight_guardrails.py`).

Deterministic CPU unit tests on compact synthetic tensors.
"""

from __future__ import annotations

import ast
import inspect
import subprocess
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.coordination.pooling import resample_tokens_matryoshka_np
from src.data.encoding import (
    decode_nyu_1indexed_label_mask,
    encode_depth_pseudo_normal_rgb,
    encode_thermal_intensity_rgb,
)
from src.evaluation.targets import evaluate_2b_targets
from src.config import load_config
from src.coordination.orthogonal import OrthogonalGraftCoordinator
from src.coordination.reliability import (
    DescriptorStandardizer,
    build_4d_log_reliability_attn_bias_np,
    compute_2d_token_coords_yx,
    compute_outcome_contrastive_reliability_target,
    extract_2d_token_reliability_descriptors,
    extract_semantic_reliability_descriptor,
    gate_deepstack_visual_embeds,
    pixel_luminance_entropy_gate_3line,
    pool_2d_scalar_grid_np,
    populate_peer_agreement_features,
    rms_norm_np,
    validate_token_grid_thw,
)
from src.experiments.corruption import (
    degrade_aux_raw_sensor_fault,
    degrade_rgb_dark_low_light,
    degrade_rgb_local_glare,
    degrade_rgb_whiteout_glare_fog,
    permutation_causality_drop,
    spatial_token_permutation_order,
)
from src.extensions.dormancy import DormantShellRouter, compute_fault_safe_utility
from src.extensions.think_gate import compute_conflict_think_escalation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class TestOmniCerebellumArchitectureAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(PROJECT_ROOT / "configs" / "nyu_flir_2b.yaml")

    def test_rmsnorm_qknorm_invariance_and_4d_log_bias_routing(self) -> None:
        """
        Prove Qwen3-VL Pre-LN RMSNorm + per-head QK-Norm completely erases naive
        multiplicative scaling (0.03 * E_RGB), while span-corrected 4D additive log-reliability
        bias slashes 256-token blind-RGB attention mass from >70% to <3%.
        """
        rng = np.random.default_rng(42)
        d = 64
        n_rgb, n_aux, n_txt = 256, 64, 16
        seq_len = n_rgb + n_aux + n_txt
        spans = {0: (0, n_rgb), 1: (n_rgb, n_rgb + n_aux)}

        wq = rng.normal(0, 1.0 / np.sqrt(d), size=(d, d))
        wk = rng.normal(0, 1.0 / np.sqrt(d), size=(d, d))

        e_rgb_noise = rng.normal(0, 1.0, size=(n_rgb, d))
        e_aux_clean = rng.normal(0, 1.0, size=(n_aux, d))
        e_txt = rng.normal(0, 1.0, size=(n_txt, d))

        def run_qwen3vl_attn(tokens_in: np.ndarray, bias_4d: np.ndarray) -> np.ndarray:
            h_norm = rms_norm_np(tokens_in)
            q = rms_norm_np(h_norm @ wq)
            k = rms_norm_np(h_norm @ wk)
            logits = (q @ k.T) / np.sqrt(d) + bias_4d[0, 0]
            return softmax_last_axis(logits)

        x_unscaled = np.concatenate([e_rgb_noise, e_aux_clean, e_txt], axis=0)
        x_mult_b1 = np.concatenate([0.03 * e_rgb_noise, e_aux_clean, e_txt], axis=0)

        rel = self.cfg["method"]["log_reliability"]
        neutral_bias = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len,
            modality_spans=spans,
            precisions=np.array([[1.0, 1.0]], dtype=np.float32),
            layer_gamma=rel["init_layer_gamma"],
            ref_span_tokens=rel["ref_span_tokens"],
            min_eps=rel["min_precision_eps"],
        )
        ours_bias = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len,
            modality_spans=spans,
            precisions=np.array([[0.03, 0.98]], dtype=np.float32),
            layer_gamma=rel["init_layer_gamma"],
            ref_span_tokens=rel["ref_span_tokens"],
            min_eps=rel["min_precision_eps"],
            bias_text_queries_only=True,
        )

        attn_base = run_qwen3vl_attn(x_unscaled, neutral_bias)
        attn_mult_b1 = run_qwen3vl_attn(x_mult_b1, neutral_bias)
        attn_ours = run_qwen3vl_attn(x_unscaled, ours_bias)

        self.assertEqual(float(np.max(np.abs(np.tril(neutral_bias[0, 0])))), 0.0)
        rgb_mass_base = float(np.sum(attn_base[-1, :n_rgb]))
        rgb_mass_b1 = float(np.sum(attn_mult_b1[-1, :n_rgb]))
        rgb_mass_ours = float(np.sum(attn_ours[-1, :n_rgb]))

        self.assertAlmostEqual(rgb_mass_base, rgb_mass_b1, places=4)
        self.assertGreater(rgb_mass_base, 0.70)
        self.assertLess(rgb_mass_ours, 0.03)
        self.assertEqual(float(np.max(np.triu(attn_ours, k=1))), 0.0)

    def test_deepstack_residual_gating_equivalence_and_suppression(self) -> None:
        """Verify DeepStack gating supports both scalar and per-token [N] vectors."""
        rng = np.random.default_rng(7)
        h = rng.normal(0, 1.0, size=(32, 128)).astype(np.float32)
        ds = rng.normal(0, 1.5, size=(32, 128)).astype(np.float32)

        out_clean = gate_deepstack_visual_embeds(h, ds, pi_rgb=1.0, enabled=True)
        out_vanilla = gate_deepstack_visual_embeds(h, ds, pi_rgb=0.02, enabled=False)
        self.assertTrue(np.array_equal(out_clean, out_vanilla))

        out_blind = gate_deepstack_visual_embeds(h, ds, pi_rgb=0.001, enabled=True)
        self.assertLess(float(np.max(np.abs(out_blind - h))), 0.01)

        tok_pi = np.concatenate([np.full(16, 0.001, dtype=np.float32), np.ones(16, dtype=np.float32)])
        out_tok = gate_deepstack_visual_embeds(h, ds, pi_rgb=tok_pi, enabled=True)
        self.assertLess(float(np.max(np.abs(out_tok[:16] - h[:16]))), 0.01)
        self.assertTrue(np.allclose(out_tok[16:], h[16:] + ds[16:]))

    def test_replay_free_gram_schmidt_exact_zero_historical_drift(self) -> None:
        """
        Verify Stage 1 (+Depth) -> Stage 2 (+Thermal) -> Stage 3 (+Audio)
        Gram-Schmidt orthogonal grafting achieves <1e-12 inner-product leakage and
        EXACT 0.000000 output drift on Stage-0 and Stage-1 queries without replay.
        """
        rng = np.random.default_rng(123)
        d, r = 128, 16
        coord = OrthogonalGraftCoordinator(hidden_dim=d, slot_rank=r)

        u1, _ = coord.register_and_freeze_stage(1, rng.normal(size=(d, r)), rng.normal(scale=0.1, size=(r, d)))
        ctx_stage1 = rng.normal(size=(10, d))
        out_stage1_before = coord.forward(ctx_stage1, active_stage_mask={1: 1.0})
        out_stage0_before = coord.forward(ctx_stage1, active_stage_mask={})

        u2, _ = coord.register_and_freeze_stage(2, rng.normal(size=(d, r)) + 3.0 * u1, rng.normal(scale=0.1, size=(r, d)))
        u3, _ = coord.register_and_freeze_stage(3, rng.normal(size=(d, r)) - 2.0 * u1 + u2, rng.normal(scale=0.1, size=(r, d)))

        self.assertLess(float(np.max(np.abs(u1.T @ u2))), 1e-12)
        self.assertLess(float(np.max(np.abs(u1.T @ u3))), 1e-12)
        self.assertLess(float(np.max(np.abs(u2.T @ u3))), 1e-12)

        out_stage1_after = coord.forward(ctx_stage1, active_stage_mask={1: 1.0, 2: 0.0, 3: 0.0})
        out_stage0_after = coord.forward(ctx_stage1, active_stage_mask={1: 0.0, 2: 0.0, 3: 0.0})
        self.assertEqual(float(np.max(np.abs(out_stage1_after - out_stage1_before))), 0.0)
        self.assertEqual(float(np.max(np.abs(out_stage0_after))), 0.0)
        self.assertTrue(np.array_equal(out_stage0_before, out_stage0_after))

        coord_rank = OrthogonalGraftCoordinator(hidden_dim=d, slot_rank=r)
        coord_rank.register_and_freeze_stage(1, np.zeros((d, r)), rng.normal(scale=0.1, size=(r, d)))
        self.assertIsNone(coord_rank.occupied_basis)
        vec = rng.normal(size=(d, 1))
        rank1_u = np.repeat(vec, r, axis=1)
        coord_rank.register_and_freeze_stage(2, rank1_u, rng.normal(scale=0.1, size=(r, d)))
        self.assertEqual(coord_rank.occupied_basis.shape, (d, 1))
        coord_rank.register_and_freeze_stage(3, 2.5 * rank1_u, rng.normal(scale=0.1, size=(r, d)))
        self.assertEqual(coord_rank.occupied_basis.shape, (d, 1))

    def test_whiteout_glare_defeats_pixel_luminance_while_spectral_rank_detects(self) -> None:
        """Under Bright White-Out Glare, B2 stays fooled (>0.58) while spectral rank collapses >5x."""
        rng = np.random.default_rng(99)
        yy, xx = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
        clean_img = np.clip(
            np.stack(
                [
                    0.5 + 0.4 * np.sin(8 * np.pi * xx) * np.cos(6 * np.pi * yy),
                    0.5 + 0.4 * np.cos(10 * np.pi * yy),
                    0.4 + 0.3 * (xx > 0.5).astype(np.float32),
                ],
                axis=-1,
            ).astype(np.float32),
            0.0,
            1.0,
        )

        corr = self.cfg["corruption"]
        lum = self.cfg["method"]["log_reliability"]["luminance"]
        glare_img = degrade_rgb_whiteout_glare_fog(clean_img, rng, **corr["glare"])
        dark_img = degrade_rgb_dark_low_light(clean_img, rng, **corr["dark"])

        self.assertLess(pixel_luminance_entropy_gate_3line(dark_img, **lum), 0.25)
        self.assertGreater(pixel_luminance_entropy_gate_3line(glare_img, **lum), 0.58)

        clean_patches = rng.normal(0, 1.0, size=(64, 48)).astype(np.float32)
        veil_vec = rng.normal(0, 1.0, size=(1, 48)).astype(np.float32)
        glare_patches = np.repeat(veil_vec, 64, axis=0) + rng.normal(0, 0.03, size=(64, 48)).astype(np.float32)

        desc_clean = extract_semantic_reliability_descriptor(clean_patches)
        desc_glare = extract_semantic_reliability_descriptor(glare_patches)

        self.assertGreater(float(desc_clean[0]), 0.55)
        self.assertLess(float(desc_glare[0]), 0.15)
        self.assertGreater(float(desc_clean[1]), 5.0 * float(desc_glare[1]))

    def test_post_encoder_dormant_shell_compression_and_swap_drop(self) -> None:
        """Verify 93.75% dormant token compression (192 -> 12 across 3 aux sensors) & permutation diagnostic."""
        rng = np.random.default_rng(2026)
        router = DormantShellRouter.from_config(
            dict(self.cfg["method"]["dormancy"], wake_need_mode="global_mean"),
            numerical_eps=self.cfg["method"]["log_reliability"]["numerical_eps"],
        )

        base_dirs = rng.normal(size=(200, 32))
        noisy_dirs = base_dirs + rng.normal(scale=0.08, size=(200, 32))
        calib_surprises = np.array(
            [router.compute_cross_modal_surprise(base_dirs[i], noisy_dirs[i]) for i in range(200)]
        )
        calib_utils = np.array(
            [compute_fault_safe_utility(0.92, 0.90, 0.90, s, router.utility_surprise_beta)[2] for s in calib_surprises]
        )
        tau = router.calibrate_quantile_threshold(calib_surprises)
        router.calibrate_utility_threshold(calib_utils)
        self.assertGreater(tau, 0.0)
        self.assertLess(tau, 0.15)

        raw_tokens = rng.normal(size=(64, 64)).astype(np.float32)
        total_dormant = 0
        for _ in range(3):
            dec = router.route_sensor(
                raw_tokens, base_dirs[0], base_dirs[0] + 0.01, pi_rgb=0.92,
                enabled=True, p_rgb_int=0.92, p_aux_int=0.90, a_aux=0.90,
            )
            self.assertFalse(dec.awake)
            total_dormant += dec.selected_tokens.shape[0]
        self.assertEqual(total_dormant, 12)
        self.assertAlmostEqual(1.0 - (total_dormant / (3 * 64)), 0.9375, places=4)

        dec_wake = router.route_sensor(
            raw_tokens, base_dirs[0], base_dirs[0], pi_rgb=0.08,
            enabled=True, p_rgb_int=0.08, p_aux_int=0.90, a_aux=0.20,
        )
        self.assertTrue(dec_wake.awake)
        self.assertEqual(dec_wake.selected_tokens.shape[0], 64)

        prec = np.tile(np.array([[0.04, 0.95]], dtype=np.float32), (50, 1))
        norm_acc, swap_acc, drop = permutation_causality_drop(
            lambda p: float(np.mean(p[:, 1] > p[:, 0])), prec
        )
        self.assertEqual((norm_acc, swap_acc, drop), (1.0, 0.0, 1.0))

    def test_configs_ablations_and_target_evaluators(self) -> None:
        """Validate nyu_flir_2b.yaml, octosense_8b.yaml, registered ablation patches, and target evaluators."""
        cfg_path = PROJECT_ROOT / "configs" / "nyu_flir_2b.yaml"
        base_cfg = load_config(cfg_path)
        self.assertEqual(base_cfg["method"]["log_reliability"]["routing_mode"], "sdpa_4d_log_bias")
        self.assertTrue(base_cfg["method"]["log_reliability"]["bias_text_queries_only"])

        ablation_dir = PROJECT_ROOT / "configs" / "ablations"
        ablation_files = sorted(ablation_dir.glob("*.yaml"))
        self.assertEqual(len(ablation_files), 20)
        for ab in ablation_files:
            merged = load_config(cfg_path, ab)
            self.assertEqual(merged["method"]["counterfactual_dream"]["replay_buffer_size"], 0)

        from src.config import OCTOSENSE_ABLATIONS_DIR, OCTOSENSE_ABLATION_EXPECTED_SHA256, load_octosense_config
        from src.experiments.registry import (
            BASELINE_LINEAR_DEEPSTACK_POWER,
            STREAM_CONTROL_DEEPSTACK_POWER,
            resolve_octosense_arms,
        )

        octo_ablation_files = sorted(OCTOSENSE_ABLATIONS_DIR.glob("*.yaml"))
        self.assertEqual(len(octo_ablation_files), len(OCTOSENSE_ABLATION_EXPECTED_SHA256))
        for octo_ab in octo_ablation_files:
            merged_octo = load_octosense_config(ablation_path=octo_ab)
            self.assertEqual(merged_octo["method"]["counterfactual_dream"]["replay_buffer_size"], 0)

        octo_arms_by_name = {a["name"]: a for a in resolve_octosense_arms(load_octosense_config())}
        self.assertEqual(octo_arms_by_name["B2"]["deepstack_gate_power"], BASELINE_LINEAR_DEEPSTACK_POWER)
        self.assertEqual(
            octo_arms_by_name["M1_stream"]["deepstack_gate_power"], STREAM_CONTROL_DEEPSTACK_POWER
        )


        pass_eval = evaluate_2b_targets(
            {
                "m1_degraded_acc": 0.84,
                "b1_multiplicative_degraded_acc": 0.61,
                "m1_glare_acc": 0.82,
                "b2_luminance_glare_acc": 0.59,
                "m1_permutation_causal_drop": 0.27,
                "m1_stage1_forgetting": 0.004,
                "m1_zeroshot_3sensor_acc": 0.81,
                "b3_isolated_zeroshot_3sensor_acc": 0.72,
                "m1_clean_aux_token_reduction": 0.89,
            },
            base_cfg["targets_2b"],
        )
        self.assertTrue(pass_eval["ALL_TARGETS_MET"])

    def test_nyu_1indexed_mask_decoding(self) -> None:
        """Verify NYUDepthv2 1-indexed palette mask maps 0->-1(void), 1->0(wall), 2->1(floor), 4->3(bed)."""
        raw_mask = np.array([[0, 1, 2], [4, 22, 40]], dtype=np.uint8)
        decoded = decode_nyu_1indexed_label_mask(raw_mask)
        self.assertTrue(np.array_equal(decoded, np.array([[-1, 0, 1], [3, 21, 39]], dtype=np.int32)))

    def test_text_query_only_bias_prevents_bos_sink_collapse(self) -> None:
        """Prove `bias_text_queries_only=True` prevents intra-visual BOS sink while suppressing blind RGB."""
        n_bos, n_rgb, n_aux, n_txt = 4, 64, 64, 16
        seq_len = n_bos + n_rgb + n_aux + n_txt
        spans = {0: (n_bos, n_bos + n_rgb), 1: (n_bos + n_rgb, n_bos + n_rgb + n_aux)}
        prec = np.array([[0.02, 0.98]], dtype=np.float32)
        rel = self.cfg["method"]["log_reliability"]
        common = dict(
            layer_gamma=rel["init_layer_gamma"],
            ref_span_tokens=rel["ref_span_tokens"],
            min_eps=rel["min_precision_eps"],
        )

        zero_logits = np.zeros((seq_len, seq_len), dtype=np.float32)
        all_row_mask = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len, modality_spans=spans, precisions=prec, bias_text_queries_only=False, **common
        )[0, 0]
        text_only_mask = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len, modality_spans=spans, precisions=prec, bias_text_queries_only=True, **common
        )[0, 0]
        vanilla_causal = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len, modality_spans=spans, precisions=np.array([[1.0, 1.0]], dtype=np.float32), **common
        )[0, 0]

        attn_all_row = softmax_last_axis(zero_logits + all_row_mask)
        attn_text_only = softmax_last_axis(zero_logits + text_only_mask)
        attn_vanilla = softmax_last_axis(zero_logits + vanilla_causal)

        q_vis = n_bos + 8
        bos_sink_buggy = float(np.sum(attn_all_row[q_vis, :n_bos]))
        self.assertGreater(bos_sink_buggy, 0.80)
        self.assertTrue(np.allclose(attn_text_only[: n_bos + n_rgb + n_aux], attn_vanilla[: n_bos + n_rgb + n_aux]))
        self.assertLess(float(np.sum(attn_text_only[-1, n_bos : n_bos + n_rgb])), 0.03)
        self.assertGreater(float(np.sum(attn_text_only[-1, n_bos + n_rgb : n_bos + n_rgb + n_aux])), 0.70)

    def test_zscore_standardizer_and_outcome_proxy_targets(self) -> None:
        """Verify DescriptorStandardizer + outcome-contrastive target calibration."""
        rng = np.random.default_rng(77)
        rel = self.cfg["method"]["log_reliability"]
        clean_d = np.array([0.175, 0.678, 0.218, 0.541, 0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.012, size=(60, 6)).astype(np.float32)
        dark_d = np.array([0.080, 0.482, 0.157, 0.441, 0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.012, size=(60, 6)).astype(np.float32)
        glare_d = np.array([0.092, 0.476, 0.155, 0.401, 0.0, 0.0], dtype=np.float32) + rng.normal(0, 0.012, size=(60, 6)).astype(np.float32)

        all_tr = np.concatenate([clean_d, dark_d, glare_d], axis=0)
        std_scaler = DescriptorStandardizer.fit(all_tr, min_std=rel["min_descriptor_std"])

        z_clean = std_scaler.transform(clean_d)
        z_dark = std_scaler.transform(dark_d)
        z_glare = std_scaler.transform(glare_d)

        self.assertGreater(float(np.mean(z_clean[:, 0]) - np.mean(z_dark[:, 0])), 1.8)
        self.assertGreater(float(np.mean(z_clean[:, 1]) - np.mean(z_glare[:, 1])), 1.8)

        out_cfg = rel["outcome"]
        t_high = compute_outcome_contrastive_reliability_target(0.87, **out_cfg)
        t_chance = compute_outcome_contrastive_reliability_target(0.24, **out_cfg)
        t_wrong = compute_outcome_contrastive_reliability_target(0.08, **out_cfg)
        self.assertGreater(t_high, 0.90)
        self.assertLess(t_chance, 0.25)
        self.assertLess(t_wrong, 0.10)

    def test_thermal_grayscale_fidelity_and_zero_clean_rgb_leakage(self) -> None:
        """Verify Thermal IR keeps exact 3-channel grayscale [ir, ir, ir] and zero clean-RGB leakage."""
        rng = np.random.default_rng(314)
        ir_u8 = rng.integers(20, 230, size=(128, 160), dtype=np.uint8)
        pil_ir = Image.fromarray(ir_u8)

        therm_3ch = encode_thermal_intensity_rgb(pil_ir, size=(64, 64))
        depth_3ch = encode_depth_pseudo_normal_rgb(pil_ir, size=(64, 64))

        self.assertEqual(therm_3ch.shape, (64, 64, 3))
        self.assertEqual(float(np.max(np.abs(therm_3ch[..., 0] - therm_3ch[..., 1]))), 0.0)
        self.assertEqual(float(np.max(np.abs(therm_3ch[..., 0] - therm_3ch[..., 2]))), 0.0)
        self.assertGreater(float(np.mean(np.abs(depth_3ch[..., 0] - depth_3ch[..., 1]))), 0.05)

        pipeline_src = "\n".join(f.read_text(encoding="utf-8") for f in (PROJECT_ROOT / "src").rglob("*.py"))
        self.assertNotIn("pseudo_depth", pipeline_src)
        self.assertNotIn("0.96", pipeline_src)
        self.assertNotIn("blank_rgb", pipeline_src)

    def test_variable_patch_count_spatial_resampling_and_peer_features(self) -> None:
        """Verify Matryoshka spatial resampling and dynamic 6-D peer cosine features."""
        rng = np.random.default_rng(2027)
        for n_in in (49, 64, 196, 256):
            patches = rng.normal(size=(n_in, 32)).astype(np.float32)
            act = resample_tokens_matryoshka_np(patches, 64)
            shl = resample_tokens_matryoshka_np(patches, 4)
            self.assertEqual(act.shape, (64, 32))
            self.assertEqual(shl.shape, (4, 32))

        base_desc = extract_semantic_reliability_descriptor(rng.normal(size=(64, 32)).astype(np.float32))
        self.assertEqual(float(base_desc[4]), 0.0)
        self.assertEqual(float(base_desc[5]), 0.0)

        v_self = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v_peer_agree = np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32)
        v_peer_fault = np.array([-0.10, 0.10, 0.99, 0.0], dtype=np.float32)
        full_3s = populate_peer_agreement_features(base_desc, v_self, [v_peer_agree, v_peer_fault])
        self.assertGreater(float(full_3s[4]), 0.90)
        self.assertGreater(float(full_3s[5]), 0.95)

    def test_conflict_escalation_and_native_multistream_tags(self) -> None:
        """Verify cross-modal conflict escalation score thresholds."""
        tau = self.cfg["method"]["counterfactual_dream"]["think_conflict_thresh"]
        esc_q1, c_q1 = compute_conflict_think_escalation(pi_rgb=0.95, pi_aux=0.93, surprise_score=0.12, thresh=tau)
        esc_q2, c_q2 = compute_conflict_think_escalation(pi_rgb=0.05, pi_aux=0.94, surprise_score=0.88, thresh=tau)
        esc_q5, c_q5 = compute_conflict_think_escalation(pi_rgb=0.92, pi_aux=0.91, surprise_score=0.68, thresh=tau)

        self.assertFalse(esc_q1)
        self.assertLess(c_q1, 0.20)
        self.assertFalse(esc_q2)
        self.assertLess(c_q2, 0.10)
        self.assertTrue(esc_q5)
        self.assertGreater(c_q5, 0.50)

    def test_cross_stream_visual_bias_blocks_rgb_to_aux_contamination(self) -> None:
        """Prove `bias_cross_stream_visual=True` blocks RGB->Aux visual contamination without BOS sink."""
        n_bos, n_rgb, n_aux, n_txt = 4, 64, 64, 16
        seq_len = n_bos + n_rgb + n_aux + n_txt
        spans = {0: (n_bos, n_bos + n_rgb), 1: (n_bos + n_rgb, n_bos + n_rgb + n_aux)}
        prec = np.array([[0.02, 0.98]], dtype=np.float32)
        zero_logits = np.zeros((seq_len, seq_len), dtype=np.float32)
        rel = self.cfg["method"]["log_reliability"]
        common = dict(
            layer_gamma=rel["init_layer_gamma"],
            ref_span_tokens=rel["ref_span_tokens"],
            min_eps=rel["min_precision_eps"],
        )

        text_only = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len, modality_spans=spans, precisions=prec,
            bias_text_queries_only=True, bias_cross_stream_visual=False, **common,
        )[0, 0]
        cross_safe = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len, modality_spans=spans, precisions=prec,
            bias_text_queries_only=True, bias_cross_stream_visual=True, **common,
        )[0, 0]
        vanilla = build_4d_log_reliability_attn_bias_np(
            seq_len=seq_len, modality_spans=spans, precisions=np.array([[1.0, 1.0]], dtype=np.float32),
            bias_text_queries_only=True, bias_cross_stream_visual=True, **common,
        )[0, 0]

        attn_text_only = softmax_last_axis(zero_logits + text_only)
        attn_cross_safe = softmax_last_axis(zero_logits + cross_safe)
        attn_vanilla = softmax_last_axis(zero_logits + vanilla)

        self.assertEqual(float(np.max(np.abs(np.tril(vanilla)))), 0.0)
        self.assertTrue(np.allclose(attn_cross_safe[: n_bos + n_rgb], attn_vanilla[: n_bos + n_rgb]))
        q_aux = n_bos + n_rgb + 32
        self.assertGreater(float(np.sum(attn_text_only[q_aux, n_bos : n_bos + n_rgb])), 0.60)
        self.assertLess(float(np.sum(attn_cross_safe[q_aux, n_bos : n_bos + n_rgb])), 0.04)
        self.assertGreater(float(np.sum(attn_cross_safe[q_aux, n_bos + n_rgb : q_aux + 1])), 0.80)
        self.assertLess(float(np.sum(attn_cross_safe[q_aux, :n_bos])), 0.15)

    def test_unlabeled_regime_training_and_api_defaults(self) -> None:
        """
        1. Verify training weight sampling has ZERO `regime` argument and trainer/probe contain
             ZERO regime-conditioned routing weight or shell-budget branches.
          2. Verify public hyperparameter APIs carry no duplicate default values that bypass nyu_flir_2b.yaml.
        """
        from src.coordination.reliability import extract_aligned_patch_physics_descriptors
        from src.training.calibration import (
            PlattOutcomeCalibrator,
            compute_calibration_metrics,
            effective_token_descriptors,
            fit_token_standardizers,
            sample_regime_blind_reliability_weights,
        )

        sig = inspect.signature(sample_regime_blind_reliability_weights)
        self.assertNotIn("regime", sig.parameters)

        # Enforce P1-1 fix: `aux_raw_fault` / `aux_fault` may appear ONLY once in `AUX_KEYS` (zero peer negative key checks)
        cal_src = (PROJECT_ROOT / "src/training/calibration.py").read_text(encoding="utf-8")
        self.assertEqual(cal_src.count('"aux_raw_fault"'), 1)
        self.assertEqual(cal_src.count('"aux_fault"'), 1)

        for rel_path in ("src/training/trainer.py", "src/experiments/stage2_probe.py", "src/training/calibration.py"):
            txt = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertNotIn("sample_counterfactual_regime_weights", txt)
            self.assertNotIn("matryoshka_clean_shell_prob", txt)
            self.assertNotIn("fault_drop_aux_prob", txt)

        for fn in (
            DormantShellRouter.__init__,
            compute_conflict_think_escalation,
            degrade_rgb_dark_low_light,
            degrade_rgb_whiteout_glare_fog,
            degrade_rgb_local_glare,
            degrade_aux_raw_sensor_fault,
            DescriptorStandardizer.fit,
            compute_outcome_contrastive_reliability_target,
            OrthogonalGraftCoordinator.__init__,
            extract_aligned_patch_physics_descriptors,
            compute_calibration_metrics,
            effective_token_descriptors,
            fit_token_standardizers,
        ):
            for name, param in inspect.signature(fn).parameters.items():
                if name in ("self", "cls", "eps"):
                    continue
                self.assertIs(
                    param.default,
                    inspect.Parameter.empty,
                    f"{fn.__qualname__} parameter '{name}' still has hardcoded default {param.default!r}",
                )
        for name, param in inspect.signature(PlattOutcomeCalibrator.__init__).parameters.items():
            if name in ("self", "report"):
                continue
            self.assertIs(
                param.default,
                inspect.Parameter.empty,
                f"PlattOutcomeCalibrator.__init__ parameter '{name}' still has hardcoded default {param.default!r}",
            )

    def test_fault_safe_utility_wake_boundary_matrix(self) -> None:
        """
        Prove `a_aux_gated = (1 - p_rgb_int) + p_rgb_int * a_aux` solves BOTH:
          (a) False-surprise wake on faulty or spoofed Aux when RGB is clean (`0%` false wake vs legacy `100%`), AND
          (b) Missed wake when RGB is pitch-black/glared (`p_rgb_int=0.05`) and raw `a_aux` drops (`0.15`),
              where un-gated `min(p_aux, a_aux)` would falsely suppress clean Thermal!
        """
        rng = np.random.default_rng(1219)
        dorm = dict(self.cfg["method"]["dormancy"], wake_need_mode="global_mean")
        eps = self.cfg["method"]["log_reliability"]["numerical_eps"]

        safe_router = DormantShellRouter.from_config(dorm, numerical_eps=eps)
        legacy_cfg = dict(dorm, wake_rule="legacy_or")
        legacy_router = DormantShellRouter.from_config(legacy_cfg, numerical_eps=eps)

        clean_r = rng.normal(size=(120, 32))
        clean_a = clean_r + rng.normal(scale=0.06, size=(120, 32))
        surp = np.array([safe_router.compute_cross_modal_surprise(clean_r[i], clean_a[i]) for i in range(120)])
        utils = np.array([compute_fault_safe_utility(0.92, 0.90, 0.88, s, safe_router.utility_surprise_beta)[2] for s in surp])
        for r in (safe_router, legacy_router):
            r.calibrate_quantile_threshold(surp)
            r.calibrate_utility_threshold(utils)

        v_rgb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v_fault = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # huge surprise u = 2.0!

        # Case 1: Clean RGB + Faulted Aux -> legacy_or falsely wakes 64 tokens;  stays dormant (4 tokens)!
        ev_legacy_fault = legacy_router.evaluate(
            v_rgb, v_fault, pi_rgb_fused=0.92, p_rgb_int=0.94, p_aux_int=0.06, a_aux=0.05
        )
        ev_safe_fault = safe_router.evaluate(
            v_rgb, v_fault, pi_rgb_fused=0.92, p_rgb_int=0.94, p_aux_int=0.06, a_aux=0.05
        )
        self.assertTrue(ev_legacy_fault.awake)
        self.assertFalse(ev_safe_fault.awake)
        self.assertEqual(ev_safe_fault.wake_reason, "dormant_aux_unsafe")

        # Case 2: Pitch-black RGB (`p_rgb_int=0.05`) + Healthy Thermal (`p_aux_int=0.88`) with low raw `a_aux=0.12`
        ev_dark_rgb = safe_router.evaluate(
            v_rgb, v_fault, pi_rgb_fused=0.05, p_rgb_int=0.05, p_aux_int=0.88, a_aux=0.12
        )
        self.assertGreater(ev_dark_rgb.a_aux_gated, 0.95)
        self.assertAlmostEqual(ev_dark_rgb.p_aux_safe, 0.88, places=4)
        self.assertTrue(ev_dark_rgb.awake)
        self.assertEqual(ev_dark_rgb.wake_reason, "wake_rgb_degraded")

        # Case 3: Clean RGB (`p_rgb_int=0.95`) + Spoofed/Mismatched Aux (`p_aux_int=0.88`, `a_aux=0.05`) -> vetoed!
        ev_conflict = safe_router.evaluate(
            v_rgb, v_fault, pi_rgb_fused=0.72, p_rgb_int=0.95, p_aux_int=0.88, a_aux=0.05
        )
        self.assertLess(ev_conflict.p_aux_safe, dorm["aux_safety_floor"])
        self.assertFalse(ev_conflict.awake)
        self.assertEqual(ev_conflict.wake_reason, "dormant_aux_unsafe")

        # Case 4: Both degraded (`p_rgb_int=0.06`, `p_aux_int=0.07`) -> dormant_both_unreliable
        ev_both_bad = safe_router.evaluate(
            v_rgb, v_fault, pi_rgb_fused=0.06, p_rgb_int=0.06, p_aux_int=0.07, a_aux=0.05
        )
        self.assertFalse(ev_both_bad.awake)
        self.assertEqual(ev_both_bad.wake_reason, "dormant_both_unreliable")

    def test_2d_grid_contract_local_glare_and_token_sdpa_bias(self) -> None:
        """
        1. Fail-closed 2D grid contract (`T * H * W == N`).
          2. Raw sensor-plane local glare & raw sensor fault separate bad vs good 2D patch descriptors.
          3. Zero-centered per-token 4D SDPA bias shifts attention mass from glared RGB half to clean RGB half + Aux,
             equals exact 0 at pi=1, and reverses under `spatial_token_permutation_order`.
        """
        with self.assertRaises(ValueError):
            validate_token_grid_thw(64, (1, 7, 8))
        coords = compute_2d_token_coords_yx((1, 8, 8))
        self.assertEqual(coords.shape, (64, 2))
        self.assertTrue(bool(((coords > 0.0) & (coords < 1.0)).all()))

        rng = np.random.default_rng(2028)
        yy, xx = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
        clean_rgb = np.clip(
            np.stack([0.5 + 0.45 * np.sin(14 * np.pi * xx), 0.5 + 0.45 * np.cos(14 * np.pi * yy), xx], axis=-1),
            0.0, 1.0,
        ).astype(np.float32)
        local_rgb, glare_mask = degrade_rgb_local_glare(clean_rgb, rng, **self.cfg["corruption"]["local_glare"])
        raw_aux, fault_mask = degrade_aux_raw_sensor_fault(clean_rgb, rng, **self.cfg["corruption"]["raw_fault"])
        self.assertEqual(local_rgb.shape, (64, 64, 3))
        self.assertEqual(raw_aux.shape, (64, 64, 3))
        self.assertGreater(float(np.mean(fault_mask > 0.5)), 0.25)

        # Whole-frame B2 luminance gate remains fooled (> 0.55) on local glare!
        b2_local = pixel_luminance_entropy_gate_3line(local_rgb, **self.cfg["method"]["log_reliability"]["luminance"])
        self.assertGreater(b2_local, 0.55)

        # Simulate 8x8 patch features where glared cells collapse toward a constant veil vector
        pooled_mask = pool_2d_scalar_grid_np(glare_mask, (8, 8)).reshape(64)
        base_feats = rng.normal(0, 1.0, size=(64, 32)).astype(np.float32)
        veil = np.ones((1, 32), dtype=np.float32) * 2.0
        mixed_feats = (1.0 - pooled_mask[:, None]) * base_feats + pooled_mask[:, None] * (veil + rng.normal(0, 0.02, size=(64, 32)).astype(np.float32))
        tok_desc = extract_2d_token_reliability_descriptors(mixed_feats, (1, 8, 8))
        bad_idx = pooled_mask >= 0.75
        good_idx = pooled_mask <= 0.25
        self.assertTrue(bool(np.any(bad_idx) and np.any(good_idx)))
        self.assertGreater(float(np.mean(tok_desc[good_idx, 0])), float(np.mean(tok_desc[bad_idx, 0])) + 0.25)

        # Verify zero-centered per-token 4D SDPA bias & spatial permutation invariance
        rel = self.cfg["method"]["log_reliability"]
        spans = {0: (0, 64), 1: (64, 128)}
        seq_len = 136
        rgb_tok_pi = np.where(pooled_mask >= 0.5, 0.05, 0.95).astype(np.float32)
        scalar_prec = np.array([[float(np.mean(rgb_tok_pi)), 0.90]], dtype=np.float32)

        mask_tok = build_4d_log_reliability_attn_bias_np(
            seq_len, spans, scalar_prec,
            layer_gamma=rel["init_layer_gamma"], ref_span_tokens=rel["ref_span_tokens"], min_eps=rel["min_precision_eps"],
            token_precisions={0: rgb_tok_pi}, token_gamma=rel["token_gamma"],
        )[0, 0]
        attn_tok = softmax_last_axis(np.zeros((seq_len, seq_len), dtype=np.float32) + mask_tok)
        bad_mass = float(np.sum(attn_tok[-1, :64][pooled_mask >= 0.5]))
        good_mass = float(np.sum(attn_tok[-1, :64][pooled_mask < 0.5]))
        self.assertGreater(good_mass, 8.0 * bad_mass)

        perm = spatial_token_permutation_order(rgb_tok_pi)
        rgb_tok_perm = rgb_tok_pi[perm]
        self.assertAlmostEqual(float(np.mean(rgb_tok_pi)), float(np.mean(rgb_tok_perm)), places=6)
        mask_perm = build_4d_log_reliability_attn_bias_np(
            seq_len, spans, scalar_prec,
            layer_gamma=rel["init_layer_gamma"], ref_span_tokens=rel["ref_span_tokens"], min_eps=rel["min_precision_eps"],
            token_precisions={0: rgb_tok_perm}, token_gamma=rel["token_gamma"],
        )[0, 0]
        attn_perm = softmax_last_axis(np.zeros((seq_len, seq_len), dtype=np.float32) + mask_perm)
        bad_mass_perm = float(np.sum(attn_perm[-1, :64][pooled_mask >= 0.5]))
        self.assertGreater(bad_mass_perm, 4.0 * bad_mass)


if __name__ == "__main__":
    unittest.main()
