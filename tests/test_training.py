"""Exercise the actual 2B/ training operators with a tiny differentiable CPU decoder."""

from types import SimpleNamespace
import gc
import unittest
import weakref
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.nn import functional as F
    from src.sensors import ModalityResidualAdapter, OrthoSlot, compute_dataset_rgb_rms
    from src.training import ArmTrainer
    from src.training.calibration import descriptor
except ImportError:
    torch = None  # type: ignore
    F = None  # type: ignore
    ModalityResidualAdapter = OrthoSlot = ArmTrainer = None  # type: ignore

from src.config import load_config
from src.coordination.reliability import (
    compute_2d_token_coords_yx,
    extract_2d_token_reliability_descriptors,
    extract_aligned_patch_physics_descriptors,
)
from src.experiments.registry import resolve_arms

ROOT = Path(__file__).resolve().parents[1]


class TinyDecoder:
    d_model = d_aux = 8
    device = torch.device("cpu") if torch is not None else "cpu"

    def __init__(self):
        self.calls = []
        self.last_attention_diagnostics = None

    def forward_vlm_4choice(
        self,
        rgb,
        aux,
        question,
        pi_rgb,
        mode,
        gate,
        drop_rgb_zero=False,
        bias_cross_stream_visual=None,
        *,
        pi_rgb_tokens=None,
        gate_deepstack_tokenwise=False,
        deepstack_gate_power=None,
        record_attn_mass=False,
    ):
        if rgb is not None:
            assert "unimodal_true_prob" not in rgb
            assert "glare_mask" not in rgb
        self.calls.append((question, mode, gate, drop_rgb_zero))
        logits = torch.zeros(4)
        if rgb is not None and not drop_rgb_zero:
            emb = rgb["embeds"]
            if pi_rgb_tokens is not None and mode == "sdpa_4d_log_bias":
                w = pi_rgb_tokens.to(emb.dtype).unsqueeze(-1)
                rgb_vec = (emb * w).mean(0)[:4]
            else:
                rgb_vec = emb.mean(0)[:4]
            logits = logits + pi_rgb * rgb_vec
        for entry in aux:
            tokens, pi_aux = entry[0], entry[1]
            tok_pi = entry[2] if len(entry) == 3 else None
            if tok_pi is not None and mode == "sdpa_4d_log_bias":
                aux_vec = (tokens * tok_pi.to(tokens.dtype).unsqueeze(-1)).mean(0)[:4]
            else:
                aux_vec = tokens.mean(0)[:4]
            logits = logits + pi_aux * aux_vec
        if record_attn_mass and rgb is not None:
            n_r = len(rgb["embeds"])
            if pi_rgb_tokens is not None:
                raw_w = pi_rgb_tokens.detach().float().cpu().numpy()
                tot = float(np.sum(raw_w)) + 1e-6
                r_mass = [0.5 * float(v) / tot for v in raw_w]
            else:
                r_mass = [0.5 / max(1, n_r)] * n_r
            self.last_attention_diagnostics = SimpleNamespace(
                modality_attn_mass={0: 0.5, 1: 0.5},
                span0_token_attn_mass=r_mass,
            )
        else:
            self.last_attention_diagnostics = None
        return logits


def samples(sensor, seed):
    rng = np.random.default_rng(seed)
    grid = (1, 2, 2)
    coords = compute_2d_token_coords_yx(grid)
    phys_cfg = load_config(ROOT / "configs/nyu_flir_2b.yaml")["method"]["log_reliability"]["patch_physics"]

    def bundle(aux):
        features = rng.normal(size=(4, TinyDecoder.d_model)).astype(np.float32)
        pix_blocks = np.clip(rng.uniform(0.05, 0.92, size=(4, 4, 4, 3)), 0.0, 1.0).astype(np.float32)
        return {
            "aux_patches" if aux else "embeds": torch.from_numpy(features),
            "token_grid_thw": grid,
            "token_coords_yx": coords.copy(),
            "token_pixel_blocks": pix_blocks,
            "summary": features.mean(0),
            "desc": rng.random(6).astype(np.float32),
            "token_desc": extract_2d_token_reliability_descriptors(features, grid),
            "patch_phys_desc": extract_aligned_patch_physics_descriptors(pix_blocks, grid, **phys_cfg),
            **({} if aux else {"unimodal_true_prob": rng.random(), "b2_pi": rng.random()}),
        }

    return [
        dict(
            split="train",
            modality=sensor,
            question=f"{sensor} question {i}",
            sample_id=f"{sensor}-{i}",
            answer_idx=i % 4,
            rgb_clean=bundle(False),
            rgb_dark=bundle(False),
            rgb_glare=bundle(False),
            rgb_local_glare=bundle(False),
            aux_clean=bundle(True),
            aux_raw_fault=bundle(True),
            aux_fault=bundle(True),
        )
        for i in range(4)
    ]


@unittest.skipIf(torch is None, "PyTorch optional on lightweight Mac host")
class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs/nyu_flir_2b.yaml")
        self.cfg["training"].update(smoke_epochs_per_stage=1, reliability_steps=2, grad_accum_steps=2)
        self.cfg["method"]["ortho_graft"].update(slot_rank=2, adapter_rank=2)
        self.cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        self.arm = resolve_arms(self.cfg)[-1]

    def trainer(self, **overrides):
        return ArmTrainer(self.cfg, TinyDecoder(), {**self.arm, **overrides}, seed=42)

    def test_shape_identity_initialization_and_2d_weighted_shell(self):
        graft = self.cfg["method"]["ortho_graft"]
        model = ModalityResidualAdapter(
            8, 8, 2, 4, 2, native_rgb_rms=0.7, query_init_std=0.02,
            max_log_rms_drift=graft["max_log_rms_drift"], max_attn_mix=graft["adapter_max_attn_mix"],
        )
        for n in (1, 4, 9):
            features = torch.arange(n * 8, dtype=torch.float32).reshape(n, 8)
            for k in (2, 4):
                ref = F.adaptive_avg_pool1d(features.T, k).T
                ref = ref / torch.sqrt(ref.square().mean(-1, keepdim=True) + 1e-6) * 0.7
                torch.testing.assert_close(model(features, k, spatial_pool_2d=False), ref)

        # Verify 2D grid pooling fails closed on missing or mismatched token_grid_thw
        grid_feats = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
        with self.assertRaises(ValueError):
            model(grid_feats, 4, spatial_pool_2d=True, token_grid_thw=None)
        with self.assertRaises(ValueError):
            model(grid_feats, 4, spatial_pool_2d=True, token_grid_thw=(1, 3, 5))

        # Uniform weights in weighted 2D shell pooling must match unweighted 2D shell pooling identically
        unweighted_2d = model(grid_feats, 2, spatial_pool_2d=True, token_grid_thw=(1, 4, 4))
        uniform_w_2d = model(
            grid_feats, 2, spatial_pool_2d=True, token_grid_thw=(1, 4, 4),
            patch_weights=torch.full((16,), 0.8),
        )
        torch.testing.assert_close(unweighted_2d, uniform_w_2d)

        with self.assertRaises(ValueError):
            model(features, 8)
        with self.assertRaises(ValueError):
            model(features[:0], 4)

    def test_slot_projection_reserves_only_learned_rank(self):
        slot = OrthoSlot(8, 2)
        self.assertEqual(slot.export_basis().shape, (8, 0))
        with torch.no_grad():
            slot.u_raw[:, 0] = torch.arange(8)
        self.assertEqual(slot.export_basis().shape, (8, 1))
        next_slot = OrthoSlot(8, 2)
        next_slot.occupied_q = slot.export_basis()
        with torch.no_grad():
            next_slot.u_raw.copy_(torch.randn_like(next_slot.u_raw))
        q = next_slot.occupied_q
        raw = next_slot.u_raw.detach()
        expected = raw - q @ (q.T @ raw)
        torch.testing.assert_close(next_slot.effective_u(), expected)
        collinear_slot = OrthoSlot(8, 2)
        collinear_slot.occupied_q = q.clone()
        with torch.no_grad():
            collinear_slot.u_raw[:, 0] = 3.0 * q[:, 0]
            collinear_slot.u_raw[:, 1] = -1.5 * q[:, 0]
        self.assertEqual(collinear_slot.export_basis().shape, q.shape)

    def test_learned_adapter_matches_mixed_budget_pooling(self):
        graft = self.cfg["method"]["ortho_graft"]
        adapter = ModalityResidualAdapter(
            8, 8, 2, 4, 2, native_rgb_rms=0.7, query_init_std=0.02,
            max_log_rms_drift=graft["max_log_rms_drift"], max_attn_mix=graft["adapter_max_attn_mix"],
        )
        x = torch.arange(56, dtype=torch.float32).reshape(7, 8) / 56
        with torch.no_grad():
            adapter.up_proj.weight.fill_(0.1)
            adapter.attn_mix.fill_(-0.2)
            base = x + F.silu(x @ adapter.down_proj.weight.T) @ adapter.up_proj.weight.T
            for k, query in ((2, adapter.shell_queries), (4, adapter.active_queries)):
                pooled = F.adaptive_avg_pool1d(base.T.unsqueeze(0), k).squeeze(0).T
                weights = F.softmax(query @ base.T / np.sqrt(base.shape[-1]), -1)
                mix = adapter.attn_mix.tanh()
                merged = (1.0 - 0.5 * mix.abs()) * pooled + 0.5 * mix * (weights @ base)
                ref = merged / (merged.square().mean(-1, keepdim=True) + 1e-6).sqrt() * 0.7
                torch.testing.assert_close(adapter(x, k, spatial_pool_2d=False), ref)

    def test_wrong_split_modality_order_and_duplicates_rejected(self):
        trainer = self.trainer()
        rows = samples("depth", 1)
        with self.assertRaises(ValueError):
            trainer.fit_stage(2, rows)
        for key, value in (("split", "test"), ("split", "val"), ("modality", "thermal"),
                           ("sample_id", rows[0]["sample_id"])):
            with self.assertRaises(ValueError):
                trainer.fit_stage(1, [rows[0], {**rows[1], key: value}])
        with self.assertRaises(ValueError):
            trainer.router(1)
        self.assertFalse(trainer.backbone.calls)

    def test_frozen_history_and_no_training_record_retention(self):
        trainer = self.trainer()
        rows = samples("depth", 1)
        patch_ref = weakref.ref(rows[0]["aux_clean"]["aux_patches"])
        trainer.fit_stage(1, rows)
        before = trainer.router(1).active_threshold
        standardizer = trainer.standardizer
        self.assertTrue(bool(standardizer.active.all()))
        d3 = descriptor(rows[0]["rgb_clean"], rows[0]["aux_clean"], (rows[0]["aux_fault"]["summary"],))
        self.assertNotEqual(float(standardizer.transform(d3)[-1]), 0.0)
        self.assertGreater(float(trainer.adapters[1].up_proj.weight.norm()), 0)
        history = [
            trainer.adapters[1], trainer.rgb_head, trainer.heads[1],
            trainer.peer_heads[1], trainer.rgb_token_heads[1], trainer.aux_token_heads[1], trainer.slots[1],
        ]
        old = [p.detach().clone() for m in history for p in m.parameters()]
        probe = samples("depth", 42)[1]
        previous = trainer.tokens(probe["aux_clean"], 1, 4)
        with self.assertRaises(ValueError):
            trainer.fit_stage(2, rows)
        del rows
        gc.collect()
        self.assertIsNone(patch_ref())
        trainer.backbone.calls.clear()
        thermal = samples("thermal", 2)
        trainer.fit_stage(2, thermal)
        self.assertTrue(all(c[0].startswith("thermal") for c in trainer.backbone.calls))
        with self.assertRaises(ValueError):
            trainer.fit_stage(2, thermal)
        self.assertIs(trainer.standardizer, standardizer)
        self.assertEqual(before, trainer.router(1).active_threshold)
        self.assertTrue(torch.equal(previous, trainer.tokens(probe["aux_clean"], 1, 4)))
        for p, ref in zip((p for m in history for p in m.parameters()), old):
            self.assertFalse(p.requires_grad)
            self.assertTrue(torch.equal(p, ref))
        slot = trainer.slots[2]
        self.assertGreater(slot.occupied_q.numel(), 0)
        self.assertLess(float((slot.occupied_q.T @ slot.effective_u()).norm()), 1e-6)
        triple = trainer.get_pi_triple(probe["rgb_clean"], probe["aux_clean"], thermal[0]["aux_fault"])
        self.assertTrue(all(0 < float(value) <= 1 for value in triple))

        # Stage 1 (NYU spatially aligned) vs Stage 2 (FLIR sample-paired only) token reliability check
        rgb_tok_s1, _, aux_tok_s1 = trainer.get_token_pi_pair(probe["rgb_clean"], probe["aux_clean"], 1, 4)
        rgb_tok_s2, _, aux_tok_s2 = trainer.get_token_pi_pair(thermal[0]["rgb_clean"], thermal[0]["aux_clean"], 2, 4)
        self.assertEqual(rgb_tok_s1.shape, (4,))
        self.assertEqual(aux_tok_s1.shape, (4,))
        self.assertEqual(rgb_tok_s2.shape, (4,))
        self.assertEqual(aux_tok_s2.shape, (4,))

    def test_training_row_order_permutation_invariance(self):
        rows = samples("depth", 11)
        permuted = [rows[2], rows[0], rows[3], rows[1]]
        self.assertEqual(compute_dataset_rgb_rms(rows), compute_dataset_rgb_rms(permuted))
        t_a = self.trainer()
        t_b = self.trainer()
        t_a.fit_stage(1, rows)
        t_b.fit_stage(1, permuted)
        self.assertEqual(t_a.native_rgb_rms, t_b.native_rgb_rms)
        for p1, p2 in zip(t_a.adapters[1].parameters(), t_b.adapters[1].parameters()):
            torch.testing.assert_close(p1, p2)
        for p1, p2 in zip(t_a.heads[1].parameters(), t_b.heads[1].parameters()):
            torch.testing.assert_close(p1, p2)
        for p1, p2 in zip(t_a.rgb_token_heads[1].parameters(), t_b.rgb_token_heads[1].parameters()):
            torch.testing.assert_close(p1, p2)

    def test_decoupled_peer_head_and_pure_intrinsic_separation(self):
        cfg = load_config(ROOT / "configs/nyu_flir_2b.yaml")
        cfg["training"].update(smoke_epochs_per_stage=1, reliability_steps=80, grad_accum_steps=2)
        cfg["method"]["ortho_graft"].update(slot_rank=2, adapter_rank=2)
        cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        rows = samples("depth", 23)
        for idx, r in enumerate(rows):
            axis = np.zeros(TinyDecoder.d_model, dtype=np.float32)
            axis[idx % TinyDecoder.d_model] = 1.0
            r["rgb_clean"]["summary"] = axis.copy()
            r["rgb_dark"]["summary"] = (0.8 * axis).astype(np.float32)
            r["rgb_glare"]["summary"] = (0.8 * axis).astype(np.float32)
            r["rgb_local_glare"]["summary"] = (0.85 * axis).astype(np.float32)
            r["aux_clean"]["summary"] = axis.copy()
            r["aux_raw_fault"]["summary"] = (-axis).astype(np.float32)
            r["aux_fault"]["summary"] = (-axis).astype(np.float32)
            r["rgb_clean"]["unimodal_true_prob"] = 0.90
            r["rgb_dark"]["unimodal_true_prob"] = 0.10
            r["rgb_glare"]["unimodal_true_prob"] = 0.10
            r["rgb_local_glare"]["unimodal_true_prob"] = 0.45

        trainer = ArmTrainer(cfg, TinyDecoder(), self.arm, seed=42)
        trainer.fit_stage(1, rows)
        pr_conc, _, pr_int_conc, _, a_conc = trainer.score_pair_components(rows[0]["rgb_clean"], rows[0]["aux_clean"], 1)
        pr_conf, _, pr_int_conf, _, a_conf = trainer.score_pair_components(rows[0]["rgb_clean"], rows[1]["aux_clean"], 1)
        pr_flt, _, pr_int_flt, _, a_flt = trainer.score_pair_components(rows[0]["rgb_clean"], rows[0]["aux_fault"], 1)
        # Pure intrinsic p_rgb_int MUST NOT depend on which peer is paired!
        self.assertAlmostEqual(float(pr_int_conc), float(pr_int_conf), places=6)
        self.assertAlmostEqual(float(pr_int_conc), float(pr_int_flt), places=6)
        self.assertGreater(float(a_conc), float(a_conf))
        self.assertGreater(float(a_conc), float(a_flt))
        self.assertGreater(float(pr_conc), float(pr_conf))
        self.assertGreater(float(pr_conc), float(pr_flt))

        pr_with_fault_3rd, _ = trainer.get_pi_pair(
            rows[0]["rgb_clean"], rows[0]["aux_clean"], 1, extra_peer_summaries=[rows[0]["aux_fault"]["summary"]]
        )
        self.assertGreater(float(pr_conc), float(pr_with_fault_3rd))

        with torch.no_grad():
            trainer.slots[1].u_raw.fill_(50.0)
            trainer.slots[1].v_down.weight.fill_(5.0)
        toks_amplified = trainer.tokens(rows[0]["aux_clean"], 1, 4)
        token_rms = toks_amplified.square().mean(dim=-1).sqrt()
        max_allowed = np.exp(trainer.adapters[1].init_log_rms + trainer.adapters[1].max_log_rms_drift) + 1e-4
        self.assertTrue(bool((token_rms <= max_allowed).all()))

    def test_switches_reach_actual_training_and_evaluation(self):
        rows = samples("depth", 3)
        trainer = self.trainer(use_reliability=False, inject_attention=False, use_ortho=False, token_spatial_reliability=False)
        trainer.fit_stage(1, rows)
        self.assertEqual(len(trainer.backbone.calls), len(rows))
        self.assertTrue(all(call[1] == "none" for call in trainer.backbone.calls))
        pair_scores = trainer.get_pi_pair(rows[0]["rgb_glare"], rows[0]["aux_fault"], 1)
        self.assertEqual(tuple(map(float, pair_scores)), (1, 1))
        self.assertEqual(trainer.get_token_pi_pair(rows[0]["rgb_glare"], rows[0]["aux_fault"], 1, 4), (None, None, None))
        trainer.fit_stage(2, samples("thermal", 4))
        self.assertEqual(trainer.slots[2].occupied_q.numel(), 0)
        b4 = self.trainer(use_slot=False, use_ortho=False, shared_resampler=True)
        b4.fit_stage(1, rows)
        saved = b4.adapters[1].up_proj.weight.detach().clone()
        b4.fit_stage(2, samples("thermal", 4))
        self.assertIs(b4.adapters[1], b4.adapters[2])
        self.assertFalse(torch.equal(saved, b4.adapters[1].up_proj.weight))
        self.assertIsNone(b4.slots[2])

    def test_registry_route_dispatch_and_paired_rng(self):
        rows = samples("depth", 7)
        original_rng = torch.get_rng_state()
        for plan in resolve_arms(self.cfg):
            if plan["name"] == "B0":
                continue
            model = self.trainer(**plan)
            model.fit_stage(1, rows)
            n_adapt_steps = model.calibration_reports[1]["n_adapt"]
            for _, mode, _, _ in model.backbone.calls[:n_adapt_steps]:
                self.assertEqual(mode, plan["routing_mode"])
            score_rgb, score_aux = model.get_pi_pair(rows[0]["rgb_clean"], rows[0]["aux_clean"], 1)
            if plan["name"] == "B2":
                self.assertAlmostEqual(float(score_rgb), rows[0]["rgb_clean"]["b2_pi"])
            if plan["name"] == "B3":
                self.assertEqual((float(score_rgb), float(score_aux)), (1.0, 1.0))
        self.assertTrue(torch.equal(original_rng, torch.get_rng_state()))
        self.cfg["method"]["dormancy"]["matryoshka_shell_prob"] = 1.0
        enabled, disabled = self.trainer(), self.trainer(use_dormancy=False)
        enabled.fit_stage(1, rows)
        disabled.fit_stage(1, rows)
        self.assertEqual(enabled.backbone.calls, disabled.backbone.calls)

    def test_incomplete_fit_cannot_be_reused(self):
        rows = samples("depth", 3)
        trainer = self.trainer()
        rows[0]["rgb_clean"]["unimodal_true_prob"] = float("nan")
        with self.assertRaises(ValueError):
            trainer.fit_stage(1, rows)
        with self.assertRaises(RuntimeError):
            trainer.tokens(rows[0]["aux_clean"], 1, 4)
        with self.assertRaises(RuntimeError):
            trainer.fit_stage(1, rows)

    def test_scalar_mode_skips_token_heads_and_self_collapse_ranking(self):
        import copy
        from src.backbone.attention_backend import sdpa_log_reliability_context
        from src.coordination.reliability import DescriptorStandardizer, extract_2d_token_reliability_descriptors
        from src.extensions.dormancy import DormantShellRouter
        from src.sensors import ReliabilityHead
        from src.training.calibration import _build_self_collapsed_2d_token_pairs, _optimize_token_head_mil

        # 1.  scalar mode must NOT instantiate or fit token heads/standardizers
        rows = samples("depth", 19)
        scalar_trainer = self.trainer(
            spatial_pool_2d=False,
            token_spatial_reliability=False,
            weighted_shell_pool=False,
            gate_deepstack_tokenwise=False,
        )
        scalar_trainer.fit_stage(1, rows)
        self.assertIsNone(scalar_trainer.rgb_token_heads[1])
        self.assertIsNone(scalar_trainer.aux_token_heads[1])
        self.assertIsNone(scalar_trainer.rgb_token_stds[1])
        self.assertIsNone(scalar_trainer.aux_token_stds[1])

        # 2. Fail-closed DormantShellRouter when intrinsic/peer arguments omitted under fault_safe_utility
        router = DormantShellRouter.from_config(
            self.cfg["method"]["dormancy"], numerical_eps=self.cfg["method"]["log_reliability"]["numerical_eps"]
        )
        router.calibrate_quantile_threshold(np.array([0.05, 0.10], dtype=np.float32))
        router.calibrate_utility_threshold(np.array([0.04, 0.08], dtype=np.float32))
        v = np.ones(8, dtype=np.float32)
        with self.assertRaises(ValueError):
            router.should_wake(v, v, 0.8)
        with self.assertRaises(ValueError):
            router.route_sensor(np.ones((4, 8), dtype=np.float32), v, v, 0.8, enabled=True)

        # 3. Weighted shell pooling also suppresses low-weight patches in query-attention branch
        graft = self.cfg["method"]["ortho_graft"]
        adapter = ModalityResidualAdapter(
            8, 8, 2, 4, 2, native_rgb_rms=1.0, query_init_std=0.05,
            max_log_rms_drift=graft["max_log_rms_drift"], max_attn_mix=0.5,
        )
        with torch.no_grad():
            adapter.attn_mix.fill_(2.0)  # strong positive query-attention contribution
            adapter.shell_queries.fill_(1.0)
        patches = torch.ones((16, 8), dtype=torch.float32)
        patches[:8] = -5.0  # first half is corrupted spike block
        w_suppress = torch.tensor([1e-6] * 8 + [1.0] * 8, dtype=torch.float32)
        out_weighted = adapter(patches, 2, spatial_pool_2d=True, token_grid_thw=(1, 4, 4), patch_weights=w_suppress)
        self.assertTrue(bool((out_weighted > 0.5).all()))

        # 4. Self-supervised local 2D collapse ranking prevents t_bag=0.50 constant collapse
        rng = np.random.default_rng(77)
        rich_patches = torch.from_numpy(rng.normal(0.0, 1.0, size=(16, 16)).astype(np.float32))
        rich_desc = extract_2d_token_reliability_descriptors(rich_patches.numpy(), (1, 4, 4))
        half_grid = rich_patches.numpy().reshape(4, 4, 16).copy()
        half_grid[:, 2:, :] = 3.0  # right half collapsed to constant glare veil
        half_desc = extract_2d_token_reliability_descriptors(half_grid.reshape(16, 16), (1, 4, 4))
        tstd = DescriptorStandardizer.fit(np.vstack([rich_desc, half_desc]), min_std=0.01)
        clean_bundle = {"embeds": rich_patches, "token_grid_thw": (1, 4, 4), "token_desc": rich_desc}
        cpair = _build_self_collapsed_2d_token_pairs(
            clean_bundle,
            "embeds",
            tstd,
            modality="aux",
            seed_tag="unit:0",
            noise_std=float(self.cfg["method"]["counterfactual_dream"]["token_self_collapse_noise_std"]),
            min_scale=float(self.cfg["method"]["counterfactual_dream"]["token_collapse_min_scale"]),
            eps=float(self.cfg["method"]["log_reliability"]["numerical_eps"]),
            use_patch_physics=False,
            base_dim=int(self.cfg["method"]["log_reliability"]["token_descriptor_dim"]),
            phys_dim=int(self.cfg["method"]["log_reliability"]["patch_physics_descriptor_dim"]),
        )
        self.assertIsNotNone(cpair)
        cfg_mil = copy.deepcopy(self.cfg)
        cfg_mil["training"]["reliability_steps"] = 120
        torch.manual_seed(42)
        tok_head = ReliabilityHead(4, 16, 0.001)
        _optimize_token_head_mil(
            tok_head,
            [tstd.transform(rich_desc), tstd.transform(half_desc)],
            [0.92, 0.50],
            cfg_mil,
            contrast_pairs=[cpair],
        )
        with torch.no_grad():
            pred_half = tok_head(torch.from_numpy(tstd.transform(half_desc))).reshape(4, 4)
            intact_mean = float(pred_half[:, :2].mean())
            glared_mean = float(pred_half[:, 2:].mean())
        self.assertGreater(intact_mean, glared_mean + 0.15)

        # 5. Causal mask in identity-SDPA record_attn_mass branch records exact decision-row attention mass
        q_t = torch.ones((1, 2, 4, 8), dtype=torch.float32)
        k_t = torch.ones((1, 2, 4, 8), dtype=torch.float32)
        v_t = torch.ones((1, 2, 4, 8), dtype=torch.float32)
        with sdpa_log_reliability_context(
            modality_spans={0: (0, 2), 1: (2, 3)},
            precisions=torch.ones((1, 2)),
            layer_gamma=1.25,
            ref_span_tokens=4,
            min_eps=0.001,
            record_attn_mass=True,
            enabled=False,
        ) as attn_diag:
            _ = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        self.assertAlmostEqual(attn_diag.modality_attn_mass[0], 0.5, places=5)
        self.assertAlmostEqual(attn_diag.modality_attn_mass[1], 0.25, places=5)

    def test_cuda_like_0d_scalar_tensors_in_fit_router_and_utility(self):
        from src.extensions.dormancy import compute_fault_safe_utility
        from src.training.calibration import fit_router

        class _CudaLikeScalar:
            def __init__(self, val: float) -> None:
                self._val = float(val)

            def __float__(self) -> float:
                return self._val

            def __array__(self, dtype=None):
                raise TypeError("can't convert cuda:0 device type tensor to numpy")

        ag, ps, ut = compute_fault_safe_utility(
            _CudaLikeScalar(0.25), _CudaLikeScalar(0.90), _CudaLikeScalar(0.80), _CudaLikeScalar(0.40), 0.5
        )
        self.assertAlmostEqual(ag, 0.75 + 0.25 * 0.80, places=6)
        self.assertAlmostEqual(ps, 0.90, places=6)
        self.assertGreater(ut, 0.0)

        rows = samples("depth", 33)
        router = fit_router(
            rows,
            self.cfg["method"]["dormancy"],
            numerical_eps=1e-6,
            score_components_fn=lambda _r, _a: (
                _CudaLikeScalar(0.8),
                _CudaLikeScalar(0.85),
                _CudaLikeScalar(0.82),
                _CudaLikeScalar(0.88),
                _CudaLikeScalar(0.95),
            ),
            rgb_token_quantile_fn=lambda _r: _CudaLikeScalar(0.75),
        )
        self.assertGreater(router.active_threshold, 0.0)

    def test_disjoint_calibration_7d_patch_descriptors_and_quantile_wake(self):
        import copy
        from src.coordination.reliability import DescriptorStandardizer, extract_aligned_patch_physics_descriptors
        from src.extensions.dormancy import DormantShellRouter
        from src.sensors import ReliabilityHead
        from src.training.calibration import (
            PlattOutcomeCalibrator,
            _build_self_collapsed_2d_token_pairs,
            _optimize_token_head_mil,
            effective_token_descriptors,
            split_stage_train_and_calibration,
        )

        # 1. Disjoint adaptation vs calibration split (zero sample_id overlap, fail-closed on N < 4)
        rows = samples("depth", 51)
        with self.assertRaises(ValueError):
            split_stage_train_and_calibration(
                rows[:3], enabled=True, split_fraction=0.20, min_samples=2, seed=42, stage=1
            )
        adapt_r, calib_r, is_disjoint = split_stage_train_and_calibration(
            rows, enabled=True, split_fraction=0.25, min_samples=2, seed=42, stage=1
        )
        self.assertTrue(is_disjoint)
        self.assertTrue({r["sample_id"] for r in adapt_r}.isdisjoint({r["sample_id"] for r in calib_r}))

        # 2. Monotone Platt calibrator + clean-anchored bounded log-odds sharpening expands [0.23, 0.67]
        raw_s = np.array([0.21, 0.23, 0.25, 0.65, 0.67, 0.69], dtype=np.float32)
        targ_y = np.array([0.05, 0.06, 0.08, 0.88, 0.90, 0.92], dtype=np.float32)
        cal = PlattOutcomeCalibrator.fit(
            raw_s,
            targ_y,
            clean_raw_scores=np.array([0.65, 0.67, 0.69], dtype=np.float32),
            cal_cfg=self.cfg["method"]["log_reliability"]["calibration"],
            min_precision_eps=0.001,
            numerical_eps=1e-6,
            fit_platt=True,
            sharpen_enabled=True,
        )
        self.assertGreater(cal.slope, 0.0)
        self.assertIn("ece", cal.report["after"])
        routed = cal.apply_torch(torch.from_numpy(raw_s)).numpy()
        self.assertTrue(np.all(np.diff(routed) >= -1e-7))  # strictly monotone order-preserving
        self.assertLess(float(routed[1]), 0.12)
        self.assertGreater(float(routed[4]), 0.80)

        # 3. Pre-ViT patch physics separates local glare even when post-ViT features are 100% homogenized!
        rng = np.random.default_rng(109)
        homogenized_feats = torch.ones((16, 16), dtype=torch.float32) * 0.5  # post-ViT wiped out spatial difference
        postvit_desc = extract_2d_token_reliability_descriptors(homogenized_feats.numpy(), (1, 4, 4))
        clean_pix = rng.uniform(0.10, 0.70, size=(4, 4, 8, 8, 3)).astype(np.float32)
        glared_pix = clean_pix.copy()
        glared_pix[:, 2:, :, :, :] = 0.95  # right half washed out by smooth local glare
        phys_cfg = self.cfg["method"]["log_reliability"]["patch_physics"]
        dream_cfg = self.cfg["method"]["counterfactual_dream"]
        eps_val = float(self.cfg["method"]["log_reliability"]["numerical_eps"])
        clean_phys = extract_aligned_patch_physics_descriptors(
            clean_pix.reshape(16, 8, 8, 3), (1, 4, 4), eps=eps_val, **phys_cfg
        )
        glared_phys = extract_aligned_patch_physics_descriptors(
            glared_pix.reshape(16, 8, 8, 3), (1, 4, 4), eps=eps_val, **phys_cfg
        )
        b_clean = {
            "embeds": homogenized_feats,
            "token_grid_thw": (1, 4, 4),
            "token_pixel_blocks": clean_pix.reshape(16, 8, 8, 3),
            "token_desc": postvit_desc,
            "patch_phys_desc": clean_phys,
        }
        b_glared = {
            "embeds": homogenized_feats,
            "token_grid_thw": (1, 4, 4),
            "token_pixel_blocks": glared_pix.reshape(16, 8, 8, 3),
            "token_desc": postvit_desc,
            "patch_phys_desc": glared_phys,
        }
        base_tok_dim = int(self.cfg["method"]["log_reliability"]["token_descriptor_dim"])
        phys_tok_dim = int(self.cfg["method"]["log_reliability"]["patch_physics_descriptor_dim"])
        d_clean_7d = effective_token_descriptors(
            b_clean, modality="rgb", use_patch_physics=True, base_dim=base_tok_dim, phys_dim=phys_tok_dim
        )
        d_glare_7d = effective_token_descriptors(
            b_glared, modality="rgb", use_patch_physics=True, base_dim=base_tok_dim, phys_dim=phys_tok_dim
        )
        self.assertEqual(d_clean_7d.shape, (16, 7))
        tstd7 = DescriptorStandardizer.fit(np.vstack([d_clean_7d, d_glare_7d]), min_std=0.01)
        cpair0 = _build_self_collapsed_2d_token_pairs(
            b_clean,
            "embeds",
            tstd7,
            modality="rgb",
            seed_tag="phys:0",
            noise_std=float(dream_cfg["token_self_collapse_noise_std"]),
            min_scale=float(dream_cfg["token_collapse_min_scale"]),
            eps=eps_val,
            use_patch_physics=True,
            base_dim=base_tok_dim,
            phys_dim=phys_tok_dim,
            phys_cfg=phys_cfg,
            phys_high_q=float(dream_cfg["patch_physics_collapse_high_q"]),
        )
        cpair1 = _build_self_collapsed_2d_token_pairs(
            b_clean,
            "embeds",
            tstd7,
            modality="rgb",
            seed_tag="phys:3",
            noise_std=float(dream_cfg["token_self_collapse_noise_std"]),
            min_scale=float(dream_cfg["token_collapse_min_scale"]),
            eps=eps_val,
            use_patch_physics=True,
            base_dim=base_tok_dim,
            phys_dim=phys_tok_dim,
            phys_cfg=phys_cfg,
            phys_high_q=float(dream_cfg["patch_physics_collapse_high_q"]),
        )
        cfg_mil = copy.deepcopy(self.cfg)
        cfg_mil["training"]["reliability_steps"] = 140
        torch.manual_seed(42)
        head7 = ReliabilityHead(7, 16, 0.001)
        _optimize_token_head_mil(
            head7,
            [tstd7.transform(d_clean_7d), tstd7.transform(d_glare_7d)],
            [0.92, 0.50],
            cfg_mil,
            contrast_pairs=[p for p in (cpair0, cpair1) if p is not None],
        )
        with torch.no_grad():
            pred7 = head7(torch.from_numpy(tstd7.transform(d_glare_7d))).reshape(4, 4)
            self.assertGreater(float(pred7[:, :2].mean()), float(pred7[:, 2:].mean()) + 0.15)

        # 4. q25 worst-patch wake wakes on half-frame glare (high global p_rgb_int=0.72, low q25=0.12)
        #    while STILL blocking wake when auxiliary stream is unsafe (p_aux_safe < 0.35)!
        router = DormantShellRouter.from_config(self.cfg["method"]["dormancy"], numerical_eps=1e-6)
        router.calibrate_quantile_threshold(np.array([0.04, 0.08], dtype=np.float32))
        router.calibrate_utility_threshold(np.array([0.10, 0.18], dtype=np.float32))
        v = np.ones(8, dtype=np.float32)
        with self.assertRaises(ValueError):
            router.evaluate(v, v, pi_rgb_fused=0.72, p_rgb_int=0.72, p_aux_int=0.88, a_aux=0.85, q_rgb_low=None)
        # Degenerate zero-norm summary vector MUST fail closed rather than fabricating max surprise
        with self.assertRaisesRegex(ValueError, "zero-norm"):
            router.compute_cross_modal_surprise(v, np.zeros(8, dtype=np.float32))
        ev_wake = router.evaluate(
            v, v, pi_rgb_fused=0.72, p_rgb_int=0.72, p_aux_int=0.88, a_aux=0.85, q_rgb_low=0.12
        )
        self.assertTrue(ev_wake.awake)
        self.assertEqual(ev_wake.wake_reason, "wake_rgb_degraded")
        ev_unsafe = router.evaluate(
            v, v, pi_rgb_fused=0.72, p_rgb_int=0.72, p_aux_int=0.10, a_aux=0.15, q_rgb_low=0.12
        )
        self.assertFalse(ev_unsafe.awake)
        self.assertEqual(ev_unsafe.wake_reason, "dormant_aux_unsafe")

    def test_group_disjoint_bag_platt_and_qwen_patchify_inverse(self):
        from src.coordination.reliability import (
            align_scorer_mask_to_token_blocks_np,
            reconstruct_processor_aligned_pixel_blocks,
        )
        from src.training.calibration import PlattOutcomeCalibrator, split_stage_train_and_calibration

        # 1. Connected scene/video group disjointness in adaptation vs calibration partition
        grouped_rows = [
            {"sample_id": f"flir-{i}", "group_id": f"g-{i // 2}", "group_ids": {"video_id": f"vid-{i // 2}"}}
            for i in range(6)
        ]
        ad_g, ca_g, ok_g = split_stage_train_and_calibration(
            grouped_rows,
            enabled=True,
            split_fraction=0.34,
            min_samples=2,
            seed=42,
            stage=2,
            require_group_disjoint=True,
        )
        self.assertTrue(ok_g)
        self.assertTrue(
            {r["group_ids"]["video_id"] for r in ad_g}.isdisjoint({r["group_ids"]["video_id"] for r in ca_g})
        )
        single_group = [
            {"sample_id": f"flir-{i}", "group_id": "g-only", "group_ids": {"video_id": "vid-only"}}
            for i in range(6)
        ]
        with self.assertRaises(ValueError):
            split_stage_train_and_calibration(
                single_group,
                enabled=True,
                split_fraction=0.34,
                min_samples=2,
                seed=42,
                stage=2,
                require_group_disjoint=True,
            )
        # Real-scale splits (N >= 16) unconditionally forbid row-level fallback even if require_group_disjoint=False
        single_group_16 = [
            {"sample_id": f"flir-{i:02d}", "group_id": "g-only", "group_ids": {"video_id": "vid-only"}}
            for i in range(16)
        ]
        with self.assertRaises(ValueError):
            split_stage_train_and_calibration(
                single_group_16,
                enabled=True,
                split_fraction=0.20,
                min_samples=2,
                seed=42,
                stage=2,
                require_group_disjoint=False,
                min_mandatory_group_samples=16,
            )

        # 2. Bag-consistent token Platt fitting: zero Jensen gap & separate routed_after
        cal_cfg = self.cfg["method"]["log_reliability"]["calibration"]
        tok_bags = [
            np.array([0.18, 0.22, 0.24, 0.20], dtype=np.float32),
            np.array([0.21, 0.23, 0.62, 0.66], dtype=np.float32),
            np.array([0.64, 0.68, 0.70, 0.72], dtype=np.float32),
            np.array([0.66, 0.70, 0.73, 0.75], dtype=np.float32),
        ]
        bag_y = np.array([0.06, 0.48, 0.90, 0.93], dtype=np.float32)
        tok_cal = PlattOutcomeCalibrator.fit_token_bags(
            tok_bags,
            bag_y,
            clean_raw_token_bags=tok_bags[2:],
            cal_cfg=cal_cfg,
            min_precision_eps=0.001,
            numerical_eps=1e-6,
            fit_platt=True,
            sharpen_enabled=True,
            layer_gamma=1.25,
        )
        self.assertEqual(tok_cal.report["granularity"], "token_via_bag_mean_bce")
        self.assertIn("platt_after", tok_cal.report)
        self.assertIn("routed_after", tok_cal.report)
        self.assertIn("sdpa_log_bias_q05_q95_span_nats", tok_cal.report)
        self.assertAlmostEqual(tok_cal.report["theoretical_routed_bounds"][0], 0.075327, places=5)
        self.assertAlmostEqual(tok_cal.report["theoretical_routed_bounds"][1], 0.998487, places=5)
        routed_half = tok_cal.apply_torch(torch.from_numpy(tok_bags[1])).numpy()
        self.assertLess(float(np.quantile(routed_half, 0.25)), 0.15)
        self.assertGreater(float(np.quantile(routed_half, 0.75)), 0.65)

        # 3. Exact Qwen3-VL 9-D processor patchify + temporal_patch_size=2 + merge=2 + normalize inverse
        rng = np.random.default_rng(2026)
        t_tok, h_tok, w_tok, m, p_sz, t_p, ch = 1, 3, 5, 2, 14, 2, 3
        h_px, w_px = h_tok * m * p_sz, w_tok * m * p_sz
        # Non-symmetric RGB frame with distinct coordinates so any transposed axis would produce >0.2 error
        yy = np.linspace(0.05, 0.95, h_px, dtype=np.float32)[:, None, None]
        xx = np.linspace(0.08, 0.92, w_px, dtype=np.float32)[None, :, None]
        orig_hwc = np.clip(
            np.concatenate([yy + 0.0 * xx, xx + 0.0 * yy, 0.5 * (yy + xx)], axis=-1)
            + rng.uniform(-0.02, 0.02, size=(h_px, w_px, ch)).astype(np.float32),
            0.0,
            1.0,
        )
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        norm_hwc = (orig_hwc - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
        # Forward HuggingFace Qwen2VL/Qwen3VL patchification:
        # [T*t_p, C, H_px, W_px] -> reshape(T, t_p, C, h_tok, m, p_sz, w_tok, m, p_sz) -> transpose(0,3,6,4,7,2,1,5,8)
        frames_tchw = np.repeat(norm_hwc.transpose(2, 0, 1)[None, ...], t_tok * t_p, axis=0)
        patches_9d = frames_tchw.reshape(t_tok, t_p, ch, h_tok, m, p_sz, w_tok, m, p_sz)
        flat_pv = patches_9d.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(
            t_tok * (h_tok * m) * (w_tok * m), ch * t_p * p_sz * p_sz
        )
        recovered = reconstruct_processor_aligned_pixel_blocks(
            torch.from_numpy(flat_pv),
            torch.tensor([[t_tok, h_tok * m, w_tok * m]]),
            (t_tok, h_tok, w_tok),
            spatial_merge_size=m,
            vision_patch_size=p_sz,
            temporal_patch_size=t_p,
            vision_in_channels=ch,
            do_normalize=True,
            image_mean=mean,
            image_std=std,
        )
        gt_blocks = orig_hwc.reshape(h_tok, m * p_sz, w_tok, m * p_sz, ch).transpose(0, 2, 1, 3, 4).reshape(
            h_tok * w_tok, m * p_sz, m * p_sz, ch
        )
        self.assertLess(float(np.max(np.abs(recovered - gt_blocks))), 1e-6)

        # Shape/layout mismatch MUST fail closed with RuntimeError (zero silent fallback!)
        with self.assertRaises(RuntimeError):
            reconstruct_processor_aligned_pixel_blocks(
                torch.from_numpy(flat_pv[:-1]),
                torch.tensor([[t_tok, h_tok * m, w_tok * m]]),
                (t_tok, h_tok, w_tok),
                spatial_merge_size=m,
                vision_patch_size=p_sz,
                temporal_patch_size=t_p,
                vision_in_channels=ch,
                do_normalize=True,
                image_mean=mean,
                image_std=std,
            )

        # 4. Scorer mask alignment shares exact processor block canvas
        mask_raw = np.zeros((100, 140), dtype=np.float32)
        mask_raw[:, 70:] = 1.0
        aligned_mask = align_scorer_mask_to_token_blocks_np(mask_raw, (1, 3, 4), block_hw=(m * p_sz, m * p_sz))
        self.assertEqual(aligned_mask.shape, (3, 4))
        self.assertLess(float(np.max(aligned_mask[:, :2])), 0.05)
        self.assertGreater(float(np.min(aligned_mask[:, 2:])), 0.95)

    def test_modality_asymmetric_rgb7d_aux4d_isolation_and_guards(self):
        import copy
        from src.training.calibration import effective_token_descriptors

        class _PoisonAuxPhysics:
            """Raises immediately if auxiliary stream ever reads cached patch physics or pixel blocks."""

            def __array__(self, dtype=None):
                raise AssertionError("Auxiliary stream illegally accessed cached patch physics / pixel blocks!")

        asym_cfg = load_config(ROOT / "configs/nyu_flir_2b.yaml", profile="2b_asym", strict_paths=True)
        asym_cfg["training"].update(smoke_epochs_per_stage=1, reliability_steps=3, grad_accum_steps=2)
        asym_cfg["method"]["ortho_graft"].update(slot_rank=2, adapter_rank=2)
        asym_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        asym_arm = resolve_arms(asym_cfg)[-1]
        self.assertTrue(asym_arm["use_patch_physics_rgb"])
        self.assertFalse(asym_arm["use_patch_physics_aux"])
        self.assertEqual(asym_arm["rgb_token_descriptor_dim"], 7)
        self.assertEqual(asym_arm["aux_token_descriptor_dim"], 4)
        self.assertEqual(asym_arm["wake_need_mode"], "global_mean")

        tr = ArmTrainer(asym_cfg, TinyDecoder(), asym_arm, seed=42)
        s1_rows = samples("depth", 101)
        s2_rows = samples("thermal", 202)
        for dataset in (s1_rows, s2_rows):
            for row in dataset:
                for ak in ("aux_clean", "aux_raw_fault", "aux_fault"):
                    row[ak]["patch_phys_desc"] = _PoisonAuxPhysics()
                    row[ak]["token_pixel_blocks"] = _PoisonAuxPhysics()

        tr.fit_stage(1, s1_rows)
        tr.fit_stage(2, s2_rows)

        for st in (1, 2):
            self.assertEqual(tr.rgb_token_stds[st].mean.shape, (7,))
            self.assertEqual(tr.aux_token_stds[st].mean.shape, (4,))
            self.assertEqual(tr.rgb_token_heads[st].net[0].in_features, 7)
            self.assertEqual(tr.aux_token_heads[st].net[0].in_features, 4)
            rep = tr.calibration_reports[st]
            self.assertEqual(rep["descriptor_schema"]["rgb_token_dim"], 7)
            self.assertEqual(rep["descriptor_schema"]["aux_token_dim"], 4)
            self.assertTrue(rep["descriptor_schema"]["use_patch_physics_rgb"])
            self.assertFalse(rep["descriptor_schema"]["use_patch_physics_aux"])
            self.assertEqual(rep["heads"]["rgb_token"]["input_descriptor_dim"], 7)
            self.assertEqual(rep["heads"]["aux_token"]["input_descriptor_dim"], 4)
            self.assertGreater(
                rep["branch_param_counts"]["rgb_token_head"],
                rep["branch_param_counts"]["aux_token_head"],
            )
            rgb_tok, aux_raw, aux_pool = tr.get_token_pi_pair(s1_rows[0]["rgb_clean"], s1_rows[0]["aux_clean"], st, 4)
            self.assertEqual(rgb_tok.shape, (4,))
            self.assertEqual(aux_raw.shape, (4,))
            self.assertEqual(aux_pool.shape, (4,))

        # Fail-closed checks on RGB missing physics, grid mismatch, token count mismatch, and invalid modality
        good_rgb = copy.deepcopy(s1_rows[0]["rgb_clean"])
        with self.assertRaises(ValueError):
            effective_token_descriptors(good_rgb, modality="lidar", use_patch_physics=True, base_dim=4, phys_dim=3)
        no_phys = copy.deepcopy(good_rgb)
        no_phys.pop("patch_phys_desc")
        with self.assertRaises(ValueError):
            effective_token_descriptors(no_phys, modality="rgb", use_patch_physics=True, base_dim=4, phys_dim=3)
        bad_grid = copy.deepcopy(good_rgb)
        bad_grid["token_grid_thw"] = (1, 1, 3)
        with self.assertRaises(ValueError):
            effective_token_descriptors(bad_grid, modality="rgb", use_patch_physics=True, base_dim=4, phys_dim=3)
        bad_phys_len = copy.deepcopy(good_rgb)
        bad_phys_len["patch_phys_desc"] = good_rgb["patch_phys_desc"][:-1]
        with self.assertRaises(ValueError):
            effective_token_descriptors(bad_phys_len, modality="rgb", use_patch_physics=True, base_dim=4, phys_dim=3)

        # Proportional `p_aux_safe` safety envelope on dormant shell `patch_weights` caps max <= p_aux_safe
        # WHILE preserving exact intra-frame good-vs-bad spatial patch avoidance inside ModalityResidualAdapter!
        from src.extensions.dormancy import apply_proportional_safety_envelope_np

        raw_w_np = np.array([0.08] * 8 + [0.85] * 8, dtype=np.float32)
        env_w_np = apply_proportional_safety_envelope_np(raw_w_np, cap=0.06, min_eps=0.001)
        self.assertLessEqual(float(np.max(env_w_np)), 0.06 + 1e-7)
        self.assertAlmostEqual(float(env_w_np[8] / env_w_np[0]), float(0.85 / 0.08), places=3)

        graft = asym_cfg["method"]["ortho_graft"]
        shell_adapter = ModalityResidualAdapter(
            8, 8, 2, 4, 2, native_rgb_rms=1.0, query_init_std=0.05,
            max_log_rms_drift=graft["max_log_rms_drift"], max_attn_mix=0.5,
        )
        with torch.no_grad():
            shell_adapter.attn_mix.fill_(1.5)
            shell_adapter.shell_queries.fill_(0.5)
        mixed_patches = torch.ones((16, 8), dtype=torch.float32)
        mixed_patches[:8] = -5.0  # first half is corrupted spike block
        out_unscaled = shell_adapter(
            mixed_patches, 2, spatial_pool_2d=True, token_grid_thw=(1, 4, 4),
            patch_weights=torch.from_numpy(raw_w_np),
        )
        out_env_scaled = shell_adapter(
            mixed_patches, 2, spatial_pool_2d=True, token_grid_thw=(1, 4, 4),
            patch_weights=torch.from_numpy(env_w_np),
        )
        torch.testing.assert_close(out_unscaled, out_env_scaled, atol=1e-5, rtol=1e-5)

    def test_torch_numpy_safety_envelope_three_way_calib_eval_and_p2f_baseline(self):
        from src.config import load_octosense_config
        from src.experiments.registry import resolve_octosense_arms
        from src.extensions.dormancy import (
            apply_proportional_safety_envelope_np,
            apply_proportional_safety_envelope_torch,
        )
        from src.training.calibration import split_stage_train_calibration_and_eval

        # 1. Exact Torch vs NumPy proportional safety envelope equivalence (including < min_eps boundary elements)
        rng = np.random.default_rng(2026)
        for cap_val in (0.0002, 0.04, 0.35, 0.95):
            vec_np = rng.uniform(0.0, 1.0, size=(24,)).astype(np.float32)
            vec_np[:4] = np.array([0.0, 1e-5, 5e-4, 1e-3], dtype=np.float32)
            res_np = apply_proportional_safety_envelope_np(vec_np, cap=cap_val, min_eps=0.001)
            res_th = apply_proportional_safety_envelope_torch(
                torch.from_numpy(vec_np), cap=cap_val, min_eps=0.001
            ).numpy()
            self.assertTrue(np.allclose(res_np, res_th, atol=1e-6, rtol=1e-6))
            self.assertLessEqual(float(np.max(res_np)), max(0.001, cap_val) + 1e-6)
            self.assertGreaterEqual(float(np.min(res_np)), 0.001 - 1e-7)

        # 2. 3-way group-disjoint adapt / calib_fit / calib_eval split + out-of-sample heldout_calib_eval
        grouped_rows = []
        for bag_idx in range(10):
            base_pair = samples("depth", 500 + bag_idx)
            for sub_idx, r in enumerate(base_pair):
                rc = dict(r)
                rc["sample_id"] = f"octo_s1_{bag_idx:02d}_{sub_idx}"
                rc["group_id"] = f"bag_{bag_idx:02d}"
                rc["group_ids"] = {"sequence_id": f"bag_{bag_idx:02d}"}
                grouped_rows.append(rc)

        ad_r, cf_r, ce_r, ok_3way = split_stage_train_calibration_and_eval(
            grouped_rows,
            enabled=True,
            split_fraction=0.40,
            eval_split_fraction=0.20,
            min_samples=2,
            seed=42,
            stage=1,
            require_group_disjoint=True,
            min_mandatory_group_samples=8,
        )
        self.assertTrue(ok_3way)
        g_ad = {r["group_id"] for r in ad_r}
        g_cf = {r["group_id"] for r in cf_r}
        g_ce = {r["group_id"] for r in ce_r}
        self.assertTrue(g_ad.isdisjoint(g_cf))
        self.assertTrue(g_ad.isdisjoint(g_ce))
        self.assertTrue(g_cf.isdisjoint(g_ce))
        self.assertEqual(len(ad_r) + len(cf_r) + len(ce_r), len(grouped_rows))

        octo_cfg = load_octosense_config()
        octo_cfg["training"].update(full_epochs_per_stage=1, reliability_steps=3, grad_accum_steps=2)
        octo_cfg["method"]["ortho_graft"].update(slot_rank=2, adapter_rank=2)
        octo_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        octo_cfg["method"]["log_reliability"]["calibration"].update(
            min_samples=2, split_fraction=0.40, eval_split_fraction=0.20
        )
        octo_cfg["octosense_benchmark"]["calibration_pool_mode"] = "internal_stage_split"
        octo_cfg["octosense_benchmark"]["p2f_baseline"]["budget_tokens"] = 3
        octo_arms = {a["name"]: a for a in resolve_octosense_arms(octo_cfg)}

        m1_tr = ArmTrainer(octo_cfg, TinyDecoder(), octo_arms["M1"], seed=42)
        m1_tr.fit_stage(1, grouped_rows)
        rep_s1 = m1_tr.calibration_reports[1]
        self.assertTrue(rep_s1["three_way_group_disjoint"])
        self.assertGreater(float(rep_s1["native_rgb_rms"]), 0.0)
        self.assertIn("heldout_calib_eval", rep_s1)
        self.assertIn("heldout_wake_eval", rep_s1)
        for wake_key in (
            "clean_wake_rate",
            "degraded_wake_rate",
            "raw_fault_false_wake_rate",
            "feat_fault_false_wake_rate",
            "all_fault_false_wake_rate",
        ):
            self.assertIn(wake_key, rep_s1["heldout_wake_eval"])
            self.assertGreaterEqual(float(rep_s1["heldout_wake_eval"][wake_key]), 0.0)
            self.assertLessEqual(float(rep_s1["heldout_wake_eval"][wake_key]), 1.0)
        self.assertGreaterEqual(rep_s1["n_calib_eval"], 2)
        self.assertIn("routed_after", rep_s1["heldout_calib_eval"]["rgb"])
        self.assertIn("routed_after", rep_s1["heldout_calib_eval"]["aux"])
        self.assertIn("routed_after", rep_s1["heldout_calib_eval"]["rgb_token"])
        self.assertIn("routed_after", rep_s1["heldout_calib_eval"]["aux_token"])

        # 3. Equal-budget `B5_P2F` external pruning baseline trains aux token scorer and prunes in 2D raster order
        p2f_tr = ArmTrainer(octo_cfg, TinyDecoder(), octo_arms["B5_P2F"], seed=42)
        p2f_tr.fit_stage(1, grouped_rows)
        pruned_emb, sel_pi, keep_idx = p2f_tr.select_p2f_tokens(grouped_rows[0]["aux_clean"], 1)
        self.assertEqual(pruned_emb.shape, (3, 8))
        self.assertEqual(tuple(sel_pi.shape), (3,))
        self.assertEqual(len(keep_idx), 3)
        self.assertEqual(keep_idx, sorted(keep_idx))
        self.assertEqual(len(set(keep_idx)), 3)
        _, aux_raw_pi, aux_active_pi = p2f_tr.get_token_pi_pair(
            grouped_rows[0]["rgb_clean"], grouped_rows[0]["aux_clean"], 1, 4
        )
        raw_np = aux_active_pi.detach().cpu().numpy()
        top3_raster = sorted(np.argsort(-raw_np, kind="mergesort")[:3].tolist())
        self.assertEqual(keep_idx, top3_raster)
        np.testing.assert_allclose(sel_pi.detach().cpu().numpy(), raw_np[top3_raster], atol=1e-6)

        # Perturbation-free tie-break: 1-ULP higher score at higher index MUST beat lower index
        # (whereas old `score - idx * 1e-7` inverted sub-1e-7 differences!), and exact ties prefer smaller index.
        ulp_up = float(np.nextafter(np.float32(0.5), np.float32(1.0)))
        sub_eps_scores = torch.tensor([0.5, ulp_up, 0.5, 0.2], dtype=torch.float32)
        p2f_tr.p2f_k = 2
        with unittest.mock.patch.object(p2f_tr, "_aux_intrinsic_token_scores_raw", return_value=sub_eps_scores):
            _, sel_tie, idx_tie = p2f_tr.select_p2f_tokens(grouped_rows[0]["aux_clean"], 1)
        self.assertEqual(idx_tie, [0, 1])  # idx 1 (0.5 + 1 ULP) + idx 0 (wins exact tie 0 vs 2), sorted to [0, 1]
        self.assertGreater(float(sel_tie[1]), float(sel_tie[0]))
        self.assertAlmostEqual(float(sel_tie[1]), ulp_up, places=7)

    def test_self_clean_anchor_and_external_calibration_equal_budget(self):
        from src.config import load_octosense_config
        from src.experiments.registry import resolve_octosense_arms
        from src.training.calibration import PlattOutcomeCalibrator

        octo_cfg = load_octosense_config()
        cal_cfg = octo_cfg["method"]["log_reliability"]["calibration"]
        min_eps = float(octo_cfg["method"]["log_reliability"]["min_precision_eps"])
        num_eps = 1.0e-6

        # 1. Sparse-sensor outcome proxy (clean raw ~0.307, corrupt ~0.11):
        #    fixed_clean_anchor inflates clean median to 0.88, whereas self_clean_ref anchors at clean_ref_q.
        rng = np.random.default_rng(313)
        clean_raw = np.clip(rng.normal(loc=0.307, scale=0.025, size=32), 0.15, 0.50).astype(np.float32)
        corrupt_raw = np.clip(rng.normal(loc=0.110, scale=0.025, size=32), 0.02, 0.25).astype(np.float32)
        raw_scores = np.concatenate([clean_raw, corrupt_raw], axis=0)
        targets = np.concatenate([np.full(32, 0.307, dtype=np.float32), np.full(32, 0.10, dtype=np.float32)], axis=0)

        cal_fixed = PlattOutcomeCalibrator.fit(
            raw_scores,
            targets,
            clean_raw_scores=clean_raw,
            cal_cfg=cal_cfg,
            min_precision_eps=min_eps,
            numerical_eps=num_eps,
            fit_platt=True,
            sharpen_enabled=True,
            anchor_mode="fixed_clean_anchor",
        )
        cal_self = PlattOutcomeCalibrator.fit(
            raw_scores,
            targets,
            clean_raw_scores=clean_raw,
            cal_cfg=cal_cfg,
            min_precision_eps=min_eps,
            numerical_eps=num_eps,
            fit_platt=True,
            sharpen_enabled=True,
            anchor_mode="self_clean_ref",
        )
        rep_fixed = cal_fixed.report
        rep_self = cal_self.report
        med_clean_raw_t = torch.tensor([float(np.median(clean_raw))], dtype=torch.float32)
        med_corrupt_raw_t = torch.tensor([float(np.median(corrupt_raw))], dtype=torch.float32)

        self.assertEqual(rep_fixed["anchor_mode"], "fixed_clean_anchor")
        self.assertEqual(rep_fixed["clean_anchor_source"], "configured_fixed_clean_anchor")
        self.assertAlmostEqual(float(rep_fixed["effective_clean_anchor"]), 0.88, places=6)
        self.assertAlmostEqual(float(cal_fixed.apply_torch(med_clean_raw_t).item()), 0.88, places=4)

        self.assertEqual(rep_self["anchor_mode"], "self_clean_ref")
        self.assertEqual(rep_self["clean_anchor_source"], "self_clean_ref_median")
        self.assertAlmostEqual(float(rep_self["effective_clean_anchor"]), float(cal_self.clean_ref_q), places=5)
        self.assertAlmostEqual(float(cal_self.apply_torch(med_clean_raw_t).item()), float(cal_self.clean_ref_q), places=4)
        self.assertLess(float(cal_self.apply_torch(med_corrupt_raw_t).item()), float(cal_self.clean_ref_q))
        self.assertLess(float(rep_self["theoretical_routed_bounds"][1]), float(rep_fixed["theoretical_routed_bounds"][1]))

        # Token-bag MIL fitting must equally honor self_clean_ref without inflating sparse modality token weights
        clean_bags = [np.clip(rng.normal(loc=0.284, scale=0.02, size=4), 0.10, 0.45).astype(np.float32) for _ in range(20)]
        corrupt_bags = [np.clip(rng.normal(loc=0.095, scale=0.02, size=4), 0.02, 0.22).astype(np.float32) for _ in range(20)]
        tok_cal = PlattOutcomeCalibrator.fit_token_bags(
            clean_bags + corrupt_bags,
            np.array([0.284] * 20 + [0.095] * 20, dtype=np.float32),
            clean_raw_token_bags=clean_bags,
            cal_cfg=cal_cfg,
            min_precision_eps=min_eps,
            numerical_eps=num_eps,
            fit_platt=True,
            sharpen_enabled=True,
            anchor_mode="self_clean_ref",
        )
        tok_rep = tok_cal.report
        self.assertEqual(tok_rep["anchor_mode"], "self_clean_ref")
        self.assertEqual(tok_rep["clean_anchor_source"], "self_clean_ref_median")
        self.assertAlmostEqual(float(tok_rep["effective_clean_anchor"]), float(tok_cal.clean_ref_q), places=5)
        routed_clean_toks = tok_cal.apply_torch(torch.from_numpy(np.concatenate(clean_bags))).numpy()
        self.assertLess(float(np.median(routed_clean_toks)), 0.40)

        # 2. External bag-disjoint calibration pools train ALL arms (including M1) on 100% of adapt rows
        def _grouped_split_rows(seed_base: int, n_items: int, split_name: str, bag_prefix: str):
            out = []
            for k in range(n_items):
                r = samples("depth", seed_base + k)[0]
                gid = f"{bag_prefix}_{k:02d}"
                r["split"] = split_name
                r["sample_id"] = f"{split_name}_{bag_prefix}_{k:02d}"
                r["group_id"] = gid
                r["group_ids"] = {"bag_id": gid}
                out.append(r)
            return out

        adapt_rows = _grouped_split_rows(1100, 6, "train", "adapt_bag")
        ext_cfit = _grouped_split_rows(1200, 4, "calib_fit", "cfit_bag")
        ext_ceval = _grouped_split_rows(1300, 4, "calib_eval", "ceval_bag")

        octo_cfg["training"].update(full_epochs_per_stage=1, reliability_steps=3, grad_accum_steps=2)
        octo_cfg["method"]["ortho_graft"].update(slot_rank=2, adapter_rank=2)
        octo_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        octo_cfg["method"]["log_reliability"]["calibration"]["min_samples"] = 2
        octo_cfg["octosense_benchmark"]["calibration_pool_mode"] = "internal_stage_split"
        octo_cfg["octosense_benchmark"]["p2f_baseline"]["budget_tokens"] = 3
        octo_arms = {a["name"]: a for a in resolve_octosense_arms(octo_cfg)}

        m1_ext = ArmTrainer(octo_cfg, TinyDecoder(), octo_arms["M1"], seed=42)
        m1_ext.fit_stage(1, adapt_rows, external_calib_data=ext_cfit, external_calib_eval_data=ext_ceval)
        rep_ext = m1_ext.calibration_reports[1]
        self.assertEqual(rep_ext["n_adapt"], len(adapt_rows))
        self.assertEqual(rep_ext["n_calib"], len(ext_cfit))
        self.assertEqual(rep_ext["n_calib_eval"], len(ext_ceval))
        self.assertTrue(rep_ext["external_calib_pool_received"])
        self.assertEqual(rep_ext["calibration_pool_mode"], "external_disjoint_train_bags")
        self.assertEqual(rep_ext["calibration_anchor_mode"], "self_clean_ref")
        for h_key in ("rgb", "aux", "rgb_token", "aux_token"):
            self.assertEqual(rep_ext["heads"][h_key]["anchor_mode"], "self_clean_ref")
            self.assertEqual(rep_ext["heads"][h_key]["clean_anchor_source"], "self_clean_ref_median")
            self.assertEqual(
                rep_ext["heads"][h_key]["calibration_scope"], "external_bag_disjoint_calib_fit_diagnostic"
            )
            self.assertEqual(
                rep_ext["heads"][h_key]["routed_metrics_semantics"],
                "routing_strength_diagnostic_not_probability_calibrated",
            )

        b3_ext = ArmTrainer(octo_cfg, TinyDecoder(), octo_arms["B3"], seed=42)
        b3_ext.fit_stage(1, adapt_rows, external_calib_data=ext_cfit, external_calib_eval_data=ext_ceval)
        self.assertEqual(b3_ext.calibration_reports[1]["calibration_pool_mode"], "none")
        self.assertTrue(b3_ext.calibration_reports[1]["external_calib_pool_received"])
        self.assertEqual(b3_ext.calibration_reports[1]["n_adapt"], len(adapt_rows))

        # Group leakage between adapt_rows and external_calib_data must fail closed
        leaked_cfit = [dict(ext_cfit[0], group_id=adapt_rows[0]["group_id"], group_ids=dict(adapt_rows[0]["group_ids"])), *ext_cfit[1:]]
        m1_leak = ArmTrainer(octo_cfg, TinyDecoder(), octo_arms["M1"], seed=42)
        with self.assertRaisesRegex(ValueError, "overlap"):
            m1_leak.fit_stage(1, adapt_rows, external_calib_data=leaked_cfit, external_calib_eval_data=ext_ceval)

    def test_concordant_detached_shell_zero_drift_and_anchor_scaled_floor(self):
        import copy
        from src.config import load_octosense_config
        from src.experiments.registry import resolve_octosense_arms
        from src.sensors import ModalityResidualAdapter

        # 1. Direct autograd stop-gradient verification on ModalityResidualAdapter(detach_trunk=True)
        ad = ModalityResidualAdapter(
            8, 8, rank=2, active_k=4, shell_k=2,
            native_rgb_rms=1.0, query_init_std=0.05, max_log_rms_drift=0.5, max_attn_mix=0.5,
        )
        with torch.no_grad():
            ad.attn_mix.fill_(0.4)
            ad.up_proj.weight.fill_(0.1)
        x = torch.randn(4, 8)
        with self.assertRaisesRegex(ValueError, "detach_trunk"):
            ad(x, 4, detach_trunk=True)
        out_sh = ad(x, 2, detach_trunk=True)
        (out_sh.square().sum()).backward()
        self.assertIsNotNone(ad.shell_queries.grad)
        self.assertGreater(float(ad.shell_queries.grad.abs().sum().item()), 0.0)
        for frozen_p in (ad.down_proj.weight, ad.up_proj.weight, ad.active_queries, ad.attn_mix, ad.log_rms):
            self.assertIsNone(frozen_p.grad)

        # 2. End-to-end  ArmTrainer isolation, exact 749 reliability head param count, & B3 baseline invariance
        def _grouped_rows(seed_base: int, n_items: int, split_name: str, bag_prefix: str):
            out = []
            for k in range(n_items):
                r = samples("depth", seed_base + k)[0]
                gid = f"{bag_prefix}_{k:02d}"
                r["split"] = split_name
                r["sample_id"] = f"{split_name}_{bag_prefix}_{k:02d}"
                r["group_id"] = gid
                r["group_ids"] = {"bag_id": gid}
                out.append(r)
            return out

        adapt_rows = _grouped_rows(2100, 6, "train", "octo_adapt")
        ext_cfit = _grouped_rows(2200, 4, "calib_fit", "octo_cfit")
        ext_ceval = _grouped_rows(2300, 4, "calib_eval", "octo_ceval")

        octo_cfg = load_octosense_config()
        # Keep default reliability_hidden_dim=24 so exact 749-parameter head count is verified
        octo_cfg["training"].update(full_epochs_per_stage=1, reliability_steps=3, grad_accum_steps=2)
        octo_cfg["method"]["ortho_graft"].update(slot_rank=2, adapter_rank=2)
        octo_cfg["method"]["dormancy"].update(active_tokens=4, shell_tokens=2)
        octo_cfg["method"]["log_reliability"]["calibration"]["min_samples"] = 2
        octo_cfg["octosense_benchmark"]["p2f_baseline"]["budget_tokens"] = 3
        arms_octo = {a["name"]: a for a in resolve_octosense_arms(octo_cfg)}

        m1_tr = ArmTrainer(octo_cfg, TinyDecoder(), arms_octo["M1"], seed=42)
        m1_tr.fit_stage(1, adapt_rows, external_calib_data=ext_cfit, external_calib_eval_data=ext_ceval)
        rep = m1_tr.calibration_reports[1]
        grad_iso = rep["adapter_gradient_isolation"]
        self.assertEqual(rep["adapter_training_mode"], "concordant_detached_shell")
        self.assertEqual(grad_iso["fault_or_conflict_adapter_micro_steps"], 0)
        self.assertEqual(grad_iso["detached_shell_epochs"], 1)
        self.assertEqual(grad_iso["active_concordant_micro_steps"], len(adapt_rows))
        self.assertEqual(grad_iso["detached_shell_micro_steps"], len(adapt_rows))
        self.assertEqual(sum(grad_iso["active_regime_histogram"].values()), len(adapt_rows))
        self.assertEqual(sum(grad_iso["shell_regime_histogram"].values()), len(adapt_rows))
        self.assertTrue(
            set(grad_iso["active_regime_histogram"]).issubset(
                {"clean_concordant", "dark_low_light_rgb", "whiteout_glare_fog_rgb", "local_glare_rgb"}
            )
        )
        self.assertEqual(grad_iso["trunk_slot_max_abs_drift_during_shell_fit"], 0.0)
        self.assertTrue(grad_iso["shell_stop_grad_verified"])
        self.assertEqual(grad_iso["reliability_head_total_params"], 749)
        self.assertEqual(rep["aux_safety_floor_mode"], "anchor_relative")
        self.assertEqual(rep["floor_anchor_head"], "aux_scalar")
        exp_ratio = 0.35 / 0.88
        c_aux = float(rep["heads"]["aux"]["effective_clean_anchor"])
        self.assertAlmostEqual(float(rep["effective_aux_safety_floor"]), min(1.0, max(0.001, exp_ratio * c_aux)), places=6)
        self.assertIn("clean_floor_block_rate", rep["heldout_wake_eval"])

        # B3 baseline parameters must be bit-for-bit invariant between  and legacy_mixed_dream ablation
        octo_leg = copy.deepcopy(octo_cfg)
        octo_leg["octosense_benchmark"]["adapter_training_mode"] = "legacy_mixed_dream"
        octo_leg["octosense_benchmark"]["aux_safety_floor_mode"] = "fixed_absolute"
        arms_leg = {a["name"]: a for a in resolve_octosense_arms(octo_leg)}
        b3_octo = ArmTrainer(octo_cfg, TinyDecoder(), arms_octo["B3"], seed=42)
        b3_leg = ArmTrainer(octo_leg, TinyDecoder(), arms_leg["B3"], seed=42)
        b3_octo.fit_stage(1, adapt_rows, external_calib_data=ext_cfit, external_calib_eval_data=ext_ceval)
        b3_leg.fit_stage(1, adapt_rows, external_calib_data=ext_cfit, external_calib_eval_data=ext_ceval)
        for p_a, p_b in zip(b3_octo.adapters[1].parameters(), b3_leg.adapters[1].parameters(), strict=True):
            self.assertTrue(torch.equal(p_a, p_b))
