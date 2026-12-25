"""Offline decoder checks. Synthetic tensors, no external model or image assets."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from src.backbone import FrozenBackbone, sdpa_log_reliability_context
from src.backbone.visual_tokens import assemble_inputs
from src.coordination.reliability import build_4d_log_reliability_attn_bias_np

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/nyu_flir_2b.yaml").read_text())


class Tokenizer:
    eos_token_id = 1

    @staticmethod
    def encode(text, add_special_tokens=False):
        specials = {"<|vision_start|>": 2, "<|vision_end|>": 3, "A": 5, "B": 6, "C": 7, "D": 8}
        return [specials.get(text, 9)]


def tiny_adapter(model):
    adapter = FrozenBackbone.__new__(FrozenBackbone)
    adapter.device = torch.device("cpu")
    adapter.aux_mode = "shared_frozen_vlm_vit"
    adapter._bind(CONFIG, model, SimpleNamespace(tokenizer=Tokenizer()))
    return adapter


def miniature_qwen():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    rope_cfg = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 3, 3]}
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         rope_scaling=rope_cfg, rope_parameters=rope_cfg),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
                           patch_size=2, temporal_patch_size=1, num_position_embeddings=16,
                           spatial_merge_size=2, deepstack_visual_indexes=[0]),
        image_token_id=4, video_token_id=10, vision_start_token_id=2, vision_end_token_id=3,
        attn_implementation="sdpa",
    )
    model = Qwen3VLForConditionalGeneration(config)
    if sum(p.numel() for p in model.parameters()) >= 1_000_000:
        raise AssertionError("Tiny Qwen fixture exceeded its parameter budget")
    bb = tiny_adapter(model)

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        image_processor = SimpleNamespace(
            do_normalize=False,
            image_mean=(0.0, 0.0, 0.0),
            image_std=(1.0, 1.0, 1.0),
        )

        def apply_chat_template(self, *args, **kwargs):
            return "test"

        def __call__(self, **kwargs):
            arr = np.asarray(kwargs["images"][0], dtype=np.float32) / 255.0
            # Resize/crop to 8x8 RGB -> grid (1, 4, 4) with patch_size=2, merge_size=2 -> 4 merged tokens
            if arr.shape[:2] != (8, 8):
                arr = np.broadcast_to(arr[:1, :1, :3], (8, 8, 3)).copy()
            tchw = arr.transpose(2, 0, 1)[None, ...]  # [1, 3, 8, 8]
            p9 = tchw.reshape(1, 1, 3, 2, 2, 2, 2, 2, 2).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
            tensor = torch.from_numpy(p9.reshape(16, 12).copy())
            return Inputs(pixel_values=tensor, image_grid_thw=torch.tensor([[1, 4, 4]]))

    bb.processor = Processor()
    return bb


@unittest.skipIf(torch is None, "PyTorch required for decoder tests")
class TestBackbone(unittest.TestCase):
    def setUp(self):
        self.spans = {0: (1, 3), 1: (4, 5)}
        self.weights = torch.tensor([[0.25, 0.8]])
        self.options = dict(layer_gamma=1.25, ref_span_tokens=1, min_eps=0.001, text_query_start=6)
        self.x = torch.randn((1, 1, 9, 4), generator=torch.Generator().manual_seed(31))

    def test_production_sdpa_matches_numpy_and_preserves_padding(self):
        tok_np = {0: np.array([[0.05, 0.95]], dtype=np.float32)}
        tok_pt = {0: torch.tensor([[0.05, 0.95]], dtype=torch.float32)}
        for cross_visual in (False, True):
            for use_tok in (False, True):
                reference = build_4d_log_reliability_attn_bias_np(
                    9, self.spans, self.weights.numpy(), bias_cross_stream_visual=cross_visual,
                    token_precisions=tok_np if use_tok else None,
                    token_gamma=1.25 if use_tok else 0.0,
                    **self.options,
                )
                for mode in ("causal", "bool", "additive"):
                    with self.subTest(mode=mode, cross_visual=cross_visual, use_tok=use_tok):
                        extra = torch.ones(9, 9, dtype=torch.bool).tril()
                        reference_t = torch.from_numpy(reference.copy())
                        if mode != "causal":
                            extra[6:, 2] = False
                            reference_t[:, :, 6:, 2] = -torch.inf
                        mask = {"causal": None, "bool": extra, "additive": extra.float().log()}[mode]
                        expected = F.scaled_dot_product_attention(self.x, self.x, self.x, attn_mask=reference_t)
                        with sdpa_log_reliability_context(
                            self.spans, self.weights, bias_cross_stream_visual=cross_visual,
                            token_precisions=tok_pt if use_tok else None,
                            token_gamma=1.25 if use_tok else 0.0,
                            record_attn_mass=use_tok,
                            **self.options, expected_calls=2,
                        ) as attn_diag:
                            actual1 = F.scaled_dot_product_attention(
                                self.x, self.x, self.x, attn_mask=mask, is_causal=(mode == "causal")
                            )
                            actual2 = F.scaled_dot_product_attention(
                                self.x, self.x, self.x, attn_mask=mask, is_causal=(mode == "causal")
                            )
                        self.assertEqual(attn_diag.injections, 2)
                        self.assertEqual(attn_diag.mask_builds, 1)
                        torch.testing.assert_close(actual1, expected)
                        torch.testing.assert_close(actual2, expected)
                        if use_tok and mode == "causal":
                            self.assertEqual(len(attn_diag.span0_token_attn_mass), 2)
                            self.assertGreater(attn_diag.span0_token_attn_mass[1], attn_diag.span0_token_attn_mass[0])

    def test_no_silent_mask_bypass_or_global_patch(self):
        original = F.scaled_dot_product_attention
        for required in (None, 2):
            with self.assertRaisesRegex(RuntimeError, "SDPA calls"):
                with sdpa_log_reliability_context(
                    self.spans, self.weights, **self.options, expected_calls=required
                ):
                    if required:
                        F.scaled_dot_product_attention(self.x, self.x, self.x, is_causal=True)
        self.assertIs(original, F.scaled_dot_product_attention)
        with sdpa_log_reliability_context(self.spans, torch.ones_like(self.weights), **self.options) as attn_diag:
            self.assertFalse(attn_diag.required)
        # Heterogeneous per-token reliability must still activate SDPA injection even when global mean is 1.0
        with self.assertRaisesRegex(ValueError, "Invalid token_precisions"):
            with sdpa_log_reliability_context(
                self.spans, self.weights, token_precisions={0: torch.tensor([[0.2, 0.4, 0.8]])},
                token_gamma=1.25, **self.options
            ):
                pass
        with self.assertRaisesRegex(RuntimeError, "non-causal unmasked SDPA"):
            with sdpa_log_reliability_context(self.spans, self.weights, **self.options):
                F.scaled_dot_product_attention(self.x, self.x, self.x, is_causal=False, attn_mask=None)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            with sdpa_log_reliability_context({0: (0, 4), 1: (2, 5)}, self.weights, **self.options):
                pass

        # Identity / disabled-injection branch with `record_attn_mass=True` must handle 2D and 3D bool/float masks
        x_mh = torch.randn((1, 2, 9, 4), generator=torch.Generator().manual_seed(37))
        mask_2d_bool = torch.ones((9, 9), dtype=torch.bool).tril()
        mask_3d_bool = mask_2d_bool.unsqueeze(0).expand(2, -1, -1).clone()
        mask_2d_float = mask_2d_bool.float().log()
        mask_3d_float = mask_3d_bool.float().log()
        for low_dim_mask in (mask_2d_bool, mask_3d_bool, mask_2d_float, mask_3d_float):
            with sdpa_log_reliability_context(
                self.spans, self.weights, record_attn_mass=True, enabled=False, **self.options
            ) as id_diag:
                out_id = F.scaled_dot_product_attention(x_mh, x_mh, x_mh, attn_mask=low_dim_mask, is_causal=False)
            self.assertEqual(out_id.shape, (1, 2, 9, 4))
            self.assertEqual(len(id_diag.span0_token_attn_mass), 2)
            self.assertLessEqual(sum(id_diag.modality_attn_mass.values()), 1.0 + 1e-4)

    def test_active_injection_batch2_2d_3d_4d_bool_and_float_masks(self):
        x_b2 = torch.randn((2, 3, 9, 4), generator=torch.Generator().manual_seed(91))
        spans_b2 = {0: (1, 3), 1: (3, 6)}
        weights_b2 = torch.tensor([[0.20, 0.85], [0.75, 0.15]], dtype=torch.float32)
        tok_prec_b2 = {
            0: torch.tensor([[0.10, 0.90], [0.85, 0.25]], dtype=torch.float32),
            1: torch.tensor([[0.80, 0.60, 0.95], [0.20, 0.15, 0.30]], dtype=torch.float32),
        }
        mask2d_bool = torch.ones((9, 9), dtype=torch.bool).tril()
        mask3d_bool = mask2d_bool.unsqueeze(0).expand(3, -1, -1).clone()
        mask4d_bool = mask3d_bool.unsqueeze(0).expand(2, -1, -1, -1).clone()
        mask2d_float = torch.where(mask2d_bool, 0.0, float("-inf"))
        mask3d_float = torch.where(mask3d_bool, 0.0, float("-inf"))
        mask4d_float = torch.where(mask4d_bool, 0.0, float("-inf"))

        outputs = []
        masses = []
        for active_mask in (mask2d_bool, mask3d_bool, mask4d_bool, mask2d_float, mask3d_float, mask4d_float):
            with sdpa_log_reliability_context(
                spans_b2,
                weights_b2,
                token_precisions=tok_prec_b2,
                token_gamma=1.25,
                record_attn_mass=True,
                enabled=True,
                **self.options,
                expected_calls=1,
            ) as act_diag:
                out_act = F.scaled_dot_product_attention(x_b2, x_b2, x_b2, attn_mask=active_mask, is_causal=False)
            self.assertEqual(out_act.shape, (2, 3, 9, 4))
            self.assertTrue(act_diag.required)
            self.assertEqual(act_diag.injections, 1)
            self.assertEqual(len(act_diag.span0_token_attn_mass), 2)
            outputs.append(out_act)
            masses.append(act_diag.span0_token_attn_mass)

        for candidate in outputs[1:]:
            torch.testing.assert_close(outputs[0], candidate, atol=1e-5, rtol=1e-5)
        for m_cand in masses[1:]:
            self.assertTrue(np.allclose(masses[0], m_cand, atol=1e-6))

    def test_backbone_freeze_readout_positions_and_adapter_gradients(self):
        class Decoder(torch.nn.Module):
            def forward(self, inputs_embeds, position_ids, visual_pos_masks, deepstack_visual_embeds, use_cache):
                self.positions = position_ids
                x = inputs_embeds.unsqueeze(1)
                h = F.scaled_dot_product_attention(x, x, x, is_causal=True)
                return SimpleNamespace(last_hidden_state=h.squeeze(1))

        def positions(input_ids, inputs_embeds, image_grid_thw, attention_mask, mm_token_type_ids):
            self.assertTrue(torch.equal(mm_token_type_ids, (input_ids == 4).long()))
            return input_ids[None].expand(3, -1, -1)

        model = torch.nn.Module()
        model.embedding = torch.nn.Embedding(16, 4)
        model.get_input_embeddings = lambda: model.embedding
        model.lm_head = torch.nn.Linear(4, 16)
        model.model = SimpleNamespace(language_model=Decoder(), compute_3d_position_ids=positions)
        model.config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=4, num_hidden_layers=1),
            vision_config=SimpleNamespace(deepstack_visual_indexes=[0], spatial_merge_size=2),
            image_token_id=4,
        )
        bb = tiny_adapter(model)
        native = dict(embeds=torch.ones(2, 4), deepstack=[torch.ones(2, 4)], grid_thw=torch.tensor([[1, 2, 4]]))
        aux = torch.ones(3, 4, requires_grad=True)
        routed = (native, [(aux, 1.0)], "?", torch.tensor(0.25), "sdpa_4d_log_bias", True)
        batch = assemble_inputs(bb, *routed, drop_native=False)
        self.assertEqual(batch.positions.shape[0], 4)
        self.assertEqual(batch.native_mask.sum().item(), 2)
        torch.testing.assert_close(batch.deepstack[0], torch.full((2, 4), 0.25))

        # Verify tokenwise DeepStack gating applies per-token [N, 1] scaling
        tok_batch = assemble_inputs(
            bb, *routed, drop_native=False,
            pi_native_tokens=torch.tensor([0.1, 0.9]), gate_deepstack_tokenwise=True,
        )
        torch.testing.assert_close(tok_batch.deepstack[0], torch.tensor([[0.1] * 4, [0.9] * 4]))

        logits = bb.forward_vlm_4choice(*routed)
        self.assertEqual(logits.shape, (4,))
        self.assertEqual(bb.last_attention_diagnostics.injections, 1)
        logits.sum().backward()
        self.assertGreater(aux.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))

        for source, streams in [(None, []), (None, [(aux, 1.0)]), (native, [])]:
            bb.forward_vlm_4choice(source, streams, "?", 1.0, "none", False)
            self.assertEqual(bb.language_model.positions is None, source is None)
            self.assertFalse(bb.last_attention_diagnostics.required)
        with patch.object(bb.core, "compute_3d_position_ids", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "mRoPE"):
                bb.forward_vlm_4choice(*routed)
        with patch.object(
            bb.core,
            "compute_3d_position_ids",
            new=lambda input_ids, image_grid_thw, attention_mask: input_ids[None].expand(3, -1, -1),
        ):
            self.assertEqual(bb.forward_vlm_4choice(*routed).shape, (4,))
        with self.assertRaisesRegex(RuntimeError, "DeepStack"):
            bb.forward_vlm_4choice(dict(native, deepstack=[]), [], "?", 1.0, "none", False)
        # Missing processor.image_processor or vision_config patchify metadata must fail closed (zero silent fallback)
        with self.assertRaisesRegex(RuntimeError, "patchify metadata"):
            bb._extract_processor_aligned_pixel_blocks(torch.zeros((16, 12)), torch.tensor([[1, 4, 4]]), (1, 2, 2))
        bb.vision_patch_size = 2
        bb.temporal_patch_size = 1
        bb.vision_in_channels = 3
        with self.assertRaisesRegex(RuntimeError, "image_processor"):
            bb._extract_processor_aligned_pixel_blocks(torch.zeros((16, 12)), torch.tensor([[1, 4, 4]]), (1, 2, 2))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Optional offline Transformers smoke")
    def test_tiny_qwen3vl_without_pretrained_weights(self):
        bb = miniature_qwen()
        native = bb.extract_vlm_vis_bundle(np.ones((8, 8, 3), dtype=np.float32))
        self.assertEqual(native["token_grid_thw"], (1, 2, 2))
        self.assertEqual(native["token_coords_yx"].shape, (4, 2))
        self.assertEqual(native["token_desc"].shape, (4, 4))
        aux = torch.randn(3, 32, requires_grad=True)
        logits = bb.forward_vlm_4choice(
            native, [(aux, 1.0)], "?", 0.2, "sdpa_4d_log_bias", True,
            pi_rgb_tokens=torch.tensor([0.1, 0.2, 0.8, 0.9]), gate_deepstack_tokenwise=True,
            record_attn_mass=True,
        )
        self.assertEqual(bb.last_attention_diagnostics.injections, 2)
        self.assertEqual(bb.last_attention_diagnostics.mask_builds, 1)
        self.assertEqual(len(bb.last_attention_diagnostics.span0_token_attn_mass), 4)
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertGreater(aux.grad.norm().item(), 0)
