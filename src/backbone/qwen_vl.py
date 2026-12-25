"""Frozen Qwen3-VL adapter with validated 2D token grid metadata and per-token SDPA routing."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from PIL import Image

from src.config import resolve_backbone_id
from src.coordination.reliability import (
    compute_2d_token_coords_yx,
    compute_unit_token_summary_np,
    extract_2d_token_reliability_descriptors,
    extract_aligned_patch_physics_descriptors,
    extract_semantic_reliability_descriptor,
    pixel_luminance_entropy_gate_3line,
    reconstruct_processor_aligned_pixel_blocks,
    slice_image_to_token_pixel_blocks,
    validate_token_grid_thw,
)
from src.data.encoding import encoder_pixels
from .attention_backend import sdpa_log_reliability_context
from .visual_tokens import assemble_inputs


def _pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(encoder_pixels(arr))


def _tokens(value):
    import torch

    return torch.cat(list(value), dim=0) if isinstance(value, (list, tuple)) else value


class FrozenBackbone:
    """One frozen 2B/ model shared by all arms. Forward still tracks adapter gradients."""

    def __init__(self, cfg: dict[str, Any], *, revision=None):
        import torch

        runtime, backbone = cfg["runtime"], cfg["backbone"]
        device = torch.device(runtime["device"])
        if sys.platform == "darwin" or device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Real weights require a remote CUDA host")
        if runtime["precision"] != "bf16" or runtime["attn_implementation"] != "sdpa":
            raise ValueError("2B requires bf16 and SDPA")
        if not backbone["freeze_vlm_backbone"] or not backbone["freeze_aux_encoders"]:
            raise ValueError("Both visual encoders and the language backbone must be frozen")
        from transformers import AutoImageProcessor, AutoProcessor, Qwen3VLForConditionalGeneration, SiglipVisionModel

        self.vlm_id = resolve_backbone_id(cfg)
        self.aux_mode = backbone["aux_encoder_mode"]
        self.device = device
        processor = AutoProcessor.from_pretrained(self.vlm_id, revision=revision)
        vlm = Qwen3VLForConditionalGeneration.from_pretrained(
            self.vlm_id, revision=revision, torch_dtype=torch.bfloat16, attn_implementation=runtime["attn_implementation"]
        ).to(device)
        self._bind(cfg, vlm, processor)
        if self.aux_mode == "external_siglip":
            aux_id = backbone["aux_encoder_id"]
            self.aux_processor = AutoImageProcessor.from_pretrained(aux_id)
            self.aux_encoder = SiglipVisionModel.from_pretrained(
                aux_id, torch_dtype=torch.bfloat16
            ).to(device).eval().requires_grad_(False)
            self.d_aux = int(self.aux_encoder.config.hidden_size)
        elif self.aux_mode != "shared_frozen_vlm_vit":
            raise ValueError(f"Unknown auxiliary encoder mode {self.aux_mode}")

    def _bind(self, cfg, vlm, processor):
        """Shared by the actual loader and the local randomly initialized test double."""
        import torch

        self.vlm = vlm.eval().requires_grad_(False)
        self.core = vlm.model
        self.language_model = self.core.language_model
        self.embed_layer = vlm.get_input_embeddings()
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.d_model = self.d_aux = int(vlm.config.text_config.hidden_size)
        self.decoder_layers = int(vlm.config.text_config.num_hidden_layers)
        self.deepstack_count = len(vlm.config.vision_config.deepstack_visual_indexes)
        raw_merge = getattr(vlm.config.vision_config, "spatial_merge_size", None)
        self.spatial_merge_size = int(raw_merge) if raw_merge is not None else None
        raw_patch = getattr(vlm.config.vision_config, "patch_size", None)
        self.vision_patch_size = int(raw_patch) if raw_patch is not None else None
        raw_tpatch = getattr(vlm.config.vision_config, "temporal_patch_size", None)
        self.temporal_patch_size = int(raw_tpatch) if raw_tpatch is not None else None
        raw_ch = getattr(
            vlm.config.vision_config, "in_channels", getattr(vlm.config.vision_config, "num_channels", None)
        )
        self.vision_in_channels = int(raw_ch) if raw_ch is not None else None
        self.image_token_id = int(vlm.config.image_token_id)
        self.aux_pad_id = self.tokenizer.eos_token_id
        if self.aux_pad_id in (None, self.image_token_id):
            raise ValueError("Auxiliary embeddings require a non-image EOS placeholder")
        self.reliability = cfg["method"]["log_reliability"]
        self.last_attention_diagnostics = None

        def ids(text):
            return self.tokenizer.encode(text, add_special_tokens=False)

        letters = [ids(ch) for ch in "ABCD"]
        if any(len(seq) != 1 for seq in letters) or len({seq[0] for seq in letters}) != len(letters):
            raise ValueError("Four-choice readout requires four distinct single-token labels")
        self.letter_ids = torch.tensor([seq[0] for seq in letters], device=self.device, dtype=torch.long)
        self.system_user_ids = ids(
            "<|im_start|>system\nYou are a precise multimodal assistant.<|im_end|>\n<|im_start|>user\n"
        )
        self.vision_start_ids = ids("<|vision_start|>")
        self.vision_close_ids = ids("<|vision_end|>")
        self.newline_ids = ids("\n")
        self.assistant_tail_ids = ids("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def _resolve_merged_grid(self, raw_grid_thw, n_tokens: int) -> tuple[int, int, int]:
        if hasattr(raw_grid_thw, "detach"):
            raw_grid_thw = raw_grid_thw.detach().cpu().numpy()
        arr = np.asarray(raw_grid_thw, dtype=np.int64).reshape(-1)
        if arr.size != 3:
            raise ValueError(f"Expected single-image grid_thw of length 3, got {arr.shape}")
        t_raw, h_raw, w_raw = int(arr[0]), int(arr[1]), int(arr[2])
        if self.spatial_merge_size is None or self.spatial_merge_size <= 0:
            raise RuntimeError("Fail-closed: vision_config missing required spatial_merge_size metadata")
        m = self.spatial_merge_size
        if h_raw % m != 0 or w_raw % m != 0:
            raise ValueError(f"Raw ViT grid {(t_raw, h_raw, w_raw)} is not divisible by spatial_merge_size={m}")
        return validate_token_grid_thw(n_tokens, (t_raw, h_raw // m, w_raw // m))

    def _extract_processor_aligned_pixel_blocks(
        self,
        raw_pixel_values,
        raw_grid_thw,
        token_grid_thw: tuple[int, int, int],
    ) -> np.ndarray:
        """
        Fail-closed exact reconstruction of `[N_tok, m*patch_size, m*patch_size, C]` `[0, 1]` pixel blocks
        from `processor` output `pixel_values` + `image_grid_thw` + `spatial_merge_size` (zero silent fallback!).
        """
        if any(
            v is None or int(v) <= 0
            for v in (
                self.spatial_merge_size,
                self.vision_patch_size,
                self.temporal_patch_size,
                self.vision_in_channels,
            )
        ):
            raise RuntimeError(
                "Fail-closed: vision_config missing required patchify metadata "
                "(spatial_merge_size / patch_size / temporal_patch_size / in_channels)"
            )
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is None or getattr(img_proc, "do_normalize", None) is None:
            raise RuntimeError("Fail-closed: processor.image_processor missing required do_normalize metadata")
        do_norm = bool(img_proc.do_normalize)
        mean = getattr(img_proc, "image_mean", None)
        std = getattr(img_proc, "image_std", None)
        if do_norm and (mean is None or std is None):
            raise RuntimeError("Fail-closed: processor.image_processor missing required image_mean / image_std")
        if mean is None:
            mean = (0.0,) * int(self.vision_in_channels)
        if std is None:
            std = (1.0,) * int(self.vision_in_channels)
        return reconstruct_processor_aligned_pixel_blocks(
            raw_pixel_values,
            raw_grid_thw,
            token_grid_thw,
            spatial_merge_size=self.spatial_merge_size,
            vision_patch_size=self.vision_patch_size,
            temporal_patch_size=self.temporal_patch_size,
            vision_in_channels=self.vision_in_channels,
            do_normalize=do_norm,
            image_mean=mean,
            image_std=std,
        )

    def extract_vlm_vis_bundle(self, img_arr: np.ndarray, compute_b2: bool = True) -> dict[str, Any]:
        """Native single-image path, preserving exact 2D merged token grid, coordinates, and pre-ViT patch stats."""
        import torch

        pil = _pil(img_arr)
        content = [{"type": "image", "image": pil}, {"type": "text", "text": "x"}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=[pil], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.core.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
        if hasattr(out, "pooler_output"):
            image, layers = out.pooler_output, out.deepstack_features
        elif isinstance(out, tuple) and len(out) == 2:
            image, layers = out
        else:
            raise RuntimeError("Unrecognized Qwen image feature output")
        embeds = _tokens(image).detach().cpu()
        if not layers or len(layers) != self.deepstack_count:
            raise RuntimeError("Native visual encoder did not return all DeepStack layers")
        intermediate = [_tokens(layer).detach().cpu() for layer in layers]
        raw_grid = inputs["image_grid_thw"].detach().cpu()
        token_grid = self._resolve_merged_grid(raw_grid, len(embeds))
        patches = embeds.float().numpy()
        eps = float(self.reliability["numerical_eps"])
        phys_cfg = self.reliability["patch_physics"]
        pixel_blocks = self._extract_processor_aligned_pixel_blocks(
            inputs["pixel_values"], raw_grid, token_grid
        )
        return {
            "embeds": embeds,
            "deepstack": intermediate,
            "grid_thw": raw_grid,
            "token_grid_thw": token_grid,
            "token_coords_yx": compute_2d_token_coords_yx(token_grid),
            "token_pixel_blocks": pixel_blocks,
            "patch_alignment_mode": "processor_pixel_values_exact",
            "desc": extract_semantic_reliability_descriptor(patches, eps=eps),
            "token_desc": extract_2d_token_reliability_descriptors(patches, token_grid, eps=eps),
            "patch_phys_desc": extract_aligned_patch_physics_descriptors(
                pixel_blocks, token_grid, eps=eps, **phys_cfg
            ),
            "summary": compute_unit_token_summary_np(patches, eps=eps),
            "b2_pi": pixel_luminance_entropy_gate_3line(
                img_arr, eps=eps, **self.reliability["luminance"]
            ) if compute_b2 else None,
        }

    def extract_aux_bundle(self, aux_arr: np.ndarray) -> dict[str, Any]:
        import math
        import torch

        eps = float(self.reliability["numerical_eps"])
        phys_cfg = self.reliability["patch_physics"]
        if self.aux_mode == "external_siglip":
            inputs = self.aux_processor(images=_pil(aux_arr), return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.aux_encoder(pixel_values=inputs["pixel_values"].to(torch.bfloat16))
            patches = out.last_hidden_state[0].detach().cpu()
            side = int(math.isqrt(len(patches)))
            token_grid = validate_token_grid_thw(len(patches), (1, side, side))
            data = patches.float().numpy()
            pixel_blocks = slice_image_to_token_pixel_blocks(aux_arr, token_grid)
            return {
                "aux_patches": patches,
                "token_grid_thw": token_grid,
                "token_coords_yx": compute_2d_token_coords_yx(token_grid),
                "token_pixel_blocks": pixel_blocks,
                "patch_alignment_mode": "external_siglip_uniform_grid",
                "desc": extract_semantic_reliability_descriptor(data, eps=eps),
                "token_desc": extract_2d_token_reliability_descriptors(data, token_grid, eps=eps),
                "patch_phys_desc": extract_aligned_patch_physics_descriptors(
                    pixel_blocks, token_grid, eps=eps, **phys_cfg
                ),
                "summary": compute_unit_token_summary_np(data, eps=eps),
            }
        native = self.extract_vlm_vis_bundle(aux_arr, compute_b2=False)
        return {
            "aux_patches": native["embeds"],
            "token_grid_thw": native["token_grid_thw"],
            "token_coords_yx": native["token_coords_yx"],
            "token_pixel_blocks": native["token_pixel_blocks"],
            "patch_alignment_mode": native["patch_alignment_mode"],
            "desc": native["desc"],
            "token_desc": native["token_desc"],
            "patch_phys_desc": native["patch_phys_desc"],
            "summary": native["summary"],
        }

    def forward_vlm_4choice(
        self,
        rgb_b,
        aux_entries,
        question_str,
        pi_rgb_val,
        routing_mode,
        gate_deepstack,
        drop_rgb_zero=False,
        bias_cross_stream_visual=None,
        *,
        pi_rgb_tokens=None,
        gate_deepstack_tokenwise: bool = False,
        deepstack_gate_power: float | None = None,
        record_attn_mass: bool = False,
    ):
        """Pass None and [] for text only, or a native bundle and [] for single-image evaluation."""
        eff_ds_power = (
            float(self.reliability.get("deepstack_gate_power", 1.0))
            if deepstack_gate_power is None else float(deepstack_gate_power)
        )
        batch = assemble_inputs(
            self,
            rgb_b,
            aux_entries,
            question_str,
            pi_rgb_val,
            routing_mode,
            gate_deepstack,
            drop_rgb_zero,
            pi_native_tokens=pi_rgb_tokens,
            gate_deepstack_tokenwise=gate_deepstack_tokenwise,
            deepstack_gate_power=eff_ds_power,
        )
        rel = self.reliability
        cross_visual = rel["bias_cross_stream_visual"] if bias_cross_stream_visual is None else bool(bias_cross_stream_visual)
        sdpa_enabled = rgb_b is not None and routing_mode in ("sdpa_4d_log_bias", "pixel_luminance_3line")
        tok_gamma = float(rel["token_gamma"]) if (sdpa_enabled and batch.token_precisions) else 0.0
        with sdpa_log_reliability_context(
            modality_spans=batch.spans,
            precisions=batch.precisions,
            layer_gamma=rel["init_layer_gamma"],
            ref_span_tokens=rel["ref_span_tokens"],
            min_eps=rel["min_precision_eps"],
            bias_text_queries_only=rel["bias_text_queries_only"],
            text_query_start=batch.text_start,
            bias_cross_stream_visual=cross_visual,
            token_precisions=batch.token_precisions or None,
            token_gamma=tok_gamma,
            record_attn_mass=record_attn_mass,
            enabled=sdpa_enabled,
            expected_calls=self.decoder_layers,
        ) as attn_diag:
            decoded = self.language_model(
                inputs_embeds=batch.embeddings,
                position_ids=batch.positions,
                visual_pos_masks=batch.native_mask,
                deepstack_visual_embeds=batch.deepstack or None,
                use_cache=False,
            )
        self.last_attention_diagnostics = attn_diag
        return self.vlm.lm_head(decoded.last_hidden_state[:, -1, :])[0, self.letter_ids].float()
