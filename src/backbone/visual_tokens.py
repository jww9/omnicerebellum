"""Assemble the native image stream, projected auxiliary tokens, per-token precisions, and text."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any


def native_positions(core, ids, embeds, grid, native_mask):
    """Compute real native-image mRoPE only for the RGB / single-image span."""
    import torch

    compute = getattr(core, "compute_3d_position_ids", None)
    get_rope = getattr(core, "get_rope_index", None)
    target_fn = compute if callable(compute) else get_rope
    if not callable(target_fn):
        raise RuntimeError("This backbone cannot produce native image mRoPE positions")
    signature = inspect.signature(target_fn)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    candidates = dict(
        input_ids=ids,
        inputs_embeds=embeds,
        image_grid_thw=grid.to(ids.device),
        attention_mask=torch.ones_like(ids),
        mm_token_type_ids=native_mask.long(),
    )
    options = {}
    for key, val in candidates.items():
        if key == "inputs_embeds" and not callable(compute):
            continue
        if accepts_varkw or key in signature.parameters:
            options[key] = val
    raw_pos = target_fn(**options)
    positions = raw_pos[0] if isinstance(raw_pos, tuple) else raw_pos
    if (not torch.is_tensor(positions) or positions.ndim != 3
            or positions.shape[0] not in (3, 4) or positions.shape[1:] != ids.shape):
        raise RuntimeError("Native image mRoPE did not return valid [3 or 4, batch, sequence] positions")
    if positions.shape[0] == 3:
        text = torch.arange(ids.shape[1], device=ids.device, dtype=positions.dtype).expand_as(ids)
        positions = torch.cat([text.unsqueeze(0), positions], dim=0)
    return positions


@dataclass
class DecoderInput:
    embeddings: Any
    positions: Any
    native_mask: Any
    deepstack: list
    spans: dict[int, tuple[int, int]]
    precisions: Any
    text_start: int
    token_precisions: dict[int, Any] = field(default_factory=dict)


def assemble_inputs(
    model,
    native,
    auxiliary,
    question,
    pi_native,
    routing,
    gate_deepstack,
    drop_native,
    *,
    pi_native_tokens=None,
    gate_deepstack_tokenwise: bool = False,
    deepstack_gate_power: float = 1.0,
):
    """The caller supplies sensor observations only. Labels never enter the prompt builder."""
    import math
    import torch

    if routing not in {"sdpa_4d_log_bias", "pixel_luminance_3line", "multiplicative_embed", "none"}:
        raise ValueError(f"Unsupported routing mode {routing}")
    if not math.isfinite(deepstack_gate_power) or deepstack_gate_power <= 0:
        raise ValueError(f"Invalid deepstack_gate_power: {deepstack_gate_power}")
    if native is None and drop_native:
        raise ValueError("Cannot drop an absent native image")
    token_ids = list(model.system_user_ids)
    spans = {}
    streams = []
    token_precisions: dict[int, Any] = {}

    def append_visual(tokens, precision, token_id, per_token_pi=None):
        if tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] != model.d_model:
            raise ValueError("A visual stream must contain [N>0, hidden_size] embeddings")
        mod_idx = len(streams)
        token_ids.extend(model.vision_start_ids)
        start = len(token_ids)
        token_ids.extend([token_id] * len(tokens))
        spans[mod_idx] = (start, len(token_ids))
        token_ids.extend(model.vision_close_ids)
        score = torch.as_tensor(precision, device=model.device, dtype=torch.float32).reshape(())
        if per_token_pi is not None:
            tp = torch.as_tensor(per_token_pi, device=model.device, dtype=torch.float32).reshape(-1)
            if tp.numel() != len(tokens):
                raise ValueError(f"Per-token precision length {tp.numel()} != visual stream length {len(tokens)}")
            token_precisions[mod_idx] = tp.unsqueeze(0)
        streams.append((tokens.to(model.device), score))

    if native is not None:
        append_visual(native["embeds"], pi_native, model.image_token_id, pi_native_tokens)
    for entry in auxiliary:
        if len(entry) == 2:
            features, pi = entry
            tok_pi = None
        elif len(entry) == 3:
            features, pi, tok_pi = entry
        else:
            raise ValueError("Auxiliary entry must be (tokens, pi) or (tokens, pi, token_pi)")
        append_visual(features, pi, model.aux_pad_id, tok_pi)

    token_ids.extend(model.newline_ids)
    text_start = len(token_ids)
    token_ids.extend(model.tokenizer.encode(question, add_special_tokens=False))
    token_ids.extend(model.assistant_tail_ids)
    ids = torch.tensor([token_ids], device=model.device, dtype=torch.long)
    embeddings = model.embed_layer(ids).clone()
    for idx, (tokens, precision) in enumerate(streams):
        start, end = spans[idx]
        if idx == 0 and drop_native:
            embeddings[0, start:end] = 0
        else:
            if routing == "multiplicative_embed":
                tokens = tokens * precision
            embeddings[0, start:end] = tokens.to(embeddings.dtype)

    deepstack = []
    mask = positions = None
    if native is not None:
        start, end = spans[0]
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, start:end] = True
        if not native["deepstack"] or len(native["deepstack"]) != model.deepstack_count:
            raise RuntimeError("Missing or incomplete native DeepStack features")
        tok_gate = None
        pwr = float(deepstack_gate_power)
        if gate_deepstack and gate_deepstack_tokenwise and 0 in token_precisions:
            tok_gate = torch.clamp(token_precisions[0][0], min=0.0, max=1.0).pow(pwr).unsqueeze(-1)
        scalar_gate = torch.clamp(streams[0][1], min=0.0, max=1.0).pow(pwr) if gate_deepstack else None
        for features in native["deepstack"]:
            if features.shape != native["embeds"].shape:
                raise ValueError("DeepStack features do not match the native image token span")
            residual = features.to(embeddings)
            if drop_native:
                residual = torch.zeros_like(residual)
            elif tok_gate is not None:
                residual = residual * tok_gate.to(residual.dtype)
            elif scalar_gate is not None:
                residual = residual * scalar_gate.to(residual.dtype)
            deepstack.append(residual)
        positions = native_positions(model.core, ids, embeddings, native["grid_thw"], mask)
    scores = (
        torch.stack([score for _, score in streams]).unsqueeze(0)
        if streams else torch.empty((1, 0), device=model.device)
    )
    return DecoderInput(embeddings, positions, mask, deepstack, spans, scores, text_start, token_precisions)
