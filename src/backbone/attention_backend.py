"""Scoped, verified SDPA injection with per-token spatial bias and decision-query attention mass diagnostics."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Iterator

from src.coordination.reliability import build_4d_log_reliability_attn_bias_torch

NON_TUNABLE_IDENTITY_TOKEN_ATOL: float = 1.0e-7


@dataclass
class AttentionDiagnostics:
    required: bool = False
    injections: int = 0
    mask_builds: int = 0
    modality_attn_mass: dict[int, float] = field(default_factory=dict)
    span0_token_attn_mass: list[float] | None = None


@contextmanager
def sdpa_log_reliability_context(
    modality_spans: dict[int, tuple[int, int]],
    precisions: Any,
    layer_gamma: float,
    ref_span_tokens: int,
    min_eps: float,
    bias_text_queries_only: bool = True,
    text_query_start: int | None = None,
    bias_cross_stream_visual: bool = False,
    token_precisions: dict[int, Any] | None = None,
    token_gamma: float = 0.0,
    record_attn_mass: bool = False,
    enabled: bool = True,
    *,
    expected_calls: int | None = None,
    disallow_noncausal_unmasked: bool = True,
) -> Iterator[AttentionDiagnostics]:
    """Apply the configured bias only to decoder SDPA inside this thread."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.overrides import TorchFunctionMode

    attn_diag = AttentionDiagnostics()
    if not enabled and not record_attn_mass:
        yield attn_diag
        return
    if not modality_spans:
        yield attn_diag
        return
    if enabled:
        if (precisions.ndim != 2 or set(modality_spans) != set(range(precisions.shape[1]))
                or not 0 < min_eps <= 1 or ref_span_tokens <= 0
                or not math.isfinite(layer_gamma) or layer_gamma <= 0
                or not math.isfinite(token_gamma) or token_gamma < 0
                or not bool(((precisions >= 0) & (precisions <= 1)).all())):
            raise ValueError("Invalid SDPA precision matrix, spans or normalization")
    end = 0
    for mod_idx, (start, stop) in sorted(modality_spans.items()):
        if start < end or stop <= start:
            raise ValueError("Modality spans must be disjoint, ordered, non-empty ranges")
        if token_precisions and mod_idx in token_precisions and enabled:
            tp = token_precisions[mod_idx]
            span_len = stop - start
            if tp.shape[-1] != span_len or not bool(((tp >= 0) & (tp <= 1)).all()):
                raise ValueError(f"Invalid token_precisions for modality {mod_idx}")
        end = stop

    has_active_token_bias = bool(
        enabled and token_precisions and token_gamma > 0.0 and any(
            not bool(
                torch.allclose(tp.float(), tp.float().mean(dim=-1, keepdim=True), atol=NON_TUNABLE_IDENTITY_TOKEN_ATOL)
            )
            for tp in token_precisions.values()
        )
    )
    is_identity_bias = (not enabled) or (bool(torch.all(precisions >= 1)) and not has_active_token_bias)
    if is_identity_bias and not record_attn_mass:
        yield attn_diag
        return

    attn_diag.required = not is_identity_bias
    row = text_query_start if text_query_start is not None else end
    if bias_text_queries_only and row < end:
        raise ValueError("Text queries must follow all sensor spans")
    if not bias_text_queries_only:
        row = 0

    base_mask_cache: dict[tuple[int, Any], Any] = {}
    cast_mask_cache: dict[tuple[int, Any, Any], Any] = {}
    mass_accum: list[Any] = []

    class DecoderBias(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is not scaled_dot_product_attention:
                return func(*args, **(kwargs or {}))
            return self.attention(*args, **(kwargs or {}))

        def attention(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
            n = key.shape[-2]
            if not is_causal and attn_mask is None:
                if disallow_noncausal_unmasked:
                    raise RuntimeError(
                        "Unexpected non-causal unmasked SDPA call inside decoder reliability context (fail-closed)"
                    )
                return scaled_dot_product_attention(query, key, value, dropout_p=dropout_p, **kw)
            if (query.ndim != 4 or (enabled and query.shape[0] != precisions.shape[0])
                    or query.shape[-2] != n or row >= n or end > n):
                raise ValueError("Expected full decoder prefill with at least one decision query")

            if is_identity_bias:
                result = scaled_dot_product_attention(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw
                )
                last_bias_row = None
            else:
                base_key = (n, query.device)
                base_mask = base_mask_cache.get(base_key)
                if base_mask is None:
                    tok_dev = (
                        {m: t.to(query.device) for m, t in token_precisions.items()}
                        if token_precisions else None
                    )
                    base_mask = build_4d_log_reliability_attn_bias_torch(
                        n, modality_spans, precisions.to(query.device),
                        layer_gamma=layer_gamma, ref_span_tokens=ref_span_tokens,
                        min_eps=min_eps, bias_text_queries_only=bias_text_queries_only,
                        text_query_start=row, bias_cross_stream_visual=bias_cross_stream_visual,
                        token_precisions=tok_dev, token_gamma=token_gamma,
                        dtype=torch.float32,
                    )
                    base_mask_cache[base_key] = base_mask
                    attn_diag.mask_builds += 1
                if attn_mask is None:
                    cast_key = (n, query.device, query.dtype)
                    final_mask = cast_mask_cache.get(cast_key)
                    if final_mask is None:
                        final_mask = base_mask.to(query.dtype)
                        cast_mask_cache[cast_key] = final_mask
                    last_bias_row = base_mask[:, :, -1:, :]
                else:
                    if attn_mask.ndim not in (2, 3, 4):
                        raise ValueError(f"Unsupported SDPA attn_mask rank {attn_mask.ndim}")
                    if attn_mask.dtype == torch.bool:
                        mask = torch.where(attn_mask, base_mask, float("-inf"))
                    else:
                        mask = base_mask + attn_mask.float()
                    final_mask = mask.to(query.dtype)
                    last_bias_row = mask[:, :, -1:, :]
                result = scaled_dot_product_attention(
                    query, key, value, attn_mask=final_mask, dropout_p=dropout_p, is_causal=False, **kw
                )
                attn_diag.injections += 1

            if record_attn_mass:
                with torch.no_grad():
                    q_last = query[:1, :, -1:, :].detach().float()
                    k_all = key[:1, :, :, :].detach().float()
                    if k_all.shape[1] != q_last.shape[1]:
                        rep = q_last.shape[1] // max(1, k_all.shape[1])
                        k_all = k_all.repeat_interleave(rep, dim=1)
                    scale = float(kw.get("scale") or (1.0 / math.sqrt(q_last.shape[-1])))
                    scores = torch.matmul(q_last, k_all.transpose(-2, -1)) * scale
                    if last_bias_row is not None:
                        scores = scores + last_bias_row[:1]
                    else:
                        if is_causal:
                            q_idx = query.shape[-2] - 1
                            k_idx = torch.arange(k_all.shape[-2], device=scores.device)
                            scores = scores.masked_fill((k_idx > q_idx).view(1, 1, 1, -1), float("-inf"))
                        if attn_mask is not None:
                            if attn_mask.ndim == 2:
                                mask_4d = attn_mask.unsqueeze(0).unsqueeze(0)
                            elif attn_mask.ndim == 3:
                                mask_4d = attn_mask.unsqueeze(0)
                            elif attn_mask.ndim == 4:
                                mask_4d = attn_mask[:1]
                            else:
                                raise ValueError(f"Unsupported SDPA attn_mask rank {attn_mask.ndim}")
                            last_mask_row = mask_4d[:, :, -1:, :]
                            if attn_mask.dtype == torch.bool:
                                scores = scores.masked_fill(~last_mask_row, float("-inf"))
                            else:
                                scores = scores + last_mask_row.float()
                    probs = torch.softmax(scores, dim=-1).mean(dim=1)[0, 0].detach().cpu()
                    mass_accum.append(probs)

            return result

    with DecoderBias():
        yield attn_diag
    if attn_diag.required and (not attn_diag.injections or (expected_calls is not None and attn_diag.injections != expected_calls)):
        raise RuntimeError(
            f"Reliability mask reached {attn_diag.injections} SDPA calls, expected {expected_calls or 'at least one'}"
        )
    if record_attn_mass and mass_accum:
        mean_probs = torch.stack(mass_accum, dim=0).mean(dim=0)
        attn_diag.modality_attn_mass = {
            m: float(mean_probs[s:e].sum().item()) for m, (s, e) in modality_spans.items()
        }
        if 0 in modality_spans:
            s0, e0 = modality_spans[0]
            attn_diag.span0_token_attn_mass = [float(v) for v in mean_probs[s0:e0].tolist()]
