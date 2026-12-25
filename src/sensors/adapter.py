"""Torch implementations used by both the 2B/ training and evaluation paths."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.coordination.reliability import (
    NON_TUNABLE_NUMERICAL_SAFETY_EPS,
    factor_2d_budget,
    validate_token_grid_thw,
)


def compute_dataset_rgb_rms(rows, *, eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS) -> float:
    """Permutation-invariant training-split aggregate RGB embedding RMS (zero row-order sensitivity)."""
    if not rows:
        raise ValueError("Cannot compute RGB reference RMS from an empty training split")
    ordered = sorted(rows, key=lambda r: str(r.get("sample_id", "")))
    mean_sq = sum(float(r["rgb_clean"]["embeds"].double().square().mean()) for r in ordered) / len(ordered)
    return float(math.sqrt(mean_sq + float(eps)))


class ModalityResidualAdapter(nn.Module):
    """Map patch features to a fixed visual budget via 1D or 2D grid-preserving pooling + bounded RMS alignment."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        active_k: int,
        shell_k: int,
        *,
        native_rgb_rms: float,
        query_init_std: float,
        max_log_rms_drift: float,
        max_attn_mix: float,
        numerical_eps: float = NON_TUNABLE_NUMERICAL_SAFETY_EPS,
    ) -> None:
        super().__init__()
        if min(in_dim, out_dim, rank, shell_k) <= 0 or active_k <= shell_k:
            raise ValueError("Expected positive dimensions and active_k > shell_k")
        if (not math.isfinite(native_rgb_rms) or native_rgb_rms <= 0
                or max_log_rms_drift <= 0 or not 0 < max_attn_mix <= 1 or numerical_eps <= 0):
            raise ValueError("Invalid RGB reference scale, mix bound, or drift bound")
        self.in_dim, self.out_dim = in_dim, out_dim
        self.active_k, self.shell_k = active_k, shell_k
        self.init_log_rms = float(math.log(native_rgb_rms))
        self.max_log_rms_drift = float(max_log_rms_drift)
        self.max_attn_mix = float(max_attn_mix)
        self.numerical_eps = float(numerical_eps)
        self.base_proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        self.down_proj = nn.Linear(out_dim, rank, bias=False)
        self.up_proj = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.up_proj.weight)
        self.active_queries = nn.Parameter(torch.randn(active_k, out_dim) * query_init_std)
        self.shell_queries = nn.Parameter(torch.randn(shell_k, out_dim) * query_init_std)
        self.attn_mix = nn.Parameter(torch.zeros(1))
        self.log_rms = nn.Parameter(torch.tensor(self.init_log_rms, dtype=torch.float32))

    def _align_rms_impl(self, tokens: torch.Tensor, *, detach_scale: bool = False) -> torch.Tensor:
        rms = torch.sqrt(tokens.square().mean(dim=-1, keepdim=True) + self.numerical_eps)
        scale_param = self.log_rms.detach() if detach_scale else self.log_rms
        bounded_log_rms = scale_param.clamp(
            self.init_log_rms - self.max_log_rms_drift,
            self.init_log_rms + self.max_log_rms_drift,
        )
        return (tokens / rms) * bounded_log_rms.exp()

    def align_rms(self, tokens: torch.Tensor) -> torch.Tensor:
        """Project per-token RMS strictly onto the bounded training-split native RGB scale."""
        return self._align_rms_impl(tokens, detach_scale=False)

    def _pool_spatial(
        self,
        adapted: torch.Tensor,
        target_tokens: int,
        *,
        spatial_pool_2d: bool,
        token_grid_thw: Optional[Sequence[int]],
        patch_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not spatial_pool_2d:
            if len(adapted) == target_tokens:
                return adapted
            return F.adaptive_avg_pool1d(adapted.T.unsqueeze(0), target_tokens).squeeze(0).T

        if token_grid_thw is None:
            raise ValueError("2D spatial pooling requires explicit token_grid_thw (no silent reshape)")
        t, h_in, w_in = validate_token_grid_thw(len(adapted), token_grid_thw)
        if t != 1:
            raise ValueError(f"Expected single-frame 2D spatial grid (T=1), got T={t}")
        h_out, w_out = factor_2d_budget(target_tokens)
        grid_feat = adapted.reshape(h_in, w_in, self.out_dim).permute(2, 0, 1).unsqueeze(0)  # [1, D, H, W]

        if patch_weights is not None:
            w_flat = patch_weights.to(device=adapted.device, dtype=adapted.dtype).reshape(-1)
            if w_flat.numel() != len(adapted):
                raise ValueError("patch_weights length does not match token_grid_thw")
            w_grid = torch.clamp(w_flat, min=self.numerical_eps).reshape(1, 1, h_in, w_in)
            num = F.adaptive_avg_pool2d(grid_feat * w_grid, (h_out, w_out))
            den = F.adaptive_avg_pool2d(w_grid, (h_out, w_out)).clamp_min(self.numerical_eps)
            pooled_2d = num / den
        elif (h_in, w_in) == (h_out, w_out):
            pooled_2d = grid_feat
        else:
            pooled_2d = F.adaptive_avg_pool2d(grid_feat, (h_out, w_out))

        return pooled_2d.squeeze(0).permute(1, 2, 0).reshape(target_tokens, self.out_dim)

    def forward(
        self,
        patches: torch.Tensor,
        target_tokens: int,
        *,
        spatial_pool_2d: bool = False,
        token_grid_thw: Optional[Sequence[int]] = None,
        patch_weights: Optional[torch.Tensor] = None,
        detach_trunk: bool = False,
    ) -> torch.Tensor:
        if patches.ndim != 2 or not len(patches) or patches.shape[1] != self.in_dim:
            raise ValueError(f"Expected [N >= 1, {self.in_dim}] patch features")
        if target_tokens not in (self.active_k, self.shell_k):
            raise ValueError("Token count must match one of the configured budgets")
        if detach_trunk and target_tokens != self.shell_k:
            raise ValueError("detach_trunk=True is reserved strictly for shell_k query fitting")
        base = self.base_proj(patches)
        adapted = base + self.up_proj(F.silu(self.down_proj(base)))
        if detach_trunk:
            adapted = adapted.detach()
        eff_weights = patch_weights if target_tokens == self.shell_k else None
        pooled = self._pool_spatial(
            adapted,
            target_tokens,
            spatial_pool_2d=spatial_pool_2d,
            token_grid_thw=token_grid_thw,
            patch_weights=eff_weights,
        )
        queries = self.shell_queries if target_tokens == self.shell_k else self.active_queries
        q_logits = (queries @ adapted.T) / math.sqrt(self.out_dim)
        if eff_weights is not None:
            w_flat = eff_weights.to(device=adapted.device, dtype=torch.float32).reshape(-1)
            if w_flat.numel() != len(adapted):
                raise ValueError("patch_weights length does not match patch token count")
            q_logits = q_logits + torch.log(torch.clamp(w_flat, min=self.numerical_eps)).unsqueeze(0).to(q_logits.dtype)
        attn = torch.softmax(q_logits, dim=-1)
        mix_param = self.attn_mix.detach() if detach_trunk else self.attn_mix
        mix = torch.tanh(mix_param)
        w_mix = self.max_attn_mix
        out = (1.0 - w_mix * mix.abs()) * pooled + (w_mix * mix) * (attn @ adapted)
        return self._align_rms_impl(out, detach_scale=detach_trunk)


class ReliabilityHead(nn.Module):
    """Score standardized descriptors (`[D] -> ()` or `[N, D] -> [N]`) without reading questions or labels."""

    def __init__(self, in_dim: int, hidden_dim: int, min_precision: float) -> None:
        super().__init__()
        if not 0 < min_precision < 1:
            raise ValueError("min_precision must be between zero and one")
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.min_precision = min_precision

    def forward(self, z_desc: torch.Tensor) -> torch.Tensor:
        return self.min_precision + (1 - self.min_precision) * self.net(z_desc).sigmoid().squeeze(-1)


class OrthoSlot(nn.Module):
    """With an empty occupied basis this is the equal-capacity unconstrained slot."""

    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        if not 0 < rank <= dim:
            raise ValueError("Slot rank exceeds available feature dimensions")
        self.rank = rank
        self.v_down = nn.Linear(dim, rank, bias=False)
        self.u_raw = nn.Parameter(torch.zeros(dim, rank))
        self.register_buffer("occupied_q", torch.empty(dim, 0))

    def effective_u(self) -> torch.Tensor:
        u, q = self.u_raw, self.occupied_q
        if q.numel():
            u = u - q @ (q.T @ u)
            u = u - q @ (q.T @ u)
        return u

    def subspace_diversity_penalty(self) -> torch.Tensor:
        v_norm = F.normalize(self.v_down.weight, dim=-1)
        gram = v_norm @ v_norm.T
        eye = torch.eye(self.rank, device=gram.device, dtype=gram.dtype)
        return (gram - eye).square().mean()

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.v_down(tok)) @ self.effective_u().T

    @torch.no_grad()
    def export_basis(self) -> torch.Tensor:
        """Reserve only the learned orthogonal subspace, even for zero, deficient, or collinear updates."""
        u_raw_f = self.u_raw.float()
        ref_scale = torch.linalg.svdvals(u_raw_f).max() if u_raw_f.numel() else torch.tensor(0.0)
        u = self.effective_u().float()
        q_old = self.occupied_q.float()
        eps = torch.finfo(torch.float32).eps
        tol = 16.0 * max(u.shape) * eps * ref_scale
        left, singular, _ = torch.linalg.svd(u, full_matrices=False)
        q_new = left[:, singular > tol]
        if not q_new.numel():
            return q_old.clone()
        if q_old.numel():
            q_new = q_new - q_old @ (q_old.T @ q_new)
            q_new = q_new - q_old @ (q_old.T @ q_new)
            left2, singular2, _ = torch.linalg.svd(q_new, full_matrices=False)
            tol2 = 16.0 * max(q_new.shape) * eps
            q_new = left2[:, singular2 > tol2]
            if not q_new.numel():
                return q_old.clone()
        return torch.cat((q_old, q_new), dim=1)
