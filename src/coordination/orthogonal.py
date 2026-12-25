"""Small NumPy reference for the torch slot used during training."""
from typing import Dict, Optional, Tuple

import numpy as np

from src.extensions.dormancy import DormancyDecision, DormantShellRouter

class OrthogonalGraftCoordinator:
    """
    Replay-Free Sequential Gram-Schmidt Orthogonal Cross-Sensor Coordinator.
    Guarantees:
      1. Historical slots 1..s-1 are strictly frozen.
      2. New stage s column basis U_s^perp is projected onto I - Q_{<s} Q_{<s}^T:
         <U_s^perp, Q_{<s}> == 0 to machine precision.
      3. Absent-sensor mask a_m in {0, 1} ensures exact 0.000000 output drift on all historical sensor subsets.
    """

    def __init__(self, hidden_dim: int, slot_rank: int) -> None:
        self.hidden_dim = hidden_dim
        self.slot_rank = slot_rank
        self.frozen_slots: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # stage_id -> (U_perp [D, r], V [r, D])
        self.occupied_basis: Optional[np.ndarray] = None  # Q_{<s} [D, total_r] with orthonormal columns

    def project_orthogonal_complement(self, raw_u: np.ndarray) -> np.ndarray:
        if self.occupied_basis is None or self.occupied_basis.size == 0:
            u_proj = raw_u.copy()
        else:
            q = self.occupied_basis
            # Double Gram-Schmidt pass for float64/float32 numerical stability (< 1e-14 leakage)
            u_proj = raw_u - q @ (q.T @ raw_u)
            u_proj = u_proj - q @ (q.T @ u_proj)
        return u_proj

    def register_and_freeze_stage(self, stage_id: int, raw_u: np.ndarray, raw_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if stage_id in self.frozen_slots:
            raise ValueError(f"Stage {stage_id} is already frozen and immutable!")
        if raw_u.shape != (self.hidden_dim, self.slot_rank) or raw_v.shape != (self.slot_rank, self.hidden_dim):
            raise ValueError(f"Invalid slot shapes: U={raw_u.shape}, V={raw_v.shape}")
        if self.occupied_basis is not None and (self.occupied_basis.shape[1] + self.slot_rank > self.hidden_dim):
            raise ValueError("Total orthogonal slot rank exceeds ambient hidden_dim.")

        raw_f64 = raw_u.astype(np.float64)
        raw_sv = np.linalg.svd(raw_f64, full_matrices=False, compute_uv=False)
        ref_scale = float(raw_sv.max()) if raw_sv.size else 0.0
        eps = np.finfo(np.float64).eps
        u_perp = self.project_orthogonal_complement(raw_f64)
        left, singular, _ = np.linalg.svd(u_perp, full_matrices=False)
        tol = 16.0 * max(u_perp.shape) * eps * ref_scale
        q_new = left[:, singular > tol]
        if q_new.shape[1] > 0 and self.occupied_basis is not None and self.occupied_basis.size > 0:
            # Re-orthogonalize q_new against occupied_basis and re-truncate SVD rank
            # against unit-basis scale 1.0 (never invent directions from rounding dust!)
            q_new = self.project_orthogonal_complement(q_new)
            left2, singular2, _ = np.linalg.svd(q_new, full_matrices=False)
            tol2 = 16.0 * max(q_new.shape) * eps
            q_new = left2[:, singular2 > tol2]

        # Express frozen U_perp cleanly in the certified orthonormal basis q_new
        if q_new.shape[1] > 0:
            u_certified = q_new @ (q_new.T @ u_perp)
        else:
            u_certified = np.zeros_like(u_perp)
        v_frozen = raw_v.astype(np.float64).copy()
        u_certified.setflags(write=False)
        v_frozen.setflags(write=False)

        self.frozen_slots[stage_id] = (u_certified, v_frozen)
        if q_new.shape[1] > 0:
            if self.occupied_basis is None:
                self.occupied_basis = q_new
            else:
                self.occupied_basis = np.concatenate([self.occupied_basis, q_new], axis=1)
        return u_certified, v_frozen

    def forward(
        self,
        joint_context: np.ndarray,
        active_stage_mask: Dict[int, float],
    ) -> np.ndarray:
        """
        Compute additive cross-sensor calibration residual delta_H [N, D].
        Inactive sensors (active_stage_mask.get(stage_id, 0.0) == 0.0) contribute exact 0.
        """
        delta = np.zeros_like(joint_context, dtype=np.float64)
        for stage_id, (u_mat, v_mat) in self.frozen_slots.items():
            gate = float(active_stage_mask.get(stage_id, 0.0))
            if gate == 0.0:
                continue
            # Low-rank bottleneck: [N, D] @ [D, r] -> tanh -> @ [r, D] (or V^T -> U^T convention)
            latent = np.tanh(joint_context.astype(np.float64) @ v_mat.T)  # [N, r]
            delta = delta + gate * (latent @ u_mat.T)
        return delta.astype(joint_context.dtype)
