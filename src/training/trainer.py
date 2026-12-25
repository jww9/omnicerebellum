"""Two consecutive training stages with a frozen backbone, zero replay, disjoint calibration, and routing."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.nn import functional as F

from src.config import resolve_stage_budget
from src.coordination.reliability import factor_2d_budget
from src.sensors import ModalityResidualAdapter, OrthoSlot, ReliabilityHead, compute_dataset_rgb_rms

from .calibration import (
    CONCORDANT_REGIME_NAMES,
    REGIME_NAMES,
    PlattOutcomeCalibrator,
    calibrate_heads,
    evaluate_heldout_stage_calibrators,
    fit_router,
    fit_standardizer,
    fit_token_standardizers,
    sample_regime_blind_reliability_weights,
    score_decoupled_components,
    score_token_intrinsic_head,
    split_stage_train_calibration_and_eval,
)


class ArmTrainer:
    """One method, one seed. Only the current stage train split enters fit_stage."""

    def __init__(self, cfg, backbone, arm, seed):
        self.cfg, self.backbone, self.arm, self.seed = cfg, backbone, arm, seed
        self.device = backbone.device
        self.training = cfg["training"]
        self.graft = cfg["method"]["ortho_graft"]
        self.dormancy = cfg["method"]["dormancy"]
        self.rel = cfg["method"]["log_reliability"]
        self.dream = cfg["method"]["counterfactual_dream"]
        self.active_k = self.dormancy["active_tokens"]
        self.shell_k = self.dormancy["shell_tokens"]
        self.mode = arm["routing_mode"]
        self.p2f_k = int(arm.get("p2f_budget_tokens", 0))
        self.learned = self.mode in {"sdpa_4d_log_bias", "multiplicative_embed", "p2f_prune"} and arm.get("use_reliability", True)
        self.use_token_spatial = bool(self.learned and arm.get("token_spatial_reliability", False))
        self.use_rgb_token_spatial = bool(self.use_token_spatial and self.mode != "p2f_prune")
        self.use_patch_physics_rgb = bool(self.use_rgb_token_spatial and arm.get("use_patch_physics_rgb", False))
        self.use_patch_physics_aux = bool(self.use_token_spatial and arm.get("use_patch_physics_aux", False))
        self.use_calibration_split = bool(self.learned and arm.get("use_calibration_split", False))
        self.use_routing_sharpen = bool(self.learned and arm.get("use_routing_sharpen", False))
        arm_anc = arm.get("calibration_anchor_mode")
        if arm_anc in ("self_clean_ref", "fixed_clean_anchor"):
            self.calibration_anchor_mode = str(arm_anc)
        else:
            octo_anc = cfg.get("octosense_benchmark", {}).get("calibration_anchor_mode", "fixed_clean_anchor")
            self.calibration_anchor_mode = str(octo_anc) if self.use_routing_sharpen else "fixed_clean_anchor"
        self.benchmark_pool_mode = str(
            cfg.get("octosense_benchmark", {}).get("calibration_pool_mode", "internal_stage_split")
        )
        arm_pool = arm.get("calibration_pool_mode")
        if not self.use_calibration_split:
            self.calibration_pool_mode = "none"
        elif arm_pool in ("external_disjoint_train_bags", "internal_stage_split"):
            self.calibration_pool_mode = str(arm_pool)
        else:
            self.calibration_pool_mode = self.benchmark_pool_mode
        self.use_pool_2d = bool(arm.get("spatial_pool_2d", False))
        self.use_weighted_shell = bool(arm.get("weighted_shell_pool", False))
        self.use_deepstack_tokenwise = bool(arm.get("gate_deepstack_tokenwise", False))
        self.deepstack_gate_power = float(arm.get("deepstack_gate_power", 1.0))
        arm_ad_mode = arm.get("adapter_training_mode")
        if arm_ad_mode in ("concordant_detached_shell", "legacy_mixed_dream"):
            self.adapter_training_mode = str(arm_ad_mode)
        elif bool(arm.get("use_dormancy", False)):
            self.adapter_training_mode = str(
                cfg.get("octosense_benchmark", {}).get("adapter_training_mode", "legacy_mixed_dream")
            )
        else:
            self.adapter_training_mode = "legacy_mixed_dream"
        arm_sf_mode = arm.get("aux_safety_floor_mode")
        can_rel_floor = bool(
            arm.get("use_dormancy", False)
            and self.use_routing_sharpen
            and self.learned
            and arm.get("wake_rule", self.dormancy["wake_rule"]) == "fault_safe_utility"
        )
        if arm_sf_mode in ("anchor_relative", "fixed_absolute"):
            self.aux_safety_floor_mode = str(arm_sf_mode) if can_rel_floor else "fixed_absolute"
        elif can_rel_floor:
            self.aux_safety_floor_mode = str(
                cfg.get("octosense_benchmark", {}).get("aux_safety_floor_mode", "fixed_absolute")
            )
        else:
            self.aux_safety_floor_mode = "fixed_absolute"
        self._routers = {}
        self.standardizers = {}
        self.rgb_token_stds = {}
        self.aux_token_stds = {}
        self.adapters = {}
        self.rgb_heads = {}
        self.heads = {}
        self.peer_heads = {}
        self.rgb_token_heads = {}
        self.aux_token_heads = {}
        self.calibrators = {}
        self.calibration_reports = {}
        self.stage_adapter_grad_reports = {}
        self.slots = {}
        self.stage_rgb_rms = {}
        self.standardizer = None
        self.rgb_head = None
        self.completed_stage = 0
        self._in_progress = None
        if self.mode not in {"none", "pixel_luminance_3line", "sdpa_4d_log_bias", "multiplicative_embed", "p2f_prune"}:
            raise ValueError("Unknown routing policy")
        if self.mode == "p2f_prune" and not (0 < self.p2f_k <= self.active_k):
            raise ValueError(f"Invalid P2F pruning budget {self.p2f_k} for active_k={self.active_k}")
        if arm["use_ortho"] and not arm["use_slot"]:
            raise ValueError("Projection requires a coordination slot")
        if arm["use_ortho"] and 2 * self.graft["slot_rank"] > backbone.d_model:
            raise ValueError("Cannot fit two orthogonal slots within d_model")
        if self.training["micro_batch_size"] != 1:
            raise ValueError("2B requires one task per forward pass")
        if self.dream["replay_buffer_size"] != 0 or not self.graft["freeze_historical_slots"]:
            raise ValueError("2B requires frozen historical slots and zero replay")

    def _stage_spatially_aligned(self, stage: int) -> bool:
        key = "stage1_depth" if stage == 1 else "stage2_thermal"
        return bool(self.cfg["datasets"][key]["spatially_aligned_with_rgb"])

    def _rgb_token_descriptor_dim(self) -> int:
        base_dim = int(self.rel["token_descriptor_dim"])
        if self.use_patch_physics_rgb:
            return base_dim + int(self.rel["patch_physics_descriptor_dim"])
        return base_dim

    def _aux_token_descriptor_dim(self) -> int:
        base_dim = int(self.rel["token_descriptor_dim"])
        if self.use_patch_physics_aux:
            return base_dim + int(self.rel["patch_physics_descriptor_dim"])
        return base_dim

    def _initialize_stage(self, stage: int, adapt_rows: list) -> None:
        eps = float(self.rel["numerical_eps"])
        rms = compute_dataset_rgb_rms(adapt_rows, eps=eps)
        self.stage_rgb_rms[stage] = rms
        self.standardizers[stage] = fit_standardizer(adapt_rows, self.rel, self.training["conflict_offset"])
        rgb_tok_in_dim = self._rgb_token_descriptor_dim()
        aux_tok_in_dim = self._aux_token_descriptor_dim()
        if self.use_token_spatial:
            r_tstd, a_tstd = fit_token_standardizers(
                adapt_rows,
                self.rel,
                use_patch_physics_rgb=self.use_patch_physics_rgb,
                use_patch_physics_aux=self.use_patch_physics_aux,
            )
            if r_tstd.mean.size != rgb_tok_in_dim or a_tstd.mean.size != aux_tok_in_dim:
                raise RuntimeError("Token standardizer dimensionality disagrees with configured modality schema")
            self.rgb_token_stds[stage] = r_tstd
            self.aux_token_stds[stage] = a_tstd
        else:
            self.rgb_token_stds[stage] = None
            self.aux_token_stds[stage] = None
        dim = self.backbone.d_model

        def build_adapter():
            return ModalityResidualAdapter(
                self.backbone.d_aux, dim, self.graft["adapter_rank"], self.active_k, self.shell_k,
                native_rgb_rms=rms, query_init_std=self.training["query_init_std"],
                max_log_rms_drift=self.graft["max_log_rms_drift"],
                max_attn_mix=self.graft["adapter_max_attn_mix"],
                numerical_eps=eps,
            ).to(self.device)

        def build_intrinsic_head():
            return ReliabilityHead(
                self.rel["intrinsic_descriptor_dim"], self.training["reliability_hidden_dim"],
                self.rel["min_precision_eps"],
            ).to(self.device)

        def build_token_head(in_dim: int):
            return ReliabilityHead(
                in_dim, self.training["reliability_hidden_dim"],
                self.rel["min_precision_eps"],
            ).to(self.device)

        def build_peer_head():
            return ReliabilityHead(
                self.rel["peer_descriptor_dim"], self.training["reliability_hidden_dim"],
                self.rel["min_precision_eps"],
            ).to(self.device)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed + stage * 1009)
            if stage == 2 and self.arm["shared_resampler"]:
                self.adapters[2] = self.adapters[1]
            else:
                self.adapters[stage] = build_adapter()
            self.rgb_heads[stage] = build_intrinsic_head()
            self.heads[stage] = build_intrinsic_head()
            self.peer_heads[stage] = build_peer_head()
            if self.use_token_spatial:
                self.rgb_token_heads[stage] = build_token_head(rgb_tok_in_dim) if self.use_rgb_token_spatial else None
                self.aux_token_heads[stage] = build_token_head(aux_tok_in_dim)
            else:
                self.rgb_token_heads[stage] = None
                self.aux_token_heads[stage] = None
            self.slots[stage] = (
                OrthoSlot(dim, self.graft["slot_rank"]).to(self.device)
                if self.arm["use_slot"] else None
            )

        ident = PlattOutcomeCalibrator.identity(
            min_precision_eps=float(self.rel["min_precision_eps"]),
            numerical_eps=eps,
        )
        self.calibrators[stage] = {
            "rgb": ident,
            "aux": ident,
            "peer": ident,
            "rgb_token": ident,
            "aux_token": ident,
        }

        if stage == 1:
            self.native_rgb_rms = rms
            self.standardizer = self.standardizers[1]
            self.rgb_head = self.rgb_heads[1]

    def _check_input(self, stage, rows):
        if self._in_progress is not None:
            raise RuntimeError("Previous fit incomplete. Discard this trainer.")
        if stage not in (1, 2) or stage != self.completed_stage + 1:
            raise ValueError("Each stage must run once, depth followed by thermal")
        if len(rows) < 2:
            raise ValueError("Need distinct training examples for conflict calibration")
        modality = ("depth", "thermal")[stage - 1]
        ids = set()
        for row in rows:
            if row.get("split") != "train" or row.get("modality") != modality:
                raise ValueError(f"Stage {stage} accepts only {modality} training records")
            if not row.get("sample_id") or row["sample_id"] in ids:
                raise ValueError("Missing or duplicate training sample ID")
            ids.add(row["sample_id"])
            if row["answer_idx"] not in range(4):
                raise ValueError("Training answer must index the four options")

    def _check_external_calib_rows(self, stage: int, rows: list, expected_split: str, seen_ids: set[str]) -> None:
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValueError(f"External {expected_split} pool requires at least 2 examples")
        modality = ("depth", "thermal")[stage - 1]
        for row in rows:
            if row.get("split") != expected_split or row.get("modality") != modality:
                raise ValueError(f"Stage {stage} external {expected_split} pool accepts only {modality}/{expected_split}")
            sid = row.get("sample_id")
            if not sid or sid in seen_ids:
                raise ValueError(f"Missing or duplicate sample_id across stage {stage} adaptation/calibration pools")
            seen_ids.add(str(sid))
            if row.get("answer_idx") not in range(4):
                raise ValueError("External calibration answer must index the four options")

    def fit_stage(
        self,
        stage: int,
        train_data: list,
        *,
        external_calib_data: list | None = None,
        external_calib_eval_data: list | None = None,
    ) -> None:
        self._check_input(stage, train_data)
        if (external_calib_data is None) != (external_calib_eval_data is None):
            raise ValueError("external_calib_data and external_calib_eval_data must be provided together")
        if self.benchmark_pool_mode == "external_disjoint_train_bags" and "octosense_benchmark" in self.cfg:
            if external_calib_data is None:
                raise ValueError("external_disjoint_train_bags requires explicit external_calib_data pools")
        self._in_progress = stage
        canonical_rows = sorted(train_data, key=lambda r: str(r["sample_id"]))
        from src.training.calibration import _row_group_tokens

        cal_cfg = self.rel["calibration"]
        is_external_pool = external_calib_data is not None
        if is_external_pool:
            seen_ids = {str(r["sample_id"]) for r in canonical_rows}
            self._check_external_calib_rows(stage, external_calib_data, "calib_fit", seen_ids)
            self._check_external_calib_rows(stage, external_calib_eval_data, "calib_eval", seen_ids)
            ext_cfit = sorted(external_calib_data, key=lambda r: str(r["sample_id"]))
            ext_ceval = sorted(external_calib_eval_data, key=lambda r: str(r["sample_id"]))
            adapt_gtoks = {tok for r in canonical_rows for tok in _row_group_tokens(r)}
            cfit_gtoks = {tok for r in ext_cfit for tok in _row_group_tokens(r)}
            ceval_gtoks = {tok for r in ext_ceval for tok in _row_group_tokens(r)}
            if bool(self.cfg["eval"]["require_verified_groups"]) and (
                not adapt_gtoks or not cfit_gtoks or not ceval_gtoks
            ):
                raise ValueError("Missing verified group tokens in external calibration pools")
            if not (
                adapt_gtoks.isdisjoint(cfit_gtoks)
                and adapt_gtoks.isdisjoint(ceval_gtoks)
                and cfit_gtoks.isdisjoint(ceval_gtoks)
            ):
                raise ValueError("External calibration pools overlap adaptation or evaluation group_ids")
            adapt_rows = canonical_rows
            if self.use_calibration_split:
                calib_rows = ext_cfit
                calib_eval_rows = ext_ceval
                is_disjoint = True
            else:
                calib_rows = adapt_rows
                calib_eval_rows = []
                is_disjoint = False
        else:
            eval_frac = float(cal_cfg.get("eval_split_fraction", 0.0))
            adapt_rows, calib_rows, calib_eval_rows, is_disjoint = split_stage_train_calibration_and_eval(
                canonical_rows,
                enabled=self.use_calibration_split,
                split_fraction=float(cal_cfg["split_fraction"]),
                eval_split_fraction=eval_frac,
                min_samples=int(cal_cfg["min_samples"]),
                seed=self.seed,
                stage=stage,
                require_group_disjoint=bool(self.cfg["eval"]["require_verified_groups"]),
                min_mandatory_group_samples=int(cal_cfg["min_mandatory_group_disjoint_samples"]),
            )
        self._initialize_stage(stage, adapt_rows)
        if stage == 2 and self.arm["use_ortho"]:
            self.slots[2].occupied_q = self.slots[1].export_basis()

        adapter = self.adapters[stage]
        adapter.train().requires_grad_(True)
        if self.slots[stage] is not None:
            self.slots[stage].train().requires_grad_(True)
        self._train_adapter(stage, adapt_rows)
        adapter.eval().requires_grad_(False)
        if self.slots[stage] is not None:
            self.slots[stage].eval().requires_grad_(False)

        if self.learned:
            fit_scope = (
                "external_bag_disjoint_calib_fit_diagnostic"
                if (is_external_pool and self.use_calibration_split)
                else "in_sample_calib_split_fit_diagnostic"
            )
            self.calibrators[stage] = calibrate_heads(
                self, adapt_rows, calib_rows, stage, calibration_scope=fit_scope
            )
        for mod in (
            self.heads[stage],
            self.rgb_heads[stage],
            self.peer_heads[stage],
            self.rgb_token_heads[stage],
            self.aux_token_heads[stage],
        ):
            if mod is not None:
                mod.eval().requires_grad_(False)

        # Calibrate dormancy thresholds on `calib_rows` AFTER reliability heads & calibrators are frozen
        base_floor = float(self.dormancy["aux_safety_floor"])
        base_clean_anchor = float(self.rel["calibration"]["clean_anchor"])
        min_eps = float(self.rel["min_precision_eps"])
        floor_ratio = base_floor / base_clean_anchor
        with torch.no_grad():
            wake_cfg = dict(self.dormancy)
            wake_cfg["wake_rule"] = (
                self.arm.get("wake_rule", self.dormancy["wake_rule"])
                if self.arm["use_dormancy"] else self.dormancy["wake_rule"]
            )
            eff_need_mode = (
                self.arm.get("wake_need_mode", "global_mean")
                if (self.arm["use_dormancy"] and self.use_token_spatial) else "global_mean"
            )
            wake_cfg["wake_need_mode"] = eff_need_mode
            c_aux_anchor = (
                float(self.calibrators[stage]["aux"].clean_anchor)
                if self.learned
                else base_clean_anchor
            )
            if (
                self.arm["use_dormancy"]
                and self.aux_safety_floor_mode == "anchor_relative"
                and self.use_routing_sharpen
                and self.learned
                and wake_cfg["wake_rule"] == "fault_safe_utility"
            ):
                eff_floor = float(min(1.0, max(min_eps, floor_ratio * c_aux_anchor)))
                rep_floor_mode = "anchor_relative"
            else:
                eff_floor = base_floor
                rep_floor_mode = "fixed_absolute" if self.arm["use_dormancy"] else "none"
            wake_cfg["aux_safety_floor"] = eff_floor
            q_fn = (
                (lambda rgb_b: self._rgb_intrinsic_token_quantile_raw(rgb_b, stage))
                if eff_need_mode == "min_global_q_low" else None
            )
            self._routers[stage] = fit_router(
                calib_rows,
                wake_cfg,
                numerical_eps=float(self.rel["numerical_eps"]),
                project_summary_fn=lambda aux_b: self._projected_summary(aux_b, stage),
                score_components_fn=lambda rgb_b, aux_b: self._score_pair_components_raw(rgb_b, aux_b, stage),
                rgb_token_quantile_fn=q_fn,
            )
        adapt_gtoks = {tok for r in adapt_rows for tok in _row_group_tokens(r)}
        calib_gtoks = {tok for r in calib_rows for tok in _row_group_tokens(r)}
        group_disjoint = bool(is_disjoint and adapt_gtoks.isdisjoint(calib_gtoks))
        branch_counts = {
            "adapter": sum(p.numel() for p in self.adapters[stage].parameters()),
            "ortho_slot": (
                sum(p.numel() for p in self.slots[stage].parameters())
                if self.slots[stage] is not None else 0
            ),
            "rgb_head": sum(p.numel() for p in self.rgb_heads[stage].parameters()) if self.learned else 0,
            "aux_head": sum(p.numel() for p in self.heads[stage].parameters()) if self.learned else 0,
            "peer_head": sum(p.numel() for p in self.peer_heads[stage].parameters()) if self.learned else 0,
            "rgb_token_head": (
                sum(p.numel() for p in self.rgb_token_heads[stage].parameters())
                if self.rgb_token_heads[stage] is not None else 0
            ),
            "aux_token_head": (
                sum(p.numel() for p in self.aux_token_heads[stage].parameters())
                if self.aux_token_heads[stage] is not None else 0
            ),
        }
        grad_rep = dict(self.stage_adapter_grad_reports[stage])
        grad_rep["reliability_head_total_params"] = int(
            branch_counts["rgb_head"]
            + branch_counts["aux_head"]
            + branch_counts["peer_head"]
            + branch_counts["rgb_token_head"]
            + branch_counts["aux_token_head"]
        )
        report_entry = {
            "applied": bool(self.learned and (self.use_calibration_split or self.use_routing_sharpen)),
            "external_calib_pool_received": bool(is_external_pool),
            "calibration_pool_mode": (
                "none"
                if not self.use_calibration_split
                else ("external_disjoint_train_bags" if is_external_pool else "internal_stage_split")
            ),
            "calibration_anchor_mode": self.calibration_anchor_mode if self.use_routing_sharpen else "none",
            "adapter_training_mode": grad_rep["adapter_training_mode"],
            "adapter_gradient_isolation": grad_rep,
            "aux_safety_floor_mode": rep_floor_mode,
            "aux_safety_floor_ratio": round(floor_ratio, 8) if rep_floor_mode == "anchor_relative" else None,
            "floor_anchor_head": "aux_scalar" if rep_floor_mode == "anchor_relative" else "none",
            "effective_clean_anchor_for_floor": round(c_aux_anchor, 6) if self.arm["use_dormancy"] else None,
            "effective_aux_safety_floor": round(eff_floor, 8),
            "disjoint_split": is_disjoint,
            "scene_group_disjoint": group_disjoint,
            "split_granularity": (
                "external_scene_group_disjoint"
                if (is_external_pool and group_disjoint)
                else (
                    "scene_group_disjoint"
                    if group_disjoint
                    else ("sample_id_disjoint" if is_disjoint else "in_sample_unsplit")
                )
            ),
            "threshold_fit_scope": (
                "external_calib_rows_clean_concordant"
                if (is_external_pool and is_disjoint)
                else ("calib_rows_clean_concordant" if is_disjoint else "train_rows_clean_concordant")
            ),
            "native_rgb_rms": round(float(self.stage_rgb_rms[stage]), 6),
            "n_adapt": len(adapt_rows),
            "n_calib": len(calib_rows),
            "wake_need_mode": wake_cfg["wake_need_mode"],
            "tau_wake": self._routers[stage].tau_wake,
            "tau_utility": self._routers[stage].tau_utility,
            "descriptor_schema": {
                "stream_intrinsic_dim": int(self.rel["intrinsic_descriptor_dim"]) if self.learned else 0,
                "peer_agreement_dim": int(self.rel["peer_descriptor_dim"]) if self.learned else 0,
                "rgb_token_dim": self._rgb_token_descriptor_dim() if self.use_rgb_token_spatial else 0,
                "aux_token_dim": self._aux_token_descriptor_dim() if self.use_token_spatial else 0,
                "use_patch_physics_rgb": self.use_patch_physics_rgb,
                "use_patch_physics_aux": self.use_patch_physics_aux,
            },
            "branch_param_counts": branch_counts,
            "heads": {k: v.report for k, v in self.calibrators[stage].items()},
        }
        if calib_eval_rows:
            eval_gtoks = {tok for r in calib_eval_rows for tok in _row_group_tokens(r)}
            three_way_disjoint = bool(
                group_disjoint and adapt_gtoks.isdisjoint(eval_gtoks) and calib_gtoks.isdisjoint(eval_gtoks)
            )
            report_entry["n_calib_eval"] = len(calib_eval_rows)
            report_entry["three_way_group_disjoint"] = three_way_disjoint
            if self.arm["use_dormancy"]:
                report_entry["heldout_wake_eval"] = self._evaluate_heldout_wake_router(stage, calib_eval_rows)
            if self.learned:
                report_entry["heldout_calib_eval"] = evaluate_heldout_stage_calibrators(
                    calib_eval_data=calib_eval_rows,
                    standardizer=self.standardizers[stage],
                    rgb_head=self.rgb_heads[stage],
                    aux_head=self.heads[stage],
                    peer_head=self.peer_heads[stage],
                    calibrators=self.calibrators[stage],
                    project_tokens_fn=lambda aux_b, k: self._project(aux_b, stage, k),
                    predict_fn=self.backbone.forward_vlm_4choice,
                    cfg=self.cfg,
                    device=self.device,
                    rgb_tok_std=self.rgb_token_stds.get(stage) if self.use_rgb_token_spatial else None,
                    aux_tok_std=self.aux_token_stds.get(stage) if self.use_token_spatial else None,
                    rgb_token_head=self.rgb_token_heads.get(stage) if self.use_rgb_token_spatial else None,
                    aux_token_head=self.aux_token_heads.get(stage) if self.use_token_spatial else None,
                    use_patch_physics_rgb=self.use_patch_physics_rgb,
                    use_patch_physics_aux=self.use_patch_physics_aux,
                )
                if "heldout_wake_eval" in report_entry:
                    report_entry["heldout_calib_eval"]["wake_router"] = report_entry["heldout_wake_eval"]
        self.calibration_reports[stage] = report_entry
        self._in_progress = None
        self.completed_stage = stage

    def _ensure_available(self, stage):
        if self._in_progress is not None:
            raise RuntimeError("Cannot evaluate an incomplete fit")
        if stage not in (1, 2) or stage > self.completed_stage:
            raise ValueError(f"No completed stage {stage}")

    def router(self, stage):
        self._ensure_available(stage)
        return self._routers[stage]

    def tokens(self, aux_b, stage, k, *, patch_weights: torch.Tensor | None = None):
        self._ensure_available(stage)
        return self._project(aux_b, stage, k, patch_weights=patch_weights)

    @torch.no_grad()
    def projected_summary(self, aux_b, stage):
        self._ensure_available(stage)
        return self._projected_summary(aux_b, stage)

    def _projected_summary(self, aux_b, stage):
        return self._project(aux_b, stage, self.active_k).detach().float().mean(dim=0).cpu().numpy()

    def _project(
        self,
        aux_b,
        stage,
        k,
        *,
        patch_weights: torch.Tensor | None = None,
        detach_trunk_for_shell: bool = False,
    ):
        patches = aux_b["aux_patches"].to(device=self.device, dtype=torch.float32)
        adapter = self.adapters[stage]
        use_weights = patch_weights if (self.use_weighted_shell and k == self.shell_k) else None
        tokens = adapter(
            patches,
            k,
            spatial_pool_2d=self.use_pool_2d,
            token_grid_thw=aux_b.get("token_grid_thw"),
            patch_weights=use_weights,
            detach_trunk=detach_trunk_for_shell,
        )
        slot = self.slots[stage]
        if slot is None:
            return tokens
        if detach_trunk_for_shell:
            return adapter._align_rms_impl(tokens + slot(tokens), detach_scale=True)
        return adapter.align_rms(tokens + slot(tokens))

    def _heuristic(self, rgb, aux):
        fault = float(aux["desc"][2]) > self.rel["heuristic_spike_thresh"]
        key = "heuristic_fault_precision" if fault else "heuristic_clean_precision"
        return (
            torch.tensor(float(rgb["b2_pi"]), device=self.device),
            torch.tensor(self.rel[key], device=self.device),
        )

    def _score_pair_components_raw(self, rgb_b, aux_b, stage, extra_peer_summaries=None):
        one = torch.ones((), device=self.device)
        if self.mode == "pixel_luminance_3line":
            pr, pa = self._heuristic(rgb_b, aux_b)
            return pr, pa, pr, pa, one
        if not self.learned:
            return one, one, one, one, one
        peers = () if extra_peer_summaries is None else extra_peer_summaries
        std = self.standardizers[stage]
        p_head = self.peer_heads[stage]
        cals = self.calibrators[stage]
        pr, pr_int, _ = score_decoupled_components(
            std,
            self.rgb_heads[stage],
            p_head,
            rgb_b,
            aux_b,
            self.rel,
            self.device,
            peers,
            intrinsic_calibrator=cals["rgb"],
            peer_calibrator=cals["peer"],
        )
        pa, pa_int, a_aux = score_decoupled_components(
            std,
            self.heads[stage],
            p_head,
            aux_b,
            rgb_b,
            self.rel,
            self.device,
            peers,
            intrinsic_calibrator=cals["aux"],
            peer_calibrator=cals["peer"],
        )
        return pr, pa, pr_int, pa_int, a_aux

    @torch.no_grad()
    def score_pair_components(self, rgb_b, aux_b, stage, extra_peer_summaries=None):
        """Return `(pr_fused, pa_fused, p_rgb_intrinsic, p_aux_intrinsic, peer_agreement_aux)`."""
        self._ensure_available(stage)
        return self._score_pair_components_raw(rgb_b, aux_b, stage, extra_peer_summaries)

    @torch.no_grad()
    def get_pi_pair(self, rgb_b, aux_b, stage, extra_peer_summaries=None):
        pr, pa, _, _, _ = self.score_pair_components(rgb_b, aux_b, stage, extra_peer_summaries)
        return pr, pa

    def _rgb_intrinsic_token_scores_raw(self, rgb_b, stage: int) -> torch.Tensor:
        min_eps = float(self.rel["min_precision_eps"])
        raw = score_token_intrinsic_head(
            self.rgb_token_stds[stage],
            self.rgb_token_heads[stage],
            rgb_b,
            self.device,
            modality="rgb",
            use_patch_physics=self.use_patch_physics_rgb,
            base_dim=int(self.rel["token_descriptor_dim"]),
            phys_dim=int(self.rel["patch_physics_descriptor_dim"]),
            token_calibrator=self.calibrators[stage]["rgb_token"],
        )
        return torch.clamp(raw, min=min_eps, max=1.0)

    def _aux_intrinsic_token_scores_raw(self, aux_b, stage: int) -> torch.Tensor:
        min_eps = float(self.rel["min_precision_eps"])
        raw = score_token_intrinsic_head(
            self.aux_token_stds[stage],
            self.aux_token_heads[stage],
            aux_b,
            self.device,
            modality="aux",
            use_patch_physics=self.use_patch_physics_aux,
            base_dim=int(self.rel["token_descriptor_dim"]),
            phys_dim=int(self.rel["patch_physics_descriptor_dim"]),
            token_calibrator=self.calibrators[stage]["aux_token"],
        )
        return torch.clamp(raw, min=min_eps, max=1.0)

    def _rgb_intrinsic_token_quantile_raw(self, rgb_b, stage: int) -> float | None:
        if not self.use_rgb_token_spatial:
            return None
        q_alpha = float(self.dormancy["wake_rgb_token_quantile"])
        vec = self._rgb_intrinsic_token_scores_raw(rgb_b, stage).detach().float().cpu().numpy()
        return float(np.quantile(vec, q_alpha))

    @torch.no_grad()
    def get_rgb_intrinsic_token_scores(self, rgb_b, stage: int) -> torch.Tensor | None:
        self._ensure_available(stage)
        if not self.use_rgb_token_spatial:
            return None
        return self._rgb_intrinsic_token_scores_raw(rgb_b, stage)

    @torch.no_grad()
    def get_rgb_intrinsic_token_quantile(self, rgb_b, stage: int) -> float | None:
        self._ensure_available(stage)
        return self._rgb_intrinsic_token_quantile_raw(rgb_b, stage)

    def _pool_aux_token_pi(self, aux_patch_pi: torch.Tensor, aux_grid_thw, target_k: int) -> torch.Tensor:
        if len(aux_patch_pi) == target_k and not self.use_pool_2d:
            return aux_patch_pi
        if self.use_pool_2d:
            _, h_in, w_in = aux_grid_thw
            h_out, w_out = factor_2d_budget(target_k)
            if (h_in, w_in) == (h_out, w_out):
                return aux_patch_pi
            g = aux_patch_pi.reshape(1, 1, h_in, w_in)
            return F.adaptive_avg_pool2d(g, (h_out, w_out)).reshape(target_k)
        return F.adaptive_avg_pool1d(aux_patch_pi.view(1, 1, -1), target_k).reshape(target_k)

    @torch.no_grad()
    def get_token_pi_pair(self, rgb_b, aux_b, stage: int, target_aux_k: int):
        """
        Compute spatial per-token reliability `(rgb_token_pi, aux_raw_patch_pi, aux_pooled_token_pi)`.
        Returns `(None, None, None)` when `token_spatial_reliability` is disabled.
        """
        self._ensure_available(stage)
        if not self.use_token_spatial:
            return None, None, None
        eps = float(self.rel["numerical_eps"])
        min_eps = float(self.rel["min_precision_eps"])
        aux_int = self._aux_intrinsic_token_scores_raw(aux_b, stage)
        if not self.use_rgb_token_spatial:
            aux_pooled = torch.clamp(
                self._pool_aux_token_pi(aux_int, aux_b["token_grid_thw"], target_aux_k),
                min=min_eps,
                max=1.0,
            )
            return None, aux_int, aux_pooled
        rgb_int = self._rgb_intrinsic_token_scores_raw(rgb_b, stage)

        if self._stage_spatially_aligned(stage) and rgb_b["token_grid_thw"] == aux_b["token_grid_thw"]:
            w_loc = float(self.rel["local_peer_agreement_weight"])
            r_emb = F.normalize(rgb_b["embeds"].to(device=self.device, dtype=torch.float32), dim=-1, eps=eps)
            a_emb = F.normalize(aux_b["aux_patches"].to(device=self.device, dtype=torch.float32), dim=-1, eps=eps)
            cos01 = torch.clamp(0.5 * (1.0 + (r_emb * a_emb).sum(dim=-1)), 0.0, 1.0)
            agree_for_rgb = (1.0 - aux_int) + aux_int * cos01
            agree_for_aux = (1.0 - rgb_int) + rgb_int * cos01
            rgb_tok = torch.clamp(rgb_int * ((1.0 - w_loc) + w_loc * agree_for_rgb), min=min_eps, max=1.0)
            aux_raw = torch.clamp(aux_int * ((1.0 - w_loc) + w_loc * agree_for_aux), min=min_eps, max=1.0)
        else:
            rgb_tok = rgb_int
            aux_raw = aux_int

        aux_pooled = torch.clamp(
            self._pool_aux_token_pi(aux_raw, aux_b["token_grid_thw"], target_aux_k),
            min=min_eps,
            max=1.0,
        )
        return rgb_tok, aux_raw, aux_pooled

    @torch.no_grad()
    def select_p2f_tokens(self, aux_b, stage: int) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """
        P2F-inspired fixed auxiliary token budget pruning before VLM fusion:
        Adapt auxiliary features to `active_k` (`64`), score per-token intrinsic quality via `aux_token_heads[stage]`,
        and retain the top `p2f_k` tokens in ascending raster spatial order without cross-modal peer dormancy or SDPA bias.
        """
        self._ensure_available(stage)
        if self.mode != "p2f_prune" or self.p2f_k <= 0:
            raise RuntimeError("select_p2f_tokens is valid only on p2f_prune arms")
        active_tokens = self.tokens(aux_b, stage, self.active_k)
        min_eps = float(self.rel["min_precision_eps"])
        aux_raw_pi = self._aux_intrinsic_token_scores_raw(aux_b, stage)
        aux_active_pi = torch.clamp(
            self._pool_aux_token_pi(aux_raw_pi, aux_b["token_grid_thw"], len(active_tokens)),
            min=min_eps,
            max=1.0,
        )
        k_keep = min(len(active_tokens), max(1, self.p2f_k))
        # Exact perturbation-free stable descending sort: ties preserve ascending 2D raster order
        order = torch.argsort(-aux_active_pi, dim=0, descending=False, stable=True)
        keep_idx = torch.sort(order[:k_keep]).values
        return (
            active_tokens[keep_idx],
            aux_active_pi[keep_idx],
            [int(i) for i in keep_idx.detach().cpu().tolist()],
        )

    @torch.no_grad()
    def _evaluate_heldout_wake_router(self, stage: int, calib_eval_rows: list) -> dict:
        """Out-of-sample evaluation of frozen `DormantShellRouter` wake / false-wake rates on `calib_eval_rows`."""
        router = self._routers[stage]
        need_q = router.wake_need_mode == "min_global_q_low" and self.use_rgb_token_spatial

        def _eval_ev(rgb_b, aux_b):
            proj = self._projected_summary(aux_b, stage)
            pr, pa, p_rgb_int, p_aux_int, a_aux = self._score_pair_components_raw(rgb_b, aux_b, stage)
            q_low = self._rgb_intrinsic_token_quantile_raw(rgb_b, stage) if need_q else None
            return router.evaluate(
                rgb_b["summary"],
                proj,
                pi_rgb_fused=float(pr),
                p_rgb_int=float(p_rgb_int),
                p_aux_int=float(p_aux_int),
                a_aux=float(a_aux),
                q_rgb_low=q_low,
            )

        clean_evs = [_eval_ev(r["rgb_clean"], r["aux_clean"]) for r in calib_eval_rows]
        deg_evs = [
            _eval_ev(r[rk], r["aux_clean"])
            for r in calib_eval_rows
            for rk in ("rgb_dark", "rgb_glare", "rgb_local_glare")
        ]
        clean_wakes = [float(bool(ev.awake)) for ev in clean_evs]
        deg_wakes = [float(bool(ev.awake)) for ev in deg_evs]
        clean_floor_blocks = [float(ev.p_aux_safe < router.aux_safety_floor) for ev in clean_evs]
        deg_floor_blocks = [float(ev.p_aux_safe < router.aux_safety_floor) for ev in deg_evs]
        raw_fault_wakes = [float(bool(_eval_ev(r["rgb_clean"], r["aux_raw_fault"]).awake)) for r in calib_eval_rows]
        feat_fault_wakes = [float(bool(_eval_ev(r["rgb_clean"], r["aux_fault"]).awake)) for r in calib_eval_rows]
        all_fault_wakes = raw_fault_wakes + feat_fault_wakes
        return {
            "calibration_scope": "heldout_group_disjoint_calib_eval",
            "n_eval_samples": len(calib_eval_rows),
            "effective_aux_safety_floor": round(float(router.aux_safety_floor), 8),
            "tau_utility": round(float(router.tau_utility), 6),
            "clean_wake_rate": round(float(np.mean(clean_wakes)), 6),
            "degraded_wake_rate": round(float(np.mean(deg_wakes)), 6),
            "clean_floor_block_rate": round(float(np.mean(clean_floor_blocks)), 6),
            "degraded_floor_block_rate": round(float(np.mean(deg_floor_blocks)), 6),
            "raw_fault_false_wake_rate": round(float(np.mean(raw_fault_wakes)), 6),
            "feat_fault_false_wake_rate": round(float(np.mean(feat_fault_wakes)), 6),
            "all_fault_false_wake_rate": round(float(np.mean(all_fault_wakes)), 6),
        }

    @torch.no_grad()
    def get_pi_triple(self, rgb_b, depth_b, thermal_b):
        """Stage-unprivileged 3-sensor reliability scoring on calibrated common scale."""
        pr1, pd = self.get_pi_pair(rgb_b, depth_b, 1, extra_peer_summaries=[thermal_b["summary"]])
        pr2, pt = self.get_pi_pair(rgb_b, thermal_b, 2, extra_peer_summaries=[depth_b["summary"]])
        return torch.stack((pr1, pr2)).mean(), pd, pt

    def _select_training_pair(self, row, peer_row, regime: str):
        if regime == "clean_concordant":
            return row["rgb_clean"], row["aux_clean"]
        if regime == "dark_low_light_rgb":
            return row["rgb_dark"], row["aux_clean"]
        if regime == "whiteout_glare_fog_rgb":
            return row["rgb_glare"], row["aux_clean"]
        if regime == "local_glare_rgb":
            return row.get("rgb_local_glare", row["rgb_glare"]), row["aux_clean"]
        if regime == "raw_sensor_fault_aux":
            return row["rgb_clean"], row.get("aux_raw_fault", row["aux_fault"])
        if regime == "aux_sensor_fault_shuffle":
            return row["rgb_clean"], row["aux_fault"]
        return row["rgb_clean"], peer_row["aux_clean"]

    def _training_loss(
        self,
        row,
        peer_row,
        stage,
        rng,
        *,
        concordant_only: bool = False,
        force_shell_only: bool = False,
    ) -> tuple[torch.Tensor, bool, str]:
        p = self.dream["regime_probs"]
        reg_pool = CONCORDANT_REGIME_NAMES if concordant_only else REGIME_NAMES
        weights = [p[name] for name in reg_pool]
        regime = rng.choices(reg_pool, weights=weights, k=1)[0]
        rgb, aux = self._select_training_pair(row, peer_row, regime)
        is_fault_or_conflict = regime not in CONCORDANT_REGIME_NAMES

        draw_shell = rng.random() < self.dormancy["matryoshka_shell_prob"]
        u_drop = rng.random()
        u_cont_r = rng.random()
        u_cont_a = rng.random()
        u_spatial = rng.random()
        u_side = rng.random()
        u_spatial_aux = rng.random()
        u_side_aux = rng.random()

        if force_shell_only:
            tokens = self._project(aux, stage, self.shell_k, detach_trunk_for_shell=True)
        elif concordant_only:
            tokens = self._project(aux, stage, self.active_k)
        else:
            shell = self.arm["use_dormancy"] and draw_shell
            tokens = self._project(aux, stage, self.shell_k if shell else self.active_k)
        train = self.training
        disable_rgb = False
        gate_ds = False
        pi_rgb_tokens = None
        pi_aux_tokens = None
        one = torch.ones((), device=self.device)
        if self.mode == "none":
            if u_drop < train["moddrop_rgb"]:
                disable_rgb = True
            elif u_drop < train["moddrop_rgb"] + train["moddrop_aux"]:
                tokens = tokens * 0
            pi_rgb, pi_aux = one, one
        elif self.mode == "p2f_prune":
            if draw_shell and len(tokens) > self.p2f_k > 0:
                stride_idx = torch.linspace(0, len(tokens) - 1, steps=self.p2f_k, device=tokens.device).round().long()
                tokens = tokens[stride_idx]
            if u_drop < train["moddrop_rgb"]:
                disable_rgb = True
            elif u_drop < train["moddrop_rgb"] + train["moddrop_aux"]:
                tokens = tokens * 0
            pi_rgb, pi_aux = one, one
        elif self.mode == "pixel_luminance_3line":
            pi_rgb, pi_aux = self._heuristic(rgb, aux)
            gate_ds = self.arm["gate_deepstack"]
        else:
            pi_rgb, pi_aux, gate_ds, pi_rgb_tokens, pi_aux_tokens = sample_regime_blind_reliability_weights(
                train,
                u_drop,
                u_cont_r,
                u_cont_a,
                learned=self.learned,
                gate_ds_cfg=self.arm["gate_deepstack"],
                device=self.device,
                n_rgb_tokens=len(rgb["embeds"]),
                n_aux_tokens=len(tokens),
                u_spatial=u_spatial,
                u_side=u_side,
                u_spatial_aux=u_spatial_aux,
                u_side_aux=u_side_aux,
                token_spatial=self.use_token_spatial,
            )

        route = self.mode if self.arm["inject_attention"] else "none"
        inputs = {k: v for k, v in rgb.items() if k != "unimodal_true_prob"}
        aux_entry = (tokens, pi_aux, pi_aux_tokens) if pi_aux_tokens is not None else (tokens, pi_aux)
        logits = self.backbone.forward_vlm_4choice(
            inputs,
            [aux_entry],
            row["question"],
            pi_rgb,
            route,
            gate_ds,
            drop_rgb_zero=disable_rgb,
            bias_cross_stream_visual=self.arm.get("bias_cross_stream_visual", False),
            pi_rgb_tokens=pi_rgb_tokens,
            gate_deepstack_tokenwise=self.use_deepstack_tokenwise,
            deepstack_gate_power=self.deepstack_gate_power,
        )
        target = torch.tensor([row["answer_idx"]], device=self.device, dtype=torch.long)
        loss = F.cross_entropy(logits.unsqueeze(0), target)
        slot = self.slots[stage]
        if slot is not None and not force_shell_only:
            loss = loss + self.dream["ortho_reg_weight"] * slot.subspace_diversity_penalty()
        return loss, is_fault_or_conflict, regime

    def _train_adapter(self, stage, train_data):
        adapter = self.adapters[stage]
        slot = self.slots[stage]
        use_decoupled = bool(
            self.arm["use_dormancy"] and self.adapter_training_mode == "concordant_detached_shell"
        )
        eff_mode = "concordant_detached_shell" if use_decoupled else "legacy_mixed_dream"
        train = self.training
        _, _, n_epochs = resolve_stage_budget(self.cfg)
        shell_epochs = int(self.cfg.get("octosense_benchmark", {}).get("detached_shell_epochs", 1)) if use_decoupled else 0
        if use_decoupled and shell_epochs < 1:
            raise ValueError(f"detached_shell_epochs must be >= 1, got {shell_epochs}")
        accumulation = train["grad_accum_steps"]
        count = len(train_data)
        offset = train["conflict_offset"] % count or 1
        total = count * n_epochs

        if use_decoupled:
            adapter.shell_queries.requires_grad_(False)
            params = [p for name, p in adapter.named_parameters() if name != "shell_queries"]
        else:
            params = list(adapter.parameters())
        if slot is not None:
            params.extend(slot.parameters())

        optimizer = torch.optim.AdamW(params, lr=train["adapter_lr"], weight_decay=train["weight_decay"])
        optimizer.zero_grad()
        steps = 0
        fault_conflict_steps = 0
        active_regime_hist: dict[str, int] = {}
        for epoch in range(n_epochs):
            order = list(range(count))
            random.Random(self.seed + epoch * 31).shuffle(order)
            for idx in order:
                rng = random.Random(steps * 17 + self.seed + epoch * 131)
                peer_row = train_data[(idx + offset) % count]
                loss, is_fc, reg_name = self._training_loss(
                    train_data[idx],
                    peer_row,
                    stage,
                    rng,
                    concordant_only=use_decoupled,
                    force_shell_only=False,
                )
                active_regime_hist[reg_name] = active_regime_hist.get(reg_name, 0) + 1
                if is_fc:
                    fault_conflict_steps += 1
                block_size = min(accumulation, total - (steps // accumulation) * accumulation)
                (loss / block_size).backward()
                steps += 1
                if steps % accumulation == 0 or steps == total:
                    torch.nn.utils.clip_grad_norm_(params, train["grad_clip_norm"], error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad()

        detached_shell_steps = 0
        max_trunk_slot_drift = 0.0
        shell_stop_grad_verified = False
        shell_regime_hist: dict[str, int] = {}
        if use_decoupled:
            if fault_conflict_steps != 0 or not set(active_regime_hist).issubset(CONCORDANT_REGIME_NAMES):
                raise RuntimeError("concordant_detached_shell leaked fault/conflict step into visual adapter fit")
            for p in params:
                p.requires_grad_(False)
            if slot is not None:
                slot.eval().requires_grad_(False)
            trunk_snapshot = [p.detach().clone() for p in params]
            adapter.shell_queries.requires_grad_(True)
            shell_params = [adapter.shell_queries]
            shell_opt = torch.optim.AdamW(shell_params, lr=train["adapter_lr"], weight_decay=train["weight_decay"])
            shell_opt.zero_grad()
            shell_total = count * shell_epochs
            for sh_epoch in range(shell_epochs):
                sh_order = list(range(count))
                random.Random(self.seed + (n_epochs + sh_epoch) * 31).shuffle(sh_order)
                for idx in sh_order:
                    rng = random.Random(
                        (total + detached_shell_steps) * 17 + self.seed + (n_epochs + sh_epoch) * 131
                    )
                    peer_row = train_data[(idx + offset) % count]
                    sh_loss, sh_fc, sh_reg = self._training_loss(
                        train_data[idx],
                        peer_row,
                        stage,
                        rng,
                        concordant_only=True,
                        force_shell_only=True,
                    )
                    shell_regime_hist[sh_reg] = shell_regime_hist.get(sh_reg, 0) + 1
                    if sh_fc or sh_reg not in CONCORDANT_REGIME_NAMES:
                        raise RuntimeError("Detached shell query pass sampled non-concordant regime")
                    sh_block = min(
                        accumulation, shell_total - (detached_shell_steps // accumulation) * accumulation
                    )
                    (sh_loss / sh_block).backward()
                    detached_shell_steps += 1
                    if detached_shell_steps % accumulation == 0 or detached_shell_steps == shell_total:
                        torch.nn.utils.clip_grad_norm_(shell_params, train["grad_clip_norm"], error_if_nonfinite=True)
                        shell_opt.step()
                        shell_opt.zero_grad()
            adapter.shell_queries.requires_grad_(False)
            for p_now, p_ref in zip(params, trunk_snapshot, strict=True):
                drift = float((p_now.detach() - p_ref).abs().max().item())
                max_trunk_slot_drift = max(max_trunk_slot_drift, drift)
            if max_trunk_slot_drift > 0.0:
                raise RuntimeError(
                    f"Stop-gradient violation: trunk/OrthoSlot drifted by {max_trunk_slot_drift} during shell_queries fit"
                )
            shell_stop_grad_verified = True

        self.stage_adapter_grad_reports[stage] = {
            "adapter_training_mode": eff_mode,
            "detached_shell_epochs": int(shell_epochs),
            "active_concordant_micro_steps": int(steps if use_decoupled else (steps - fault_conflict_steps)),
            "mixed_dream_micro_steps": int(0 if use_decoupled else steps),
            "detached_shell_micro_steps": int(detached_shell_steps),
            "fault_or_conflict_adapter_micro_steps": int(fault_conflict_steps),
            "active_regime_histogram": {k: int(v) for k, v in sorted(active_regime_hist.items())},
            "shell_regime_histogram": {k: int(v) for k, v in sorted(shell_regime_hist.items())},
            "trunk_slot_max_abs_drift_during_shell_fit": float(max_trunk_slot_drift),
            "shell_stop_grad_verified": bool(shell_stop_grad_verified),
        }
