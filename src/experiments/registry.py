"""Resolve the protocol once. Training, inference and provenance consume the same arm plan."""
import hashlib

from src.config import NYU_FLIR_CONFIG, OCTOSENSE_CONFIG, validate_config, validate_octosense_config

ARMS = ("B0", "B1", "B2", "B3", "B4", "M1")
OCTOSENSE_ARMS = ("B0", "B1", "B2", "B3", "B4", "B5_P2F", "M1_stream", "M1")

# Named immutable protocol constants for control-arm DeepStack reference powers
BASELINE_LINEAR_DEEPSTACK_POWER: float = 1.0
STREAM_CONTROL_DEEPSTACK_POWER: float = 0.50

PROBE_CONDITIONS = (
    "T0_Text_Only",
    "T1_RGB_Clean",
    "T1_RGB_Dark",
    "T1_RGB_Glare",
    "T2_Native_Thermal",
    "T3_Native_Thermal_Mismatch",
    "A2_Aux_ZeroInit",
    "A3_Aux_Trained",
    "A3_Aux_Mismatch",
    "A4_Fused_EqualWeight_Dark",
    "A4_Fused_EqualWeight_Glare",
    "A5_Fused_LogRelBias_Dark",
    "A5_Fused_LogRelBias_Glare",
)


def protocol(mode: str = "nyu_flir_2b"):
    if mode == "probe_stage2":
        return {
            "id": "STAGE2-PROBE",
            "scope": "stage2_thermal_readability_and_interface_probe",
            "stages": ["thermal"],
            "probes": list(PROBE_CONDITIONS),
            "base_config_file_sha256": hashlib.sha256(NYU_FLIR_CONFIG.read_bytes()).hexdigest(),
        }
    if mode == "octosense_8b":
        return {
            "id": "OCTOSENSE-8B",
            "scope": "full_8b_aligned_same_scene_3sensor_benchmark",
            "stages": ["depth", "thermal"],
            "three_sensor": "aligned_same_scene_3sensor",
            "arms": list(OCTOSENSE_ARMS),
            "octosense_config_file_sha256": hashlib.sha256(OCTOSENSE_CONFIG.read_bytes()).hexdigest(),
        }
    return {
        "id": "NYU-FLIR-2B",
        "scope": "diagnostic_only",
        "stages": ["depth", "thermal"],
        "three_sensor": "independent_scene_probes",
        "arms": list(ARMS),
        "base_config_file_sha256": hashlib.sha256(NYU_FLIR_CONFIG.read_bytes()).hexdigest(),
    }


def _make_arm_builder(cfg):
    m = cfg["method"]
    p = m["log_reliability"]
    base_tok_dim = int(p["token_descriptor_dim"])
    phys_tok_dim = int(p["patch_physics_descriptor_dim"])

    def arm(
        name,
        mode,
        *,
        deep=False,
        deep_tokenwise=False,
        deep_power=BASELINE_LINEAR_DEEPSTACK_POWER,
        slot=False,
        project=False,
        shared=False,
        dormancy=False,
        wake_rule="legacy_or",
        wake_need_mode="global_mean",
        weighted_shell=False,
        pool_2d=False,
        token_spatial=False,
        patch_physics_rgb=False,
        patch_physics_aux=False,
        cal_split=False,
        route_sharpen=False,
        head=True,
        inject=True,
        cross_visual=False,
        p2f_budget: int | None = None,
        cal_anchor_mode: str | None = None,
        cal_pool_mode: str | None = None,
        adapter_train_mode: str | None = None,
        safety_floor_mode: str | None = None,
    ):
        use_rel = head and mode in ("sdpa_4d_log_bias", "multiplicative_embed", "p2f_prune")
        use_tok = bool(token_spatial and use_rel and mode in ("sdpa_4d_log_bias", "p2f_prune"))
        eff_phys_rgb = bool(patch_physics_rgb and use_tok and mode == "sdpa_4d_log_bias")
        eff_phys_aux = bool(patch_physics_aux and use_tok)
        rgb_tok_dim = (base_tok_dim + (phys_tok_dim if eff_phys_rgb else 0)) if (use_tok and mode == "sdpa_4d_log_bias") else 0
        aux_tok_dim = (base_tok_dim + (phys_tok_dim if eff_phys_aux else 0)) if use_tok else 0
        eff_wake_need = (
            wake_need_mode if (dormancy and wake_rule == "fault_safe_utility" and use_tok)
            else ("global_mean" if dormancy else "none")
        )
        spec = dict(
            name=name,
            routing_mode=mode,
            gate_deepstack=deep,
            gate_deepstack_tokenwise=bool(deep and deep_tokenwise and use_tok and mode == "sdpa_4d_log_bias"),
            deepstack_gate_power=float(deep_power) if deep else BASELINE_LINEAR_DEEPSTACK_POWER,
            use_slot=slot,
            use_ortho=slot and project,
            shared_resampler=shared,
            use_dormancy=dormancy,
            wake_rule=wake_rule if dormancy else "none",
            wake_need_mode=eff_wake_need,
            weighted_shell_pool=bool(dormancy and weighted_shell and pool_2d and use_tok),
            spatial_pool_2d=bool(pool_2d),
            token_spatial_reliability=use_tok,
            use_patch_physics_rgb=eff_phys_rgb,
            use_patch_physics_aux=eff_phys_aux,
            rgb_token_descriptor_dim=rgb_tok_dim,
            aux_token_descriptor_dim=aux_tok_dim,
            use_calibration_split=bool(cal_split and use_rel),
            use_routing_sharpen=bool(route_sharpen and use_rel),
            use_reliability=use_rel,
            inject_attention=bool(inject and mode not in ("none", "p2f_prune")),
            bias_cross_stream_visual=cross_visual and mode in ("sdpa_4d_log_bias", "pixel_luminance_3line"),
        )
        if p2f_budget is not None:
            spec["p2f_budget_tokens"] = int(p2f_budget) if mode == "p2f_prune" else 0
        if cal_anchor_mode is not None:
            spec["calibration_anchor_mode"] = cal_anchor_mode if bool(route_sharpen and use_rel) else "none"
        if cal_pool_mode is not None:
            spec["calibration_pool_mode"] = cal_pool_mode if bool(cal_split and use_rel) else "none"
        if adapter_train_mode is not None:
            spec["adapter_training_mode"] = (
                "none" if name == "B0" else (adapter_train_mode if dormancy else "legacy_mixed_dream")
            )
        if safety_floor_mode is not None:
            spec["aux_safety_floor_mode"] = (
                "none"
                if not dormancy
                else (
                    safety_floor_mode
                    if bool(route_sharpen and use_rel and wake_rule == "fault_safe_utility")
                    else "fixed_absolute"
                )
            )
        return spec

    return arm


def resolve_arms(cfg):
    validate_config(cfg)
    m = cfg["method"]
    p, o, d = m["log_reliability"], m["ortho_graft"], m["dormancy"]
    ctrl_cal = bool(p["control_arms_share_calibration"])
    arm = _make_arm_builder(cfg)

    return [
        arm("B0", "none"),
        arm("B1", "multiplicative_embed", cal_split=ctrl_cal, route_sharpen=ctrl_cal),
        arm("B2", "pixel_luminance_3line", deep=True, deep_power=BASELINE_LINEAR_DEEPSTACK_POWER),
        arm("B3", "none"),
        arm(
            "B4",
            "sdpa_4d_log_bias",
            deep=True,
            deep_power=BASELINE_LINEAR_DEEPSTACK_POWER,
            shared=True,
            cross_visual=True,
            cal_split=ctrl_cal,
            route_sharpen=ctrl_cal,
        ),
        arm(
            "M1",
            p["routing_mode"],
            deep=p["gate_deepstack_residuals"],
            deep_tokenwise=p["gate_deepstack_tokenwise"],
            deep_power=p["deepstack_gate_power"],
            slot=o["enabled"],
            project=o["enforce_gram_schmidt_projection"],
            dormancy=d["enabled"],
            wake_rule=d["wake_rule"],
            wake_need_mode=d["wake_need_mode"],
            weighted_shell=d["weighted_shell_pool"],
            pool_2d=o["spatial_pool_2d"],
            token_spatial=p["token_spatial_reliability"],
            patch_physics_rgb=p["use_patch_physics_rgb"],
            patch_physics_aux=p["use_patch_physics_aux"],
            cal_split=p["calibration_split_enabled"],
            route_sharpen=p["routing_sharpen_enabled"],
            head=p["learned_head"],
            inject=p["inject_attention"],
            cross_visual=p["bias_cross_stream_visual"],
        ),
    ]


def resolve_octosense_arms(cfg):
    """Resolve the 8 benchmark variants (B0..B4, B5_P2F, M1_stream, M1)."""
    validate_octosense_config(cfg)
    m = cfg["method"]
    p, o, d = m["log_reliability"], m["ortho_graft"], m["dormancy"]
    ctrl_cal = bool(p["control_arms_share_calibration"])
    octob = cfg["octosense_benchmark"]
    p2f_k = int(octob["p2f_baseline"]["budget_tokens"])
    anc_mode = octob.get("calibration_anchor_mode")
    pool_mode = octob.get("calibration_pool_mode")
    ad_mode = octob.get("adapter_training_mode")
    sf_mode = octob.get("aux_safety_floor_mode")
    octo_cal_kw = dict(
        cal_anchor_mode=anc_mode,
        cal_pool_mode=pool_mode,
        adapter_train_mode=ad_mode,
        safety_floor_mode=sf_mode,
    )
    arm = _make_arm_builder(cfg)

    return [
        arm("B0", "none", p2f_budget=0, **octo_cal_kw),
        arm("B1", "multiplicative_embed", cal_split=ctrl_cal, route_sharpen=ctrl_cal, p2f_budget=0, **octo_cal_kw),
        arm(
            "B2",
            "pixel_luminance_3line",
            deep=True,
            deep_power=BASELINE_LINEAR_DEEPSTACK_POWER,
            p2f_budget=0,
            **octo_cal_kw,
        ),
        arm("B3", "none", p2f_budget=0, **octo_cal_kw),
        arm(
            "B4",
            "sdpa_4d_log_bias",
            deep=True,
            deep_power=BASELINE_LINEAR_DEEPSTACK_POWER,
            shared=True,
            cross_visual=True,
            cal_split=ctrl_cal,
            route_sharpen=ctrl_cal,
            p2f_budget=0,
            **octo_cal_kw,
        ),
        arm(
            "B5_P2F",
            "p2f_prune",
            pool_2d=True,
            token_spatial=True,
            cal_split=ctrl_cal,
            route_sharpen=False,
            inject=False,
            p2f_budget=p2f_k,
            **octo_cal_kw,
        ),
        arm(
            "M1_stream",
            "sdpa_4d_log_bias",
            deep=True,
            deep_tokenwise=False,
            deep_power=STREAM_CONTROL_DEEPSTACK_POWER,
            slot=True,
            project=True,
            dormancy=True,
            wake_rule="fault_safe_utility",
            wake_need_mode="global_mean",
            weighted_shell=False,
            pool_2d=False,
            token_spatial=False,
            patch_physics_rgb=False,
            patch_physics_aux=False,
            cal_split=True,
            route_sharpen=True,
            head=True,
            inject=True,
            cross_visual=True,
            p2f_budget=0,
            **octo_cal_kw,
        ),
        arm(
            "M1",
            p["routing_mode"],
            deep=p["gate_deepstack_residuals"],
            deep_tokenwise=p["gate_deepstack_tokenwise"],
            deep_power=p["deepstack_gate_power"],
            slot=o["enabled"],
            project=o["enforce_gram_schmidt_projection"],
            dormancy=d["enabled"],
            wake_rule=d["wake_rule"],
            wake_need_mode=d["wake_need_mode"],
            weighted_shell=d["weighted_shell_pool"],
            pool_2d=o["spatial_pool_2d"],
            token_spatial=p["token_spatial_reliability"],
            patch_physics_rgb=p["use_patch_physics_rgb"],
            patch_physics_aux=p["use_patch_physics_aux"],
            cal_split=p["calibration_split_enabled"],
            route_sharpen=p["routing_sharpen_enabled"],
            head=p["learned_head"],
            inject=p["inject_attention"],
            cross_visual=p["bias_cross_stream_visual"],
            p2f_budget=0,
            **octo_cal_kw,
        ),
    ]
