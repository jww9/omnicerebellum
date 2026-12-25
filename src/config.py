"""Frozen experiment configuration, configured / profiles, and one-factor ablation patches."""
import copy
import hashlib
import math
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NYU_FLIR_CONFIG = ROOT / "configs/nyu_flir_2b.yaml"
OCTOSENSE_CONFIG = ROOT / "configs/octosense_8b.yaml"
ABLATIONS_DIR = ROOT / "configs/ablations"
OCTOSENSE_ABLATIONS_DIR = ROOT / "configs/octosense_ablations"
PROFILES_DIR = ROOT / "configs/profiles"

DEFAULT_PROFILE = "2b_default"
REGISTERED_PROFILES = {
    "2b_asym": PROFILES_DIR / "2b_asym.yaml",
    "2b_default": None,
    "2b_previt": PROFILES_DIR / "2b_previt.yaml",
    "2b_stream_cal": PROFILES_DIR / "2b_stream_cal.yaml",
    "2b_sym": PROFILES_DIR / "2b_sym.yaml",
    "2b_scalar": PROFILES_DIR / "2b_scalar.yaml",
}
PROFILE_PATCH_KEYS = {
    "2b_asym": frozenset({
        "method.dormancy.wake_need_mode",
        "method.log_reliability.use_patch_physics_rgb",
        "method.log_reliability.use_patch_physics_aux",
    }),
    "2b_previt": frozenset({
        "method.dormancy.wake_need_mode",
    }),
    "2b_stream_cal": frozenset({
        "method.ortho_graft.spatial_pool_2d",
        "method.dormancy.wake_need_mode",
        "method.dormancy.weighted_shell_pool",
        "method.log_reliability.token_spatial_reliability",
        "method.log_reliability.gate_deepstack_tokenwise",
        "method.log_reliability.use_patch_physics_rgb",
        "method.log_reliability.use_patch_physics_aux",
    }),
    "2b_sym": frozenset({
        "method.dormancy.wake_need_mode",
        "method.log_reliability.deepstack_gate_power",
        "method.log_reliability.use_patch_physics_rgb",
        "method.log_reliability.use_patch_physics_aux",
        "method.log_reliability.calibration_split_enabled",
        "method.log_reliability.routing_sharpen_enabled",
        "method.log_reliability.control_arms_share_calibration",
    }),
    "2b_scalar": frozenset({
        "method.ortho_graft.spatial_pool_2d",
        "method.dormancy.wake_need_mode",
        "method.dormancy.weighted_shell_pool",
        "method.log_reliability.token_spatial_reliability",
        "method.log_reliability.gate_deepstack_tokenwise",
        "method.log_reliability.deepstack_gate_power",
        "method.log_reliability.use_patch_physics_rgb",
        "method.log_reliability.use_patch_physics_aux",
        "method.log_reliability.calibration_split_enabled",
        "method.log_reliability.routing_sharpen_enabled",
        "method.log_reliability.control_arms_share_calibration",
    }),
}

ALLOWED_PATCHES = {
    "method.ortho_graft.enabled",
    "method.ortho_graft.enforce_gram_schmidt_projection",
    "method.ortho_graft.spatial_pool_2d",
    "method.dormancy.enabled",
    "method.dormancy.wake_rule",
    "method.dormancy.wake_need_mode",
    "method.dormancy.weighted_shell_pool",
    "method.log_reliability.routing_mode",
    "method.log_reliability.gate_deepstack_residuals",
    "method.log_reliability.gate_deepstack_tokenwise",
    "method.log_reliability.deepstack_gate_power",
    "method.log_reliability.learned_head",
    "method.log_reliability.inject_attention",
    "method.log_reliability.bias_cross_stream_visual",
    "method.log_reliability.token_spatial_reliability",
    "method.log_reliability.use_patch_physics_rgb",
    "method.log_reliability.use_patch_physics_aux",
    "method.log_reliability.calibration_split_enabled",
    "method.log_reliability.routing_sharpen_enabled",
}

OCTOSENSE_PROTOCOL_PATCHES = {
    "octosense_benchmark.calibration_anchor_mode",
    "octosense_benchmark.calibration_pool_mode",
    "octosense_benchmark.adapter_training_mode",
    "octosense_benchmark.aux_safety_floor_mode",
}

NYU_FLIR_CONFIG_EXPECTED_SHA256 = "804f18b1204b75380cf0b98ca0a5c75de9b8a93b9b7734ac802b49fed3da9694"
OCTOSENSE_CONFIG_EXPECTED_SHA256 = "070e7fdfdb3fef431899227c25dcadbd9997a99d536071ce9bc85511981c5b5e"

OCTOSENSE_ABLATION_EXPECTED_SHA256 = {
    "ablation_fixed_clean_anchor.yaml": "964632b772d6253d825cb29affdfb0be0e2d277c6b0719087ecb5cfcdd393da2",
    "ablation_fixed_safety_floor.yaml": "8c1d2bf0e89080540dfddf8a85cf00b40c1e335ea850a1b38054fe85199cbac6",
    "ablation_internal_calibration_split.yaml": "36326a237f9c710a8a44028a3e7c85ac1ad9111fd5aa02848937d89105f9aef1",
    "ablation_legacy_mixed_adapter_training.yaml": "8f3a3542dc0ddf2e6572c8a5e5f22cd9eab36898d112892ded30023e64697d4f",
    "ablation_quartile_wake_need.yaml": "85d4181318da444abb97fba9d17fd84397e433c360b6e5758dae2803f4ae8a10",
}

OCTOSENSE_ALLOWED_DELTA_FROM_2B_ASYM = frozenset({
    "backbone.active_tier",
    "method.dormancy.wake_need_mode",
    "method.log_reliability.calibration.split_fraction",
    "method.log_reliability.calibration.eval_split_fraction",
    "training.full_train_samples_per_stage",
    "training.full_eval_samples_per_split",
    "datasets.stage1_depth.hf_id",
    "datasets.stage2_thermal.hf_id",
    "eval.require_verified_groups",
    "data.group_fields",
    "data.min_caption_chars",
    "data.max_keyword_overlap",
})

PROFILE_EXPECTED_SHA256 = {
    "2b_asym": "a809bf30704c65b4f0fc0f48318d37ab4ff75f6c631a4b690520e20fad82b5b8",
    "2b_previt": "152aac73ad2a5abd768aee1e41d03adf6d009fe7e3b4305dca1369e291a4daa6",
    "2b_scalar": "710a41821b6b874b81bb69b4d0600fec024ee60645dc9e90391e82376568cab9",
    "2b_stream_cal": "5acf982f7f88a8c4372eba7fa6d6f71b80d937acb4875081697b86019f9db765",
    "2b_sym": "d5aedb52aef2c7021f6e5686a4dd9b063ba69f8def768c6043cb525e4ce07130",
}

ABLATION_EXPECTED_SHA256 = {
    "ablation_attention_off.yaml": "56b6a93afe1cb5da1e503dff01617ca0e5e865263ab15c9457fa5790733f9e53",
    "ablation_full_deepstack_power.yaml": "46f9bb5a43078b1b98c37df9403f04dc7c9706cc98e94d1574b7af72031dbeb1",
    "ablation_global_wake_need.yaml": "daaa0b11b00ae531ca14b958949b985a982fda2c49d6994dba0c7354e1b090bb",
    "ablation_legacy_wake_or.yaml": "f6d007c8edb4647f7031ba27e18943dc72a1486df35e09ee271333b1ccd9fd70",
    "ablation_multiplicative_scaling.yaml": "694e384bad97a114ffdbcba07aeaea306f2f6c3b23d24a3b3d5a1ac265b87c2c",
    "ablation_no_calibration_split.yaml": "b1ad7f76139652f9fcf03c08ebf2f2954f90e45dd0b834738cc6e072e53e09d8",
    "ablation_no_cross_stream_visual_bias.yaml": "87e3dfd6979b275db9a0e5b19060c4a95b42ac984bbc7091d9f2a9c08fe7a252",
    "ablation_no_deepstack_gate.yaml": "eec9cb08a765d3c543e6d139094313153a499923e8dd2a715322cfb06522dd63",
    "ablation_no_dormancy_always_on.yaml": "2b9598ee435fcbb2b3b6bd52ec862c229badb579a6b08266f0070751364109c3",
    "ablation_no_ortho_coordinator.yaml": "2f0bef427125a98fd5b93d4f8182c36d00d0e1cd595dd06f0362c8cb342ea845",
    "ablation_no_patch_physics_aux.yaml": "dbcaf7a7d29f21bf2277deb864742808cc37c9a0aa706973d8eca477108c1f4a",
    "ablation_no_patch_physics_rgb.yaml": "d589b633090a45102140f63e74773ba9ec2f9d3855aaa8c8d9868f01880b9416",
    "ablation_no_reliability.yaml": "35fab133454ecb1ade81274b46e455b631ff7967d5cb63cd3586532f6271aabe",
    "ablation_no_routing_sharpen.yaml": "83451e59e1b0038252ae63dbe9f233e455085a2842a0a4e6d8fa42dbc3de510a",
    "ablation_pixel_luminance_gate.yaml": "3836cc9129ad2d652fce86866fae98d05cca6a53d7a6b999b1188d0680d5ed4a",
    "ablation_plain_slot.yaml": "ea7141479c0459e6b002833e6a39ec697a1be5d05c323af492280e2038dc0742",
    "ablation_pool_1d.yaml": "7704f46f6da4a1d834d5d71ed759d93feec43f65493b03006ca3159a4e1d541e",
    "ablation_scalar_deepstack_gate.yaml": "98641d9a004d6ea16b458c1d15a5bec57bc6c38365300230579fa2f852d384e2",
    "ablation_scalar_reliability.yaml": "b35d31c8cfbd41f4a1be5f3b0fad1be4609bf62bb6a8435521952327b6b12f55",
    "ablation_uniform_shell.yaml": "181b684bd29dd125d8685855c0616263cfcd568da6a0bf203e38097e2c7bb789",
}

PROFILE_EXPECTED_TOKEN_DIMS = {
    "2b_scalar": (0, 0),
    "2b_sym": (4, 4),
    "2b_stream_cal": (0, 0),
    "2b_previt": (7, 7),
    "2b_default": (7, 7),
    "2b_asym": (7, 4),
}


def _verify_immutable_sha256(path: Path, expected_sha256: str, label: str) -> str:
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Immutable {label} content hash mismatch: {actual} != {expected_sha256}")
    return actual


def _verify_registered_ablation_if_canonical(ablation_path, *, allow_octosense_protocol_dir: bool = False) -> str | None:
    if ablation_path is None:
        return None
    ab_res = Path(ablation_path).resolve()
    if ab_res.parent == ABLATIONS_DIR.resolve():
        expected = ABLATION_EXPECTED_SHA256.get(ab_res.name)
        if expected is None:
            raise ValueError(f"Unregistered ablation file inside configs/ablations/: {ab_res.name}")
        return _verify_immutable_sha256(ab_res, expected, f"ablation {ab_res.name}")
    if allow_octosense_protocol_dir and ab_res.parent == OCTOSENSE_ABLATIONS_DIR.resolve():
        expected = OCTOSENSE_ABLATION_EXPECTED_SHA256.get(ab_res.name)
        if expected is None:
            raise ValueError(f"Unregistered OctoSense ablation file inside configs/octosense_ablations/: {ab_res.name}")
        return _verify_immutable_sha256(ab_res, expected, f"OctoSense ablation {ab_res.name}")
    return None


def _resolved_m1_token_dims(cfg: dict) -> tuple[int, int]:
    p = cfg["method"]["log_reliability"]
    use_rel = bool(p["learned_head"] and p["routing_mode"] in ("sdpa_4d_log_bias", "multiplicative_embed"))
    use_tok = bool(p["token_spatial_reliability"] and use_rel and p["routing_mode"] == "sdpa_4d_log_bias")
    if not use_tok:
        return (0, 0)
    base_d = int(p["token_descriptor_dim"])
    phys_d = int(p["patch_physics_descriptor_dim"])
    return (
        base_d + (phys_d if p["use_patch_physics_rgb"] else 0),
        base_d + (phys_d if p["use_patch_physics_aux"] else 0),
    )


def resolve_backbone_id(cfg):
    tier = cfg["backbone"]["active_tier"]
    if tier == "smoke":
        return cfg["backbone"]["smoke_model_id"]
    if tier == "main":
        return cfg["backbone"]["main_model_id"]
    raise ValueError(f"Unsupported backbone active_tier: {tier}")


def resolve_stage_budget(cfg):
    tier = cfg["backbone"]["active_tier"]
    train = cfg["training"]
    if tier == "smoke":
        return (
            train["smoke_train_samples_per_stage"],
            train["smoke_eval_samples_per_split"],
            train["smoke_epochs_per_stage"],
        )
    if tier == "main":
        return (
            train["full_train_samples_per_stage"],
            train["full_eval_samples_per_split"],
            train["full_epochs_per_stage"],
        )
    raise ValueError(f"Unsupported backbone active_tier: {tier}")


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return mapping


def read_yaml(path):
    obj = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    if not isinstance(obj, dict):
        raise ValueError(f"Mapping required in {path}")
    return obj


def leaves(obj, prefix=""):
    for key, val in obj.items():
        path = prefix + key
        if isinstance(val, dict):
            if not val:
                raise ValueError(f"Empty configuration section {path}")
            yield from leaves(val, path + ".")
        else:
            yield path, val


def deep_merge_dict(base, patch):
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if key not in base:
            raise ValueError(f"Unknown key {key}")
        merged[key] = deep_merge_dict(base[key], value) if isinstance(value, dict) else value
    return merged


def validate_cli_config_paths(
    config_path=NYU_FLIR_CONFIG,
    ablation_path=None,
    profile: str = DEFAULT_PROFILE,
    *,
    expected_base: Path = NYU_FLIR_CONFIG,
) -> None:
    """Strict canonical path governance for CLI and cloud job entrypoints."""
    cfg_resolved = Path(config_path).resolve()
    if not cfg_resolved.is_file() or cfg_resolved != expected_base.resolve():
        raise ValueError(f"--config must resolve strictly to {expected_base.resolve()}, got {config_path}")
    if expected_base.resolve() == NYU_FLIR_CONFIG.resolve():
        _verify_immutable_sha256(cfg_resolved, NYU_FLIR_CONFIG_EXPECTED_SHA256, "configs/nyu_flir_2b.yaml")
    elif expected_base.resolve() == OCTOSENSE_CONFIG.resolve():
        _verify_immutable_sha256(cfg_resolved, OCTOSENSE_CONFIG_EXPECTED_SHA256, "configs/octosense_8b.yaml")
    if profile not in REGISTERED_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; allowed={sorted(REGISTERED_PROFILES)}")
    if profile != DEFAULT_PROFILE:
        if expected_base.resolve() != NYU_FLIR_CONFIG.resolve():
            raise ValueError("2B --profile cannot be combined with OctoSense configuration")
        prof_path = REGISTERED_PROFILES[profile]
        if prof_path is None or not prof_path.resolve().is_file() or prof_path.resolve().parent != PROFILES_DIR.resolve():
            raise ValueError(f"Invalid pre-registered profile file for {profile!r}")
        if ablation_path is not None:
            raise ValueError("Single-factor --ablation cannot be combined with a non-default --profile")
    if ablation_path is not None:
        ab_resolved = Path(ablation_path).resolve()
        is_octo_base = expected_base.resolve() == OCTOSENSE_CONFIG.resolve()
        allowed_ab_dirs = (
            {ABLATIONS_DIR.resolve(), OCTOSENSE_ABLATIONS_DIR.resolve()} if is_octo_base else {ABLATIONS_DIR.resolve()}
        )
        if (not ab_resolved.is_file()
                or ab_resolved.suffix != ".yaml"
                or ab_resolved.parent not in allowed_ab_dirs):
            raise ValueError(f"--ablation must resolve to a registered YAML inside {sorted(str(d) for d in allowed_ab_dirs)}")
        _verify_registered_ablation_if_canonical(ab_resolved, allow_octosense_protocol_dir=is_octo_base)


def validate_config(
    cfg,
    *,
    allow_main_tier: bool = False,
    reference_yaml: Path = NYU_FLIR_CONFIG,
    ignored_reference_keys: frozenset[str] = frozenset(),
):
    from src.data import validate_data_config
    if Path(reference_yaml).resolve() == NYU_FLIR_CONFIG.resolve():
        _verify_immutable_sha256(NYU_FLIR_CONFIG, NYU_FLIR_CONFIG_EXPECTED_SHA256, "configs/nyu_flir_2b.yaml")
    elif Path(reference_yaml).resolve() == OCTOSENSE_CONFIG.resolve():
        _verify_immutable_sha256(OCTOSENSE_CONFIG, OCTOSENSE_CONFIG_EXPECTED_SHA256, "configs/octosense_8b.yaml")
    frozen = read_yaml(reference_yaml)
    fields = dict(leaves(cfg))
    reference = {k: v for k, v in leaves(frozen) if k not in ignored_reference_keys}
    if fields.keys() != reference.keys():
        raise ValueError(f"Missing or unknown keys: {fields.keys() ^ reference.keys()}")
    for key, value in fields.items():
        proto = reference[key]
        if type(value) != type(proto) and not (type(proto) is float and type(value) is int):
            raise ValueError(f"Invalid type for {key}")
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"Non-finite value: {key}")
    validate_data_config(cfg["data"])
    if (cfg["targets_2b"] != frozen["targets_2b"]
            or cfg["targets_spatial"] != frozen["targets_spatial"]
            or cfg["probe_gates_s2"] != frozen["probe_gates_s2"]):
        raise ValueError("configured thresholds cannot be overridden")
    b, r, t = cfg["backbone"], cfg["runtime"], cfg["training"]
    allowed_tiers = ("smoke", "main") if allow_main_tier else ("smoke",)
    if b["active_tier"] not in allowed_tiers or not b["smoke_model_id"].strip() or not b["main_model_id"].strip():
        raise ValueError("2B protocol requires non-empty smoke/main model IDs with active_tier='smoke'")
    m = cfg["method"]
    o, d, p = m["ortho_graft"], m["dormancy"], m["log_reliability"]
    dream = m["counterfactual_dream"]
    if not all((b["freeze_vlm_backbone"], b["freeze_aux_encoders"], o["freeze_historical_slots"],
                o["absent_sensor_exact_zero_mask"], m["enabled"], dream["enabled"],
                dream["outcome_contrastive_target"], p["standardize_descriptors"])):
        raise ValueError("Frozen, replay-free, standardized 2B protocol required")
    if b["aux_encoder_mode"] != "shared_frozen_vlm_vit":
        raise ValueError("External sensor summaries require a validated common feature space")
    if r["precision"] != "bf16" or r["device"] != "cuda" or r["attn_implementation"] != "sdpa":
        raise ValueError("Only CUDA bf16 SDPA is supported by the real runner")
    if r["gradient_checkpointing"] or not r["sliced_target_ce"] or t["micro_batch_size"] != 1:
        raise ValueError("Unsupported 2B training settings")
    if p["routing_mode"] not in ("sdpa_4d_log_bias", "pixel_luminance_3line", "multiplicative_embed"):
        raise ValueError("Unsupported score injection method")
    if d["wake_rule"] not in ("fault_safe_utility", "legacy_or"):
        raise ValueError("Unsupported dormancy wake_rule")
    if d["wake_need_mode"] not in ("global_mean", "min_global_q_low"):
        raise ValueError("Unsupported dormancy wake_need_mode")
    if not (0.0 < d["wake_rgb_token_quantile"] <= 0.50):
        raise ValueError("wake_rgb_token_quantile must lie in (0, 0.50]")
    if (not p["bias_text_queries_only"]
            or p["intrinsic_descriptor_dim"] != 4
            or p["token_descriptor_dim"] != 4
            or p["patch_physics_descriptor_dim"] != 3
            or p["peer_descriptor_dim"] != 2
            or p["feature_descriptor_dim"] != p["intrinsic_descriptor_dim"] + p["peer_descriptor_dim"]
            or not 0 <= p["peer_agreement_weight"] <= 1
            or not 0 <= p["local_peer_agreement_weight"] <= 1
            or not 0.0 < p["deepstack_gate_power"] <= 2.0
            or p["min_descriptor_std"] <= 0
            or p["numerical_eps"] <= 0):
        raise ValueError("Invalid descriptor schema")
    phys = p["patch_physics"]
    if (not (0.0 < phys["overexposure_thresh"] < 1.0)
            or phys["contrast_denom_floor"] <= 0
            or phys["grad_energy_scale"] <= 0):
        raise ValueError("Invalid patch_physics descriptor parameters")
    cal = p["calibration"]
    if (not (0.0 < cal["split_fraction"] <= 0.5)
            or cal["min_samples"] < 2
            or type(cal["min_mandatory_group_disjoint_samples"]) is not int
            or not (2 <= cal["min_mandatory_group_disjoint_samples"] <= 64)
            or cal["platt_lr"] <= 0
            or cal["platt_steps"] <= 0
            or cal["platt_l2_reg"] < 0
            or not (0.0 < cal["platt_min_slope"] <= cal["platt_max_slope"])
            or cal["ece_bins"] < 2
            or cal["sharpen_alpha"] <= 0
            or not (0.0 < cal["clean_anchor"] < 1.0)
            or cal["max_logit_shift"] <= 0):
        raise ValueError("Invalid calibration or routing sharpening configuration")
    lum, target = p["luminance"], p["outcome"]
    if (lum["bins"] < 2 or not 0 <= lum["brightness_weight"] <= 1 or not 0 < lum["floor"] < 1
            or target["num_choices"] != 4 or target["sharpness"] <= 0
            or not 0 <= target["chance_margin"] < 0.75
            or not 0 <= target["floor"] < 0.5 or not 0 <= p["heuristic_spike_thresh"] <= 1):
        raise ValueError("Invalid score or supervision settings")
    if not 0 < d["shell_tokens"] < d["active_tokens"] or p["ref_span_tokens"] <= 0:
        raise ValueError("Invalid token budget")
    if (not dream["track_conflict"]
            or dream["rel_loss_weight"] <= 0
            or dream["token_uniform_anchor_weight"] < 0
            or dream["token_self_contrast_weight"] < 0
            or not 0 < dream["token_self_contrast_margin"] < 1
            or not 0 < dream["token_self_contrast_min_target"] <= 1
            or dream["token_self_collapse_noise_std"] < 0
            or dream["token_collapse_min_scale"] <= 0
            or not 0.5 <= dream["patch_physics_collapse_high_q"] < 1.0
            or dream["ortho_reg_weight"] < 0):
        raise ValueError("Unsupported training or conflict diagnostics")
    if dream["replay_buffer_size"] != 0:
        raise ValueError("Replay buffer must be empty")
    probs = dream["regime_probs"]
    if abs(sum(probs.values()) - 1) > 1e-8 or not 0 < sum(
        probs[k] for k in ("clean_concordant", "dark_low_light_rgb", "whiteout_glare_fog_rgb", "local_glare_rgb")
    ):
        raise ValueError("Invalid regime distribution")
    if not all(0 <= x <= 1 for x in (
        *probs.values(),
        d["surprise_quantile_calib"],
        d["matryoshka_shell_prob"],
        d["rgb_reliability_wake_thresh"],
        d["aux_safety_floor"],
        d["min_utility_wake_thresh"],
        t["blind_drop_rgb"],
        t["blind_drop_aux"],
        t["spatial_blind_drop_prob"],
        t["moddrop_rgb"],
        t["moddrop_aux"],
        t["moddrop_aux"] + t["moddrop_rgb"],
    )):
        raise ValueError("Invalid probability or quantile")
    if d["utility_surprise_beta"] < 0 or p["token_gamma"] < 0:
        raise ValueError("Non-negative surprise beta and token_gamma required")
    if (t["blind_drop_rgb"] + t["blind_drop_aux"] > 1.0
            or not (0 < t["blind_rgb_precision"] <= t["blind_low_precision_max"] < t["blind_high_precision_min"] <= 1.0)
            or not (0 < t["blind_aux_precision"] <= t["blind_low_precision_max"])):
        raise ValueError("Invalid training reliability sampling bounds")
    if not all(0 < v <= 1 for v in cfg["targets_2b"].values()):
        raise ValueError("Invalid acceptance threshold")
    if not all(0 < v <= 1 for v in cfg["targets_spatial"].values()):
        raise ValueError("Invalid  acceptance threshold")
    ev = cfg["eval"]
    if (not (0.0 <= ev["token_mask_neg_thresh"] < ev["token_mask_pos_thresh"] <= 1.0)
            or not (0.0 < ev["attn_bad_region_mask_thresh"] < 1.0)):
        raise ValueError("Invalid eval token mask thresholds")
    pg = cfg["probe_gates_s2"]
    if (not (0 < pg["max_text_only_acc"] <= 1)
            or not (-1.0 <= pg["min_trained_aux_vs_native_gap"] <= 0.0)
            or not all(0 < pg[k] <= 1 for k in (
                "min_native_thermal_gain_over_text",
                "min_native_thermal_gain_over_mismatch",
                "min_trained_aux_gain_over_mismatch",
                "min_logrel_gain_over_degraded_rgb",
            ))):
        raise ValueError("Invalid Stage-2 probe diagnostic threshold")
    if min(t[k] for k in ("reliability_steps", "adapter_lr", "reliability_lr", "grad_accum_steps",
                           "smoke_epochs_per_stage", "full_epochs_per_stage", "grad_clip_norm")) <= 0:
        raise ValueError("Nonpositive training settings")
    if (t["full_train_samples_per_stage"] < t["smoke_train_samples_per_stage"]
            or t["full_eval_samples_per_split"] < t["smoke_eval_samples_per_split"]
            or t["full_eval_samples_per_split"] % 2):
        raise ValueError("Full benchmark sample budget must be even and >= smoke budget")
    if t["smoke_eval_samples_per_split"] % 2 or min(t["smoke_eval_samples_per_split"],
                                                     t["smoke_train_samples_per_stage"]) < 4:
        raise ValueError("Need four distinct choices and balanced 3S-A directions")
    if not (0 < p["min_precision_eps"] < 1 and 0 < p["init_layer_gamma"]):
        raise ValueError("Invalid attention settings")
    if not 0 < o["adapter_max_attn_mix"] <= 1:
        raise ValueError("Invalid adapter_max_attn_mix")
    if min(o["slot_rank"], o["adapter_rank"], o["max_log_rms_drift"], t["reliability_hidden_dim"], t["query_init_std"]) <= 0:
        raise ValueError("Invalid adapter or score head shape")
    if min(t["weight_decay"], t["reliability_weight_decay"]) < 0 or not all(0 < x <= 1 for x in (
            p["heuristic_fault_precision"], p["heuristic_clean_precision"],
            t["blind_rgb_precision"], t["blind_aux_precision"])):
        raise ValueError("Invalid regularization or precision")
    corruption = cfg["corruption"]
    if min(v for _, v in leaves(corruption)) < 0 or max(
        corruption["dark"]["exposure_scale"],
        corruption["glare"]["atmospheric_veil"],
        corruption["glare"]["contrast_keep"],
        corruption["local_glare"]["atmospheric_veil"],
        corruption["local_glare"]["contrast_keep"],
    ) > 1:
        raise ValueError("Invalid sensor corruption range")
    lg, rf = corruption["local_glare"], corruption["raw_fault"]
    if (not (0 < lg["min_area_frac"] <= lg["max_area_frac"] <= 1.0)
            or not (1 <= lg["num_modes"] <= 5)
            or not (0 < lg["rect_aspect_min"] <= lg["rect_aspect_max"])
            or not (0 < lg["rect_side_min"] <= lg["rect_side_max"] <= 1.0)
            or lg["min_spatial_scale_eps"] <= 0
            or not (0 < rf["min_block_frac"] <= rf["max_block_frac"] <= 1.0)
            or not (0 <= rf["dead_fill_value"] <= 1.0)
            or not (0 <= rf["spike_prob"] <= 1.0)
            or not (0 <= rf["spike_value"] <= 1.0)
            or not (0 < rf["spike_positive_prob"] < 1.0)
            or rf["min_spatial_scale_eps"] <= 0
            or not 0 <= corruption["fault"]["dead_channel_ratio"] <= 1
            or corruption["dark"]["photon_scale"] <= 0):
        raise ValueError("Invalid corruption configuration")


def verify_octosense_parity_with_2b_asym(
    octo_base: dict | None = None,
    *,
    allowed_ablation_keys: frozenset[str] = frozenset(),
) -> None:
    """Enforce single-source hyperparameter parity between `nyu_flir_2b.yaml + 2b_asym` and `octosense_8b.yaml`."""
    asym_leaves = dict(leaves(load_config(NYU_FLIR_CONFIG, profile="2b_asym")))
    octo_doc = read_yaml(OCTOSENSE_CONFIG) if octo_base is None else octo_base
    octo_leaves = {
        k: v
        for k, v in leaves(octo_doc)
        if not k.startswith("octosense_benchmark.") and not k.startswith("targets_octosense.")
    }
    allowed = OCTOSENSE_ALLOWED_DELTA_FROM_2B_ASYM | frozenset(allowed_ablation_keys)
    unexpected_keys = (set(asym_leaves) ^ set(octo_leaves)) - OCTOSENSE_ALLOWED_DELTA_FROM_2B_ASYM
    if unexpected_keys:
        raise ValueError(f"OctoSense config schema drifted from nyu_flir_2b.yaml on unwhitelisted keys: {sorted(unexpected_keys)}")
    drifted = [
        k
        for k in sorted(set(asym_leaves) & set(octo_leaves))
        if k not in allowed and asym_leaves[k] != octo_leaves[k]
    ]
    if drifted:
        raise ValueError(f"OctoSense config values drifted from 2b_asym base on shared keys: {drifted}")


def validate_octosense_config(cfg):
    verify_octosense_parity_with_2b_asym()
    validate_config(
        cfg,
        allow_main_tier=True,
        reference_yaml=OCTOSENSE_CONFIG,
    )
    frozen = read_yaml(OCTOSENSE_CONFIG)
    if cfg["targets_octosense"] != frozen["targets_octosense"]:
        raise ValueError("configured OctoSense thresholds cannot be overridden")
    if cfg["backbone"]["active_tier"] != "main" or not cfg["eval"]["require_verified_groups"]:
        raise ValueError("OctoSense protocol requires active_tier='main' and eval.require_verified_groups=True")
    cal = cfg["method"]["log_reliability"]["calibration"]
    eval_frac = float(cal["eval_split_fraction"])
    if not (0.0 < eval_frac < float(cal["split_fraction"]) <= 0.5):
        raise ValueError("OctoSense calibration requires 0 < eval_split_fraction < split_fraction <= 0.5")
    octob = cfg["octosense_benchmark"]
    p2f_k = int(octob["p2f_baseline"]["budget_tokens"])
    d = cfg["method"]["dormancy"]
    if (not octob["hf_id"].strip()
            or not re.fullmatch(r"[0-9a-f]{40}", str(octob.get("hf_revision", "")))
            or octob["platform"] != "car"
            or octob["min_bag_duration_sec"] <= 0
            or not (0.0 <= octob["candidate_headroom_ratio"] <= 2.0)
            or octob["candidate_headroom_min_extra"] < 0
            or octob["min_bags_per_train_stage"] < 4
            or octob["min_bags_test_pool"] < 4
            or octob["max_frames_per_bag"] < 1
            or octob["min_window_spacing_sec"] <= 0
            or not (0.0 < octob["max_window_lidar_sync_sec"] <= 2.0)
            or not (0.0 < octob["min_valid_depth_fraction"] < 1.0)
            or not (0.0 < octob["max_rgb_lidar_sync_ms"] <= 50.0)
            or not (0.0 < octob["max_ir_rgb_sync_ms"] <= 50.0)
            or not (-1.0 <= octob["rectify_stereo_alpha"] <= 1.0)
            or not (0.0 < octob["max_distractor_embed_cos"] < 1.0)
            or octob["max_distractor_keyword_overlap"] < 0
            or cfg["data"]["max_keyword_overlap"] != octob["max_distractor_keyword_overlap"]
            or not (int(d["shell_tokens"]) <= p2f_k < int(d["active_tokens"]))):
        raise ValueError("Invalid octosense_benchmark or P2F token budget configuration")
    if (
            octob.get("calibration_anchor_mode") not in ("self_clean_ref", "fixed_clean_anchor")
            or octob.get("calibration_pool_mode") not in ("external_disjoint_train_bags", "internal_stage_split")
            or int(octob.get("external_calib_fit_samples", 0)) < 4
            or int(octob.get("external_calib_eval_samples", 0)) < 4
            or int(octob.get("min_bags_external_calib_split", 0)) < 4
        ):
        raise ValueError("Invalid calibration anchor or external calibration pool configuration")
    if (
                octob.get("adapter_training_mode") not in ("concordant_detached_shell", "legacy_mixed_dream")
                or octob.get("aux_safety_floor_mode") not in ("anchor_relative", "fixed_absolute")
                or type(octob.get("detached_shell_epochs")) is not int
                or int(octob.get("detached_shell_epochs", 0)) < 1
    ):
        raise ValueError("Invalid  adapter_training_mode, detached_shell_epochs, or aux_safety_floor_mode")
    if not all(0 < v <= 1 for v in cfg["targets_octosense"].values()):
        raise ValueError("Invalid OctoSense acceptance threshold")


def load_config(config_path=NYU_FLIR_CONFIG, ablation_path=None, *, profile: str = DEFAULT_PROFILE, strict_paths: bool = False):
    if strict_paths:
        validate_cli_config_paths(config_path=config_path, ablation_path=ablation_path, profile=profile)
    elif Path(config_path).resolve() == NYU_FLIR_CONFIG.resolve():
        _verify_immutable_sha256(NYU_FLIR_CONFIG, NYU_FLIR_CONFIG_EXPECTED_SHA256, "configs/nyu_flir_2b.yaml")
    _verify_registered_ablation_if_canonical(ablation_path)
    if profile not in REGISTERED_PROFILES:
        raise ValueError(f"Unknown profile: {profile!r}")
    cfg = read_yaml(config_path)
    validate_config(cfg)
    if profile != DEFAULT_PROFILE:
        if ablation_path is not None:
            raise ValueError("Single-factor --ablation cannot be combined with a non-default --profile")
        prof_path = REGISTERED_PROFILES[profile]
        prof_sha = hashlib.sha256(prof_path.read_bytes()).hexdigest()
        if prof_sha != PROFILE_EXPECTED_SHA256[profile]:
            raise ValueError(
                f"configured profile {profile!r} content hash mismatch: {prof_sha} != {PROFILE_EXPECTED_SHA256[profile]}"
            )
        patch = read_yaml(prof_path)
        changed = dict(leaves(patch))
        if set(changed.keys()) != PROFILE_PATCH_KEYS[profile]:
            raise ValueError(f"Profile {profile!r} modified unexpected fields: {set(changed.keys())}")
        merged = deep_merge_dict(cfg, patch)
        validate_config(merged)
        if merged == cfg:
            raise ValueError(f"Ineffective profile: {profile!r}")
        if _resolved_m1_token_dims(merged) != PROFILE_EXPECTED_TOKEN_DIMS[profile]:
            raise ValueError(
                f"Profile {profile!r} resolved token dims {_resolved_m1_token_dims(merged)} "
                f"!= expected {PROFILE_EXPECTED_TOKEN_DIMS[profile]}"
            )
        return merged
    if ablation_path is not None:
        patch = read_yaml(ablation_path)
        changed = dict(leaves(patch))
        if len(changed) != 1 or not changed.keys() <= ALLOWED_PATCHES:
            raise ValueError("Ablation must change a single whitelisted method field")
        merged = deep_merge_dict(cfg, patch)
        validate_config(merged)
        if merged == cfg:
            raise ValueError("Ineffective ablation")
        cfg = merged
    elif _resolved_m1_token_dims(cfg) != PROFILE_EXPECTED_TOKEN_DIMS[DEFAULT_PROFILE]:
        raise ValueError(f"Default profile {DEFAULT_PROFILE!r} token descriptor dims drifted from registered schema")
    return cfg


def load_octosense_config(config_path=OCTOSENSE_CONFIG, ablation_path=None, *, strict_paths: bool = False):
    if strict_paths:
        validate_cli_config_paths(
            config_path=config_path, ablation_path=ablation_path, profile=DEFAULT_PROFILE, expected_base=OCTOSENSE_CONFIG
        )
    elif Path(config_path).resolve() == OCTOSENSE_CONFIG.resolve():
        _verify_immutable_sha256(OCTOSENSE_CONFIG, OCTOSENSE_CONFIG_EXPECTED_SHA256, "configs/octosense_8b.yaml")
    _verify_registered_ablation_if_canonical(ablation_path, allow_octosense_protocol_dir=True)
    cfg = read_yaml(config_path)
    verify_octosense_parity_with_2b_asym(cfg)
    validate_octosense_config(cfg)
    if ablation_path is not None:
        patch = read_yaml(ablation_path)
        changed = dict(leaves(patch))
        allowed_octo = ALLOWED_PATCHES | OCTOSENSE_PROTOCOL_PATCHES
        if len(changed) != 1 or not changed.keys() <= allowed_octo:
            raise ValueError("OctoSense ablation must change a single whitelisted method or OctoSense protocol field")
        if ablation_path is not None and Path(ablation_path).resolve().parent == OCTOSENSE_ABLATIONS_DIR.resolve():
            if not changed.keys() <= (OCTOSENSE_PROTOCOL_PATCHES | {"method.dormancy.wake_need_mode"}):
                raise ValueError("configs/octosense_ablations/ files may only patch OctoSense protocol or wake_need_mode keys")
        merged = deep_merge_dict(cfg, patch)
        validate_octosense_config(merged)
        if merged == cfg:
            raise ValueError("Ineffective OctoSense ablation against octosense_8b.yaml base")
        return merged
    if _resolved_m1_token_dims(cfg) != PROFILE_EXPECTED_TOKEN_DIMS["2b_asym"]:
        raise ValueError("OctoSense base configuration drifted from locked  (7, 4) modality-decoupled schema")
    return cfg
