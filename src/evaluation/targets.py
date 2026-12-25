"""configured longitudinal 2B (full-frame) and  (spatial + fault-safe) acceptance gates."""
from typing import Any, Dict
import math


def evaluate_2b_targets(metrics: Dict[str, float], gate_cfg: Dict[str, float]) -> Dict[str, Any]:
    """Evaluate configured 2B Diagnostic Targets G1–G4 without post-hoc threshold tuning."""
    if any(not math.isfinite(v) or abs(v) > 1 or (v < 0 and k != "m1_permutation_causal_drop")
           for k, v in metrics.items()):
        raise ValueError("Invalid gate input")
    g1_delta = metrics["m1_degraded_acc"] - metrics["b1_multiplicative_degraded_acc"]
    g2_glare_delta = metrics["m1_glare_acc"] - metrics["b2_luminance_glare_acc"]
    g2_perm_drop = metrics["m1_permutation_causal_drop"]
    g3_forget = metrics["m1_stage1_forgetting"]
    g3_3sensor_delta = metrics["m1_zeroshot_3sensor_acc"] - metrics["b3_isolated_zeroshot_3sensor_acc"]
    g4_tok_red = metrics["m1_clean_aux_token_reduction"]

    gates = {
        "G1_rmsnorm_log_bias_beats_multiplicative": {
            "observed": round(g1_delta, 4),
            "threshold": gate_cfg["min_gain_over_multiplicative_b1"],
            "passed": bool(g1_delta >= gate_cfg["min_gain_over_multiplicative_b1"]),
        },
        "G2a_glare_beats_3line_luminance": {
            "observed": round(g2_glare_delta, 4),
            "threshold": gate_cfg["min_gain_over_luminance_3line_b2"],
            "passed": bool(g2_glare_delta >= gate_cfg["min_gain_over_luminance_3line_b2"]),
        },
        "G2b_permutation_causality_drop": {
            "observed": round(g2_perm_drop, 4),
            "threshold": gate_cfg["min_permutation_causal_drop"],
            "passed": bool(g2_perm_drop >= gate_cfg["min_permutation_causal_drop"]),
        },
        "G3a_replay_free_stage1_forgetting": {
            "observed": round(g3_forget, 4),
            "max_allowed": gate_cfg["max_stage1_forgetting_after_stage2"],
            "passed": bool(g3_forget <= gate_cfg["max_stage1_forgetting_after_stage2"]),
        },
        "G3b_zeroshot_3sensor_beats_isolated": {
            "observed": round(g3_3sensor_delta, 4),
            "threshold": gate_cfg["min_gain_over_isolated_b3_3sensor"],
            "passed": bool(g3_3sensor_delta >= gate_cfg["min_gain_over_isolated_b3_3sensor"]),
        },
        "G4_dormant_aux_token_reduction": {
            "observed": round(g4_tok_red, 4),
            "threshold": gate_cfg["min_dormant_aux_token_reduction"],
            "passed": bool(g4_tok_red >= gate_cfg["min_dormant_aux_token_reduction"]),
        },
    }
    gates["ALL_TARGETS_MET"] = all(v["passed"] for v in gates.values() if isinstance(v, dict))
    return gates


def evaluate_spatial_targets(
    metrics: Dict[str, float],
    gate_cfg: Dict[str, float],
    *,
    spatial_token_active: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate configured spatial-token and fault-safety acceptance checks side-by-side.
    When `spatial_token_active=False` (scalar profile `2b_scalar`), spatial-token-only gates (`SP_T2a`, `SP_T2b`)
    are explicitly marked `applicable=False` rather than conflated with spatial-token routing.
    """
    if any(not math.isfinite(v) or abs(v) > 1 or (v < 0 and k != "m1_spatial_token_perm_drop")
           for k, v in metrics.items()):
        raise ValueError("Invalid  gate input")
    g1_all_deg = metrics["m1_all_degraded_acc"] - metrics["b1_all_degraded_acc"]
    g2a_local = metrics["m1_local_glare_acc"] - metrics["b2_local_glare_acc"]
    g2b_tok = metrics["m1_spatial_token_perm_drop"]
    g3_false_wake = metrics["m1_fault_false_wake_rate"]
    g4_forget_all = metrics["m1_all_regime_forgetting"]

    gates: Dict[str, Any] = {
        "SP_T1_all_degraded_beats_b1": {
            "applicable": True,
            "observed": round(g1_all_deg, 4),
            "threshold": gate_cfg["min_all_degraded_gain_over_b1"],
            "passed": bool(g1_all_deg >= gate_cfg["min_all_degraded_gain_over_b1"]),
        },
        "SP_T2a_local_glare_beats_b2": {
            "applicable": bool(spatial_token_active),
            "observed": round(g2a_local, 4),
            "threshold": gate_cfg["min_local_glare_gain_over_b2"],
            "passed": bool(g2a_local >= gate_cfg["min_local_glare_gain_over_b2"]) if spatial_token_active else None,
        },
        "SP_T2b_spatial_token_perm_drop": {
            "applicable": bool(spatial_token_active),
            "observed": round(g2b_tok, 4),
            "threshold": gate_cfg["min_spatial_token_perm_drop"],
            "passed": bool(g2b_tok >= gate_cfg["min_spatial_token_perm_drop"]) if spatial_token_active else None,
        },
        "SP_T3_fault_false_wake_suppression": {
            "applicable": True,
            "observed": round(g3_false_wake, 4),
            "max_allowed": gate_cfg["max_fault_false_wake_rate"],
            "passed": bool(g3_false_wake <= gate_cfg["max_fault_false_wake_rate"]),
        },
        "SP_T4_all_regime_stage1_forgetting": {
            "applicable": True,
            "observed": round(g4_forget_all, 4),
            "max_allowed": gate_cfg["max_all_regime_forgetting"],
            "passed": bool(g4_forget_all <= gate_cfg["max_all_regime_forgetting"]),
        },
    }
    gates["spatial_token_active"] = bool(spatial_token_active)
    gates["ALL_SPATIAL_TARGETS_MET"] = all(
        bool(v["passed"]) for v in gates.values() if isinstance(v, dict) and v.get("applicable")
    )
    return gates


def evaluate_octosense_targets(metrics: Dict[str, float], gate_cfg: Dict[str, float]) -> Dict[str, Any]:
    """Evaluate configured OctoSense 8B synchronized same-scene 3-sensor acceptance gates."""
    if any(
        not math.isfinite(v) or abs(v) > 1 or (v < 0 and k != "m1_permutation_causal_drop")
        for k, v in metrics.items()
    ):
        raise ValueError("Invalid OctoSense gate input")
    g1_forget = metrics["m1_all_regime_forgetting"]
    g2_vs_b3 = metrics["m1_sync_3sensor_degraded_acc"] - metrics["b3_sync_3sensor_degraded_acc"]
    g3_vs_p2f = metrics["m1_sync_3sensor_degraded_acc"] - metrics["p2f_sync_3sensor_degraded_acc"]
    g4_tok_red = metrics["m1_clean_aux_token_reduction"]
    g5_false_wake = metrics["m1_fault_false_wake_rate"]
    g6_perm_drop = metrics["m1_permutation_causal_drop"]

    gates: Dict[str, Any] = {
        "OC_T1_replay_free_all_regime_forgetting": {
            "observed": round(g1_forget, 4),
            "max_allowed": gate_cfg["max_stage1_forgetting_after_stage2"],
            "passed": bool(g1_forget <= gate_cfg["max_stage1_forgetting_after_stage2"]),
        },
        "OC_T2_sync_3sensor_beats_isolated_b3": {
            "observed": round(g2_vs_b3, 4),
            "threshold": gate_cfg["min_sync_3sensor_gain_over_isolated_b3"],
            "passed": bool(g2_vs_b3 >= gate_cfg["min_sync_3sensor_gain_over_isolated_b3"]),
        },
        "OC_T3_sync_3sensor_beats_p2f": {
            "observed": round(g3_vs_p2f, 4),
            "threshold": gate_cfg["min_sync_3sensor_gain_over_p2f"],
            "passed": bool(g3_vs_p2f >= gate_cfg["min_sync_3sensor_gain_over_p2f"]),
        },
        "OC_T4_clean_aux_token_reduction": {
            "observed": round(g4_tok_red, 4),
            "threshold": gate_cfg["min_dormant_aux_token_reduction"],
            "passed": bool(g4_tok_red >= gate_cfg["min_dormant_aux_token_reduction"]),
        },
        "OC_T5_fault_false_wake_suppression": {
            "observed": round(g5_false_wake, 4),
            "max_allowed": gate_cfg["max_fault_false_wake_rate"],
            "passed": bool(g5_false_wake <= gate_cfg["max_fault_false_wake_rate"]),
        },
        "OC_T6_permutation_causality_drop": {
            "observed": round(g6_perm_drop, 4),
            "threshold": gate_cfg["min_permutation_causal_drop"],
            "passed": bool(g6_perm_drop >= gate_cfg["min_permutation_causal_drop"]),
        },
    }
    all_passed = all(bool(v["passed"]) for v in gates.values() if isinstance(v, dict))
    gates["ALL_TARGETS_MET"] = all_passed
    gates["ALL_OCTOSENSE_TARGETS_MET"] = all_passed
    return gates
