#!/usr/bin/env python3
"""Compute three-seed paired bootstrap 95% CIs, exact 2^20 bag sign-flip p-values, and Holm-Bonferroni corrections.

Reads `results/octosense_8b/item_level_predictions_3seed.jsonl.gz` (104,064 four-choice evaluations)
and `results/octosense_8b/seed{42,1337,2027}_summary.json`, cross-checks every arm/probe mean to 1e-12,
and writes:
  - `results/octosense_8b/paired_bootstrap_summary.json`
  - `results/octosense_8b/sign_flip_permutation_summary.json`
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean, stdev
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "octosense_8b"

ARMS = ("B0", "B1", "B2", "B3", "B4", "B5_P2F", "M1_stream", "M1")
SEEDS = (42, 1337, 2027)
DEGRADED_3S_PROBES = ("3S_sync_dark", "3S_sync_glare", "3S_sync_fault")
OVERALL_3S_PROBES = ("3S_sync_clean", "3S_sync_dark", "3S_sync_glare", "3S_sync_fault")

SUMMARY_METRICS = (
    "sync_3sensor_degraded",
    "3S_sync_clean",
    "3S_sync_dark",
    "3S_sync_glare",
    "3S_sync_fault",
    "sync_3sensor_overall",
    "s1_forgetting",
    "s1_signed_loss",
    "s1_post_s2_degraded",
    "clean_aux_token_reduction",
    "3S_sync_clean_aux_token_reduction",
    "false_wake_rate_all_fault",
    "false_wake_rate_feat_fault",
    "false_wake_rate_raw_fault",
    "feat_fault_overall",
    "raw_fault_overall",
    "degraded_overall",
    "degraded_fullframe_overall",
    "local_glare_overall",
    "permutation_causal_drop",
    "fixed_budget_swap_drop",
    "spatial_token_perm_drop",
    "rgb_intrinsic_token_auroc",
    "rgb_intrinsic_token_auprc",
    "token_reliability_auroc",
    "token_reliability_auprc",
    "aux_fault_token_auroc",
    "aux_fault_token_auprc",
    "s2_dark_fixed",
    "s2_glare_fixed",
    "s2_local_glare_fixed",
    "rgb_good_region_attn_mass",
    "rgb_bad_region_attn_mass",
)


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 10000,
    weights: np.ndarray | None = None,
) -> dict:
    x = np.asarray(diffs, dtype=np.float64)
    n = x.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    if weights is None:
        point = float(np.mean(x))
        boot_means = np.mean(x[idx], axis=1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        point = float(np.sum(x * w) / np.sum(w))
        w_b = w[idx]
        boot_means = np.sum(x[idx] * w_b, axis=1) / np.sum(w_b, axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    p_le = (int(np.sum(boot_means <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(boot_means >= 0.0)) + 1) / (n_boot + 1)
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff": round(point, 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "boot_se": round(float(np.std(boot_means, ddof=1)), 6),
        "p_two_sided": round(float(p_two_sided), 6),
        "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "n_units": int(n),
    }


def exact_bag_sign_flip_p(bag_diffs: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, float]:
    """Exact 2^G (G=20 -> 1,048,576) two-sided null-centered paired sign-flip permutation test."""
    x = np.asarray(bag_diffs, dtype=np.float64)
    g = x.shape[0]
    assert g == 20, f"Expected G=20 bags, got {g}"
    eff = x * (weights / np.sum(weights)) if weights is not None else (x / g)
    obs = float(np.sum(eff))
    bits = np.arange(1 << g, dtype=np.uint32)
    exceed = 0
    block = 65536
    for s in range(0, 1 << g, block):
        b = bits[s : s + block, None]
        signs = np.where(((b >> np.arange(g, dtype=np.uint32)) & 1) == 1, 1.0, -1.0)
        stats = signs @ eff
        exceed += int(np.sum(np.abs(stats) >= abs(obs) - 1e-12))
    return obs, float(exceed / (1 << g))


def mc_scene_sign_flip_p(scene_diffs: np.ndarray, rng: np.random.Generator, n_perm: int = 50000) -> tuple[float, float]:
    x = np.asarray(scene_diffs, dtype=np.float64)
    n = x.shape[0]
    obs = float(np.mean(x))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs @ x) / n
    p_val = (int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1)
    return obs, float(p_val)


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(ordered):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def main() -> None:
    summaries = {
        s: json.loads((RES_DIR / f"seed{s}_summary.json").read_text(encoding="utf-8"))
        for s in SEEDS
    }
    scene_scores: dict[tuple[int, str, str, str], float] = {}
    fkey_to_bag: dict[str, str] = {}
    probe_acc_check: dict[tuple[int, str, str], list[float]] = defaultdict(list)
    n_rows = 0

    with gzip.open(RES_DIR / "item_level_predictions_3seed.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            n_rows += 1
            seed = int(row["seed"])
            arm = row["arm"]
            probe = row["probe"]
            if probe in ("alert_clean", "alert_mismatch"):
                continue
            fk = row["scene_id"]
            fkey_to_bag.setdefault(fk, row["bag_id"])
            logits = row["logits"]
            pred = max(range(4), key=logits.__getitem__)
            corr = 1.0 if pred == int(row["answer"]) else 0.0
            scene_scores[(seed, arm, probe, fk)] = corr
            probe_acc_check[(seed, arm, probe)].append(corr)

    if n_rows != 104064:
        raise RuntimeError(f"Expected 104064 item-level prediction rows, got {n_rows}")

    for (seed, arm, probe), vals in probe_acc_check.items():
        obs = fmean(vals)
        exp = float(summaries[seed]["results"][arm][probe])
        if abs(obs - exp) > 1e-12:
            raise RuntimeError(f"Mismatch on seed={seed} {arm}:{probe}: {obs} != {exp}")

    ordered_fkeys = sorted(fkey_to_bag.keys())
    ordered_bags = sorted(set(fkey_to_bag.values()))
    bag_fkeys = {b: [fk for fk in ordered_fkeys if fkey_to_bag[fk] == b] for b in ordered_bags}
    bag_sizes = np.asarray([len(bag_fkeys[b]) for b in ordered_bags], dtype=np.float64)

    arms_3seed: dict[str, dict] = {}
    for arm in ARMS:
        arm_out = {}
        for m_name in SUMMARY_METRICS:
            vals = [summaries[s]["results"][arm].get(m_name) for s in SEEDS]
            if any(v is None for v in vals):
                arm_out[m_name] = None
                continue
            fvals = [float(v) for v in vals]
            arm_out[m_name] = {
                "mean": round(fmean(fvals), 6),
                "sd": round(stdev(fvals), 6),
                "min": round(min(fvals), 6),
                "max": round(max(fvals), 6),
                "per_seed": {str(s): round(float(v), 6) for s, v in zip(SEEDS, fvals, strict=True)},
            }
        arms_3seed[arm] = arm_out

    def get_trial_metric(seed: int, arm: str, metric: str, fk: str) -> float:
        if metric in (
            "3S_sync_clean",
            "3S_sync_dark",
            "3S_sync_glare",
            "3S_sync_fault",
            "s2_dark_fixed",
            "s2_glare_fixed",
            "s2_local_glare_fixed",
        ):
            return scene_scores[(seed, arm, metric, fk)]
        if metric == "sync_3sensor_degraded":
            return (
                scene_scores[(seed, arm, "3S_sync_dark", fk)]
                + scene_scores[(seed, arm, "3S_sync_glare", fk)]
                + scene_scores[(seed, arm, "3S_sync_fault", fk)]
            ) / 3.0
        if metric == "sync_3sensor_overall":
            return (
                scene_scores[(seed, arm, "3S_sync_clean", fk)]
                + scene_scores[(seed, arm, "3S_sync_dark", fk)]
                + scene_scores[(seed, arm, "3S_sync_glare", fk)]
                + scene_scores[(seed, arm, "3S_sync_fault", fk)]
            ) / 4.0
        if metric == "s1_post_s2_degraded":
            return (
                scene_scores[(seed, arm, "s1_dark", fk)]
                + scene_scores[(seed, arm, "s1_glare", fk)]
                + scene_scores[(seed, arm, "s1_local_glare", fk)]
            ) / 3.0
        if metric == "s1_signed_loss":
            pair_regs = ("clean", "dark", "glare", "local_glare", "fault", "raw_fault")
            bef = sum(scene_scores[(seed, arm, f"s1_{r}_before", fk)] for r in pair_regs) / 6.0
            aft = sum(scene_scores[(seed, arm, f"s1_{r}", fk)] for r in pair_regs) / 6.0
            return bef - aft
        if metric == "local_glare_overall":
            return 0.5 * (
                scene_scores[(seed, arm, "s1_local_glare", fk)]
                + scene_scores[(seed, arm, "s2_local_glare", fk)]
            )
        if metric == "permutation_causal_drop":
            return 0.5 * (
                (scene_scores[(seed, arm, "s2_dark", fk)] - scene_scores[(seed, arm, "s2_dark_swap", fk)])
                + (scene_scores[(seed, arm, "s2_glare", fk)] - scene_scores[(seed, arm, "s2_glare_swap", fk)])
            )
        if metric == "fixed_budget_swap_drop":
            return 0.5 * (
                (scene_scores[(seed, arm, "s2_dark_fixed", fk)] - scene_scores[(seed, arm, "s2_dark_fixed_swap", fk)])
                + (scene_scores[(seed, arm, "s2_glare_fixed", fk)] - scene_scores[(seed, arm, "s2_glare_fixed_swap", fk)])
            )
        if metric == "s1_spatial_token_perm_drop":
            return (
                scene_scores[(seed, arm, "s1_local_glare_tokfixed", fk)]
                - scene_scores[(seed, arm, "s1_local_glare_tokperm", fk)]
            )
        if metric == "spatial_token_perm_drop":
            return 0.5 * (
                (
                    scene_scores[(seed, arm, "s1_local_glare_tokfixed", fk)]
                    - scene_scores[(seed, arm, "s1_local_glare_tokperm", fk)]
                )
                + (
                    scene_scores[(seed, arm, "s2_local_glare_tokfixed", fk)]
                    - scene_scores[(seed, arm, "s2_local_glare_tokperm", fk)]
                )
            )
        raise KeyError(f"Unsupported trial metric: {metric}")

    boot_rng = np.random.default_rng(20261223)

    def evaluate_bootstrap_contrast(arm_a: str, arm_b: str | None, metric: str) -> dict:
        pooled_diffs = []
        scene_diffs = []
        for fk in ordered_fkeys:
            fk_diffs = []
            for s in SEEDS:
                va = get_trial_metric(s, arm_a, metric, fk)
                vb = 0.0 if arm_b is None else get_trial_metric(s, arm_b, metric, fk)
                d = va - vb
                pooled_diffs.append(d)
                fk_diffs.append(d)
            scene_diffs.append(fmean(fk_diffs))

        bag_diffs = []
        for b in ordered_bags:
            b_vals = []
            for fk in bag_fkeys[b]:
                for s in SEEDS:
                    va = get_trial_metric(s, arm_a, metric, fk)
                    vb = 0.0 if arm_b is None else get_trial_metric(s, arm_b, metric, fk)
                    b_vals.append(va - vb)
            bag_diffs.append(fmean(b_vals))

        per_seed_diffs = {}
        for s in SEEDS:
            s_vals = [
                get_trial_metric(s, arm_a, metric, fk)
                - (0.0 if arm_b is None else get_trial_metric(s, arm_b, metric, fk))
                for fk in ordered_fkeys
            ]
            per_seed_diffs[str(s)] = round(fmean(s_vals), 6)

        return {
            "contrast": f"{arm_a} - {arm_b}" if arm_b is not None else arm_a,
            "metric": metric,
            "seed_mean_diff": round(fmean(per_seed_diffs.values()), 6),
            "seed_sd_diff": round(stdev(per_seed_diffs.values()), 6),
            "per_seed_diff": per_seed_diffs,
            "pooled_trial_paired_bootstrap": _paired_bootstrap_ci(np.asarray(pooled_diffs), boot_rng),
            "scene_paired_bootstrap": _paired_bootstrap_ci(np.asarray(scene_diffs), boot_rng),
            "bag_cluster_paired_bootstrap": _paired_bootstrap_ci(
                np.asarray(bag_diffs), boot_rng, weights=bag_sizes
            ),
        }

    contrasts = {
        "M1_vs_B5_P2F_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1", "B5_P2F", "sync_3sensor_degraded"),
        "M1_vs_B5_P2F_3S_sync_dark": evaluate_bootstrap_contrast("M1", "B5_P2F", "3S_sync_dark"),
        "M1_vs_B5_P2F_3S_sync_glare": evaluate_bootstrap_contrast("M1", "B5_P2F", "3S_sync_glare"),
        "M1_vs_B5_P2F_3S_sync_fault": evaluate_bootstrap_contrast("M1", "B5_P2F", "3S_sync_fault"),
        "M1_vs_B5_P2F_sync_3sensor_overall": evaluate_bootstrap_contrast("M1", "B5_P2F", "sync_3sensor_overall"),
        "M1_stream_vs_B5_P2F_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1_stream", "B5_P2F", "sync_3sensor_degraded"),
        "M1_vs_B0_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1", "B0", "sync_3sensor_degraded"),
        "M1_stream_vs_B0_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1_stream", "B0", "sync_3sensor_degraded"),
        "M1_vs_B4_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1", "B4", "sync_3sensor_degraded"),
        "M1_stream_vs_B4_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1_stream", "B4", "sync_3sensor_degraded"),
        "B4_vs_M1_s1_signed_loss": evaluate_bootstrap_contrast("B4", "M1", "s1_signed_loss"),
        "M1_vs_B3_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1", "B3", "sync_3sensor_degraded"),
        "M1_stream_vs_B3_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1_stream", "B3", "sync_3sensor_degraded"),
        "M1_vs_B3_s2_dark_fixed": evaluate_bootstrap_contrast("M1", "B3", "s2_dark_fixed"),
        "M1_vs_M1_stream_sync_3sensor_degraded": evaluate_bootstrap_contrast("M1", "M1_stream", "sync_3sensor_degraded"),
        "M1_vs_M1_stream_3S_sync_dark": evaluate_bootstrap_contrast("M1", "M1_stream", "3S_sync_dark"),
        "M1_vs_M1_stream_3S_sync_glare": evaluate_bootstrap_contrast("M1", "M1_stream", "3S_sync_glare"),
        "M1_vs_M1_stream_local_glare_overall": evaluate_bootstrap_contrast("M1", "M1_stream", "local_glare_overall"),
        "M1_full_permutation_causal_drop": evaluate_bootstrap_contrast("M1", None, "permutation_causal_drop"),
        "M1_stream_full_permutation_causal_drop": evaluate_bootstrap_contrast("M1_stream", None, "permutation_causal_drop"),
        "M1_fixed_budget_swap_drop": evaluate_bootstrap_contrast("M1", None, "fixed_budget_swap_drop"),
        "M1_s1_spatial_token_perm_drop": evaluate_bootstrap_contrast("M1", None, "s1_spatial_token_perm_drop"),
        "M1_spatial_token_perm_drop": evaluate_bootstrap_contrast("M1", None, "spatial_token_perm_drop"),
    }

    bootstrap_doc = {
        "protocol": {
            "backbone_id": "Qwen/Qwen3-VL-8B-Thinking",
            "backbone_revision": "92f3c4b4ebbf2fb7de5b60a214ab5f9880cf3796",
            "dataset_id": "anthonytec2/OctoSense",
            "dataset_revision": "ba8cd6d897b199104999b1be1ff0dce50ee262e2",
            "seeds": list(SEEDS),
            "total_verified_records": n_rows,
            "n_test_scenes": len(ordered_fkeys),
            "n_test_bags": len(ordered_bags),
            "bootstrap_resamples": 10000,
            "bootstrap_rng_seed": 20261223,
        },
        "arms_3seed": arms_3seed,
        "paired_bootstrap_contrasts": contrasts,
    }
    boot_path = RES_DIR / "paired_bootstrap_summary.json"
    boot_path.write_text(json.dumps(bootstrap_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Exact 2^20 bag sign-flip & 50,000 scene sign-flip permutation p-values + Holm-Bonferroni
    perm_rng = np.random.default_rng(20261223)
    specs = {
        "M1_vs_B0_3S_degraded": ("M1", DEGRADED_3S_PROBES, "B0", DEGRADED_3S_PROBES),
        "M1_vs_B5_P2F_3S_degraded": ("M1", DEGRADED_3S_PROBES, "B5_P2F", DEGRADED_3S_PROBES),
        "M1_stream_vs_B5_P2F_3S_degraded": ("M1_stream", DEGRADED_3S_PROBES, "B5_P2F", DEGRADED_3S_PROBES),
        "M1_vs_B5_P2F_3S_dark": ("M1", ("3S_sync_dark",), "B5_P2F", ("3S_sync_dark",)),
        "M1_vs_B5_P2F_3S_glare": ("M1", ("3S_sync_glare",), "B5_P2F", ("3S_sync_glare",)),
        "M1_vs_B5_P2F_3S_fault": ("M1", ("3S_sync_fault",), "B5_P2F", ("3S_sync_fault",)),
        "M1_vs_B5_P2F_3S_overall": ("M1", OVERALL_3S_PROBES, "B5_P2F", OVERALL_3S_PROBES),
        "M1_vs_B3_3S_degraded": ("M1", DEGRADED_3S_PROBES, "B3", DEGRADED_3S_PROBES),
        "M1_stream_vs_B3_3S_degraded": ("M1_stream", DEGRADED_3S_PROBES, "B3", DEGRADED_3S_PROBES),
        "M1_vs_B3_s2_dark_fixed": ("M1", ("s2_dark_fixed",), "B3", ("s2_dark_fixed",)),
        "M1_vs_M1_stream_3S_degraded": ("M1", DEGRADED_3S_PROBES, "M1_stream", DEGRADED_3S_PROBES),
        "M1_fixed_budget_swap_drop": (
            "M1", ("s2_dark_fixed", "s2_glare_fixed"),
            "M1", ("s2_dark_fixed_swap", "s2_glare_fixed_swap"),
        ),
        "M1_full_permutation_causal_drop": (
            "M1", ("s2_dark", "s2_glare"),
            "M1", ("s2_dark_swap", "s2_glare_swap"),
        ),
        "M1_s1_spatial_token_perm_drop": ("M1", ("s1_local_glare_tokfixed",), "M1", ("s1_local_glare_tokperm",)),
        "M1_all_spatial_token_perm_drop": (
            "M1", ("s1_local_glare_tokfixed", "s2_local_glare_tokfixed"),
            "M1", ("s1_local_glare_tokperm", "s2_local_glare_tokperm"),
        ),
    }

    def eval_perm_contrast(arm_a: str, probes_a: tuple[str, ...], arm_b: str, probes_b: tuple[str, ...]) -> dict:
        sc_vec = np.array(
            [
                fmean(scene_scores[(s, arm_a, p, fk)] for s in SEEDS for p in probes_a)
                - fmean(scene_scores[(s, arm_b, p, fk)] for s in SEEDS for p in probes_b)
                for fk in ordered_fkeys
            ],
            dtype=np.float64,
        )
        bg_vec = np.array(
            [float(np.mean([sc_vec[ordered_fkeys.index(fk)] for fk in bag_fkeys[b]])) for b in ordered_bags],
            dtype=np.float64,
        )
        fw_diff, p_bag_fw = exact_bag_sign_flip_p(bg_vec, weights=bag_sizes)
        eq_diff, p_bag_eq = exact_bag_sign_flip_p(bg_vec, weights=None)
        _, p_scene = mc_scene_sign_flip_p(sc_vec, perm_rng)
        return {
            "frame_weighted_diff": round(fw_diff, 6),
            "equal_bag_weighted_diff": round(eq_diff, 6),
            "exact_bag_signflip_p_frame_weighted": round(p_bag_fw, 6),
            "exact_bag_signflip_p_equal_bag": round(p_bag_eq, 6),
            "mc_scene_signflip_p": round(p_scene, 6),
        }

    res_3seed = {k: eval_perm_contrast(*v) for k, v in specs.items()}
    secondary_keys = [
        "M1_vs_B5_P2F_3S_dark",
        "M1_vs_B5_P2F_3S_glare",
        "M1_vs_B5_P2F_3S_fault",
        "M1_vs_B3_s2_dark_fixed",
        "M1_fixed_budget_swap_drop",
        "M1_s1_spatial_token_perm_drop",
    ]
    holm_fw = holm_bonferroni({k: res_3seed[k]["exact_bag_signflip_p_frame_weighted"] for k in secondary_keys})
    holm_sc = holm_bonferroni({k: res_3seed[k]["mc_scene_signflip_p"] for k in secondary_keys})
    for k in secondary_keys:
        res_3seed[k]["holm_adjusted_bag_p"] = holm_fw[k]
        res_3seed[k]["holm_adjusted_scene_p"] = holm_sc[k]

    perm_doc = {
        "n_bags": 20,
        "exact_bag_sign_flips": 1 << 20,
        "n_scenes": 128,
        "mc_scene_sign_flips": 50000,
        "bag_frame_counts": {b: len(bag_fkeys[b]) for b in ordered_bags},
        "primary_endpoints": ["M1_vs_B5_P2F_3S_degraded", "M1_stream_vs_B5_P2F_3S_degraded"],
        "secondary_holm_family": secondary_keys,
        "contrasts_3seed": res_3seed,
    }
    perm_path = RES_DIR / "sign_flip_permutation_summary.json"
    perm_path.write_text(json.dumps(perm_doc, indent=2) + "\n", encoding="utf-8")

    print(f"Verified {n_rows:,} item-level predictions across seeds {SEEDS}.")
    print(f"Wrote {boot_path.relative_to(ROOT)} and {perm_path.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
