#!/usr/bin/env python3
"""Regenerate Figures 1-5 directly from precomputed summaries in `results/`."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


def set_style() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#111827",
    body_color: str = "#1F2937",
    lw: float = 1.4,
    ls: str = "-",
    title_fs: float = 9.0,
    body_fs: float = 7.7,
    pad: float = 0.012,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w * 0.5, y + h * 0.73, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w * 0.5, y + h * 0.33, body, ha="center", va="center", fontsize=body_fs, color=body_color, linespacing=1.22, zorder=3)
    else:
        ax.text(x + w * 0.5, y + h * 0.5, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color, zorder=3)


def _draw_arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#374151", lw: float = 1.35, rad: float = 0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=5.5,head_width=3.4",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            zorder=4,
        )
    )


def build_fig1(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.2, 6.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    containers = [
        (0.012, 0.05, 0.295, 0.88, "#F8FAFC", "#94A3B8", "Phase I: Replay-Free Pairwise Registration"),
        (0.322, 0.05, 0.312, 0.88, "#FFFBEB", "#D97706", "Phase II: Reliability Calibration"),
        (0.649, 0.05, 0.339, 0.88, "#F0FDF4", "#15803D", "Phase III: Adaptive Token & Attention-Bias Routing"),
    ]
    for x, y, w, h, fc, ec, hdr in containers:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=1))
        ax.text(x + w * 0.5, y + h - 0.036, hdr, ha="center", va="center", fontsize=9.8, fontweight="bold", color=ec if ec != "#94A3B8" else "#1E293B", zorder=3)

    _draw_box(ax, 0.028, 0.72, 0.263, 0.135, "Frozen Qwen3-VL-8B-Thinking Trunk", "Frozen ViT + DeepStack + 36-Layer LLM (8.77B)\nBackbone weights remain frozen across stages", "#E2E8F0", "#475569")
    _draw_box(ax, 0.028, 0.52, 0.263, 0.155, "Stage 1: Pairwise (RGB, Depth)", "Adapter (0.80M) + OrthoSlot_depth (r=32, 0.26M)\nFull K=64 spatial adapter training\n+ detached K=4 summary query step", "#DBEAFE", "#1D4ED8", title_color="#1E3A8A")
    _draw_box(ax, 0.028, 0.31, 0.263, 0.165, "Stage 2: Pairwise (RGB, Thermal)", "Adapter (0.80M) + OrthoSlot_thermal (r=32, 0.26M)\nGram-Schmidt projection orthogonal to Stage 1\nNo Stage-1 replay (0.00% S1 loss by isolation)", "#FCE7F3", "#BE185D", title_color="#831843")
    _draw_box(ax, 0.028, 0.09, 0.263, 0.175, "Why Naive Feature Scaling Fails", "Proposition 1 (RMSNorm + QK-Norm):\nRMSNorm(alpha * h) ~= RMSNorm(h) (eps = 1e-6)\nPositive scalar weights largely cancel in key path", "#FEF2F2", "#DC2626", title_color="#991B1B", ls="--")

    _draw_box(ax, 0.338, 0.69, 0.280, 0.165, "Modality-Asymmetric Descriptors", "RGB-7D: pre-ViT highlight saturation, contrast\n& spatial gradient + 4D dispersion (AUROC = 0.839)\nAux-4D: 3x3 spectral rank, energy contrast,\nneighbor cosine & norm deviation (AUROC = 0.707)", "#FEF3C7", "#B45309", title_color="#78350F")
    _draw_box(ax, 0.338, 0.48, 0.280, 0.170, "Task-Outcome-Proxy Calibration", "Bag-disjoint: Train / Calib-Fit / Calib-Eval\nFrozen adapter + Platt scaling & sharpening\n4 routing heads (652 params) + peer head (97)", "#FFFFFF", "#D97706", title_color="#92400E", body_fs=7.4)
    _draw_box(ax, 0.338, 0.28, 0.280, 0.160, "Anchor-Scaled Safety Floor", "Clean anchor q_clean = median(q_a | clean calib)\ntau_floor,a = clip((0.35 / 0.88) * q_clean, eps, 1)\nScaled to sensor anchor: Depth 0.158, Thermal 0.319", "#FFF7ED", "#EA580C", title_color="#9A3412")
    _draw_box(ax, 0.338, 0.09, 0.280, 0.150, "Global-Mean Wake Threshold", "U_a(x) = p_a,safe * ((1 - p_RGB) + beta * u_surp)\ntau_utility fitted on bag-disjoint Calib-Fit\nAvoids Q25 threshold inflation on outdoor backgrounds", "#FEF9C3", "#CA8A04", title_color="#854D0E")

    _draw_box(ax, 0.665, 0.71, 0.307, 0.145, "Synchronized 3-Sensor Stream Input", "RGB + Depth + Thermal (never seen jointly in train)\nTested under Clean, Dark, Glare & Sensor Faults", "#DCFCE7", "#15803D", title_color="#14532D")
    _draw_box(ax, 0.665, 0.49, 0.307, 0.180, "Channel 1: DormantShellRouter (K in {4, 64})", "Clean / Synth-Fault (p_safe < tau_floor or U_a < tau_u):\nCompress 64 -> K_dormant = 4 summary tokens/stream\n(89.1% clean aux reduction; 0.65% synth-fault FW)\nDegraded RGB: Wake full K=64 spatial aux tokens", "#FFFFFF", "#16A34A", title_color="#166534")
    _draw_box(ax, 0.665, 0.27, 0.307, 0.180, "Channel 2: Post-Norm SDPA Log-Bias", "Post-QK-Norm pre-softmax logit bias B_attn [B,1,L,L]:\ngamma*log(pi_m) - span_pen + gamma_t*log(pi_i/mean)\nStream cap pi_a <= p_a,safe + DeepStack pi_RGB^0.5\n(2.45 nats degraded cross-stream log-odds shift)", "#ECFDF5", "#0D9488", title_color="#115E59")
    _draw_box(ax, 0.665, 0.09, 0.307, 0.140, "4-Choice Prefill Decision Readout", "71.8% (M1) / 72.5% (M1_stream) 3S Degraded Acc\n+9.64 / +10.33 pp vs Fixed-24 Control (bag p <= 0.0041)", "#14532D", "#14532D", title_color="#FFFFFF", body_color="#DCFCE7")

    _draw_arrow(ax, (0.160, 0.72), (0.160, 0.675), "#475569")
    _draw_arrow(ax, (0.160, 0.52), (0.160, 0.475), "#1D4ED8")
    _draw_arrow(ax, (0.291, 0.595), (0.338, 0.575), "#1D4ED8")
    _draw_arrow(ax, (0.291, 0.395), (0.338, 0.545), "#BE185D")
    _draw_arrow(ax, (0.478, 0.69), (0.478, 0.650), "#B45309")
    _draw_arrow(ax, (0.478, 0.48), (0.478, 0.440), "#D97706")
    _draw_arrow(ax, (0.478, 0.28), (0.478, 0.240), "#EA580C")
    _draw_arrow(ax, (0.618, 0.37), (0.665, 0.55), "#EA580C", rad=-0.05)
    _draw_arrow(ax, (0.618, 0.17), (0.665, 0.51), "#CA8A04", rad=-0.08)
    _draw_arrow(ax, (0.618, 0.56), (0.665, 0.37), "#0D9488", rad=0.05)
    _draw_arrow(ax, (0.818, 0.71), (0.818, 0.670), "#15803D")
    _draw_arrow(ax, (0.818, 0.49), (0.818, 0.450), "#16A34A")
    _draw_arrow(ax, (0.818, 0.27), (0.818, 0.230), "#0D9488")

    fig.suptitle("OmniCerebellum: Adaptive Reliability Routing for Replay-Free Sensor Expansion", fontsize=11.5, fontweight="bold", color="#0F172A", y=0.975)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_dir / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig2(boot: dict, perm: dict, out_dir: Path) -> None:
    arms_order = ["B0", "B5_P2F", "B4", "M1", "M1_stream", "B3", "B1", "B2"]
    arm_labels = ["B0\nRGB\nOnly", "B5_P2F\nFixed-24\nPrune", "B4\nShared\nAdapter", "M1 (Ours)\nToken+\nStream", "M1_stream\nStream\nOnly", "B3\nConcat\n128", "B1\n128+\nGate", "B2*\nPixel\nHeur."]
    arm_colors = ["#94A3B8", "#F59E0B", "#EF4444", "#15803D", "#0D9488", "#64748B", "#475569", "#CBD5E1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.7), gridspec_kw={"width_ratios": [1.16, 1.04]})
    x = np.arange(len(arms_order))
    means = [boot["arms_3seed"][a]["sync_3sensor_degraded"]["mean"] * 100.0 for a in arms_order]
    sds = [boot["arms_3seed"][a]["sync_3sensor_degraded"]["sd"] * 100.0 for a in arms_order]
    bars = ax1.bar(x, means, yerr=sds, capsize=4, width=0.62, color=arm_colors, edgecolor="#1E293B", linewidth=0.9, alpha=0.9, zorder=2)
    bars[-1].set_hatch("//")

    seed_markers = {"42": ("o", -0.14), "1337": ("s", 0.0), "2027": ("^", 0.14)}
    for idx, a in enumerate(arms_order):
        per_seed = boot["arms_3seed"][a]["sync_3sensor_degraded"]["per_seed"]
        for s_key, (mk, dx) in seed_markers.items():
            val = per_seed[s_key] * 100.0
            ax1.scatter(idx + dx, val, marker=mk, s=26, color="#0F172A", facecolor="#FFFFFF", linewidth=1.1, zorder=4, label=(f"Seed {s_key}" if idx == 0 else None))
        ax1.text(idx, means[idx] + sds[idx] + 1.5, f"{means[idx]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
        fgt_obj = boot["arms_3seed"][a]["s1_forgetting"]
        if fgt_obj is None:
            ax1.text(idx, 4.0, "Fgt:\nN/A", ha="center", va="bottom", fontsize=7.0, color="#475569")
        else:
            fgt = fgt_obj["mean"] * 100.0
            ax1.text(idx, 4.0, f"Fgt:\n{fgt:.1f}%", ha="center", va="bottom", fontsize=7.0, color=("#B91C1C" if fgt > 1.5 else "#166534"), fontweight=("bold" if fgt > 1.5 else "normal"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=8.0)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Synchronized 3-Sensor Degraded Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) 3-Seed Degraded 3-Sensor Performance & Stage-1 Forgetting", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8, ncol=3)

    contrasts = [
        ("M1_vs_B5_P2F_3S_sync_dark", "M1_vs_B5_P2F_3S_dark", "M1 - B5_P2F (3S Dark)"),
        ("M1_fixed_budget_swap_drop", "M1_fixed_budget_swap_drop", "M1 Fixed-64 Modality-Swap Drop"),
        ("M1_stream_vs_B5_P2F_sync_3sensor_degraded", "M1_stream_vs_B5_P2F_3S_degraded", "M1_stream - B5_P2F (3S Degraded)"),
        ("M1_vs_B5_P2F_sync_3sensor_degraded", "M1_vs_B5_P2F_3S_degraded", "M1 - B5_P2F (3S Degraded)"),
        ("M1_vs_B5_P2F_3S_sync_fault", "M1_vs_B5_P2F_3S_fault", "M1 - B5_P2F (3S Synth. Fault)"),
        ("M1_s1_spatial_token_perm_drop", "M1_s1_spatial_token_perm_drop", "M1 Stage-1 Spatial Perm Drop"),
        ("M1_vs_B3_s2_dark_fixed", "M1_vs_B3_s2_dark_fixed", "M1 - B3 (Matched 64-Tok S2 Dark)"),
        ("M1_vs_B5_P2F_3S_sync_glare", "M1_vs_B5_P2F_3S_glare", "M1 - B5_P2F (3S Glare)"),
        ("M1_vs_B3_sync_3sensor_degraded", "M1_vs_B3_3S_degraded", "M1 - B3 (3S Deg, -89% Clean Tok)"),
    ]
    y_pos = np.arange(len(contrasts))[::-1]
    ax2.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    for idx, (ckey, pkey, _clabel) in enumerate(contrasts):
        c = boot["paired_bootstrap_contrasts"][ckey]
        sc = c["scene_paired_bootstrap"]
        bg = c["bag_cluster_paired_bootstrap"]
        y = y_pos[idx]
        md = sc["mean_diff"] * 100.0
        ax2.errorbar(md, y + 0.12, xerr=[[md - sc["ci95_low"] * 100.0], [sc["ci95_high"] * 100.0 - md]], fmt="o", color="#1D4ED8", markersize=5.2, capsize=3, linewidth=1.5, label=("Scene-Paired 95% CI (N=128)" if idx == 0 else None), zorder=3)
        ax2.errorbar(md, y - 0.12, xerr=[[md - bg["ci95_low"] * 100.0], [bg["ci95_high"] * 100.0 - md]], fmt="s", color="#15803D", markersize=4.8, capsize=3, linewidth=1.5, label=("Bag-Clustered 95% CI (G=20)" if idx == 0 else None), zorder=3)
        p_bg = perm["contrasts_3seed"][pkey]["exact_bag_signflip_p_frame_weighted"]
        hi_x = max(sc["ci95_high"], bg["ci95_high"]) * 100.0
        ax2.text(hi_x + 0.6, y, f"{md:+.2f} pp (bag p={p_bg:.4f})", va="center", ha="left", fontsize=7.5, color="#0F172A")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([c[2] for c in contrasts], fontsize=8.3)
    ax2.set_xlim(-9.5, 36.5)
    ax2.set_xlabel("Paired Accuracy Difference (pp; 95% Bootstrap CIs + Exact 2^20 Bag Sign-Flip p)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Cluster-Aware 95% CIs & Exact Bag Sign-Flip p-Values", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=1)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_three_seed_main_and_bootstrap.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_three_seed_main_and_bootstrap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig3(boot: dict, seed_summaries: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.05, 1.12, 0.95]})
    regimes = ["3S_sync_clean", "3S_sync_dark", "3S_sync_glare", "3S_sync_fault"]
    tok_stats = {
        arm: {
            rg: (
                float(np.mean([s["results"][arm]["mean_aux_tokens_by_probe"][rg] for s in seed_summaries])),
                float(np.std([s["results"][arm]["mean_aux_tokens_by_probe"][rg] for s in seed_summaries], ddof=1)),
            )
            for rg in regimes
        }
        for arm in ["B0", "B1", "B2", "B3", "B4", "B5_P2F", "M1", "M1_stream"]
    }

    pareto_arms = [
        ("B0", "B0 (RGB-Only)", "#64748B", "o", (6, -3)),
        ("B5_P2F", "B5_P2F (24 tok)", "#D97706", "D", (7, -5)),
        ("M1", f"M1 (Ours, {tok_stats['M1']['3S_sync_clean'][0]:.1f} tok)", "#15803D", "*", (10, -14)),
        ("M1_stream", f"M1_stream ({tok_stats['M1_stream']['3S_sync_clean'][0]:.1f} tok)", "#0D9488", "P", (10, 10)),
        ("B4", f"B4 ({boot['arms_3seed']['B4']['s1_forgetting']['mean']*100:.1f}% Fgt)", "#DC2626", "X", (-62, -16)),
        ("B3", "B3 (128 tok)", "#475569", "s", (-64, -6)),
        ("B1", "B1 (128 tok)", "#1E293B", "^", (-64, 3)),
        ("B2", "B2* (Pixel Heur.)", "#64748B", "v", (-82, 9)),
    ]
    for arm, lbl, col, mk, offset in pareto_arms:
        tx, tx_sd = tok_stats[arm]["3S_sync_clean"]
        ay = boot["arms_3seed"][arm]["sync_3sensor_degraded"]["mean"] * 100.0
        ay_sd = boot["arms_3seed"][arm]["sync_3sensor_degraded"]["sd"] * 100.0
        ax1.errorbar(tx, ay, xerr=tx_sd, yerr=ay_sd, fmt=mk, color=col, markersize=(11 if arm == "M1" else 8), capsize=3, linewidth=1.3, zorder=4)
        ax1.annotate(lbl, (tx, ay), xytext=offset, textcoords="offset points", fontsize=7.8, fontweight=("bold" if "M1" in arm else "normal"), color=col)

    ax1.axvspan(0, 32, color="#DCFCE7", alpha=0.35, zorder=1, label=">=75% Clean Aux Reduction Zone")
    ax1.set_xlim(-6, 142)
    ax1.set_ylim(30, 85)
    ax1.set_xlabel("Active Decoder Aux Tokens on Clean 3S Input", fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("3S Degraded Accuracy (%)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Accuracy vs. Clean Aux Token Pareto", fontsize=9.8, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35, zorder=1)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True)

    rg_labels = ["Clean\n(Dormant)", "Dark\n(Wake)", "Glare\n(Wake)", "Fault\n(Selective)"]
    rx = np.arange(len(regimes))
    width = 0.20
    for j, (arm, lbl, col) in enumerate([("M1", "M1 (Ours)", "#15803D"), ("M1_stream", "M1_stream", "#0D9488"), ("B5_P2F", "B5_P2F (Static)", "#F59E0B"), ("B3", "B3 (Always-On)", "#64748B")]):
        ax2.bar(rx + (j - 1.5) * width, [tok_stats[arm][rg][0] for rg in regimes], yerr=[tok_stats[arm][rg][1] for rg in regimes], width=width, color=col, edgecolor="#1E293B", linewidth=0.7, capsize=2.5, label=lbl, zorder=3)

    fw_m1 = boot["arms_3seed"]["M1"]["false_wake_rate_all_fault"]["mean"] * 100.0
    fw_b3 = boot["arms_3seed"]["B3"]["false_wake_rate_all_fault"]["mean"] * 100.0
    ax2.text(0.025, 0.965, f"Synthetic-Fault False-Wake:\nM1: {fw_m1:.2f}% (0.00% feat / 1.30% raw)\nB1/B2/B3/B4: {fw_b3:.0f}% (unfiltered)", transform=ax2.transAxes, fontsize=7.4, va="top", bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0FDF4", "edgecolor": "#16A34A", "linewidth": 1.0})
    ax2.set_xticks(rx)
    ax2.set_xticklabels(rg_labels, fontsize=8.3)
    ax2.set_ylim(0, 172)
    ax2.set_ylabel("Mean Active Decoder Aux Tokens (max 128)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Regime-Adaptive Aux Token Budget", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, ncol=2)

    m1_rgb_auc = boot["arms_3seed"]["M1"]["rgb_intrinsic_token_auroc"]["mean"]
    m1_rgb_sd = boot["arms_3seed"]["M1"]["rgb_intrinsic_token_auroc"]["sd"]
    m1_aux_auc = boot["arms_3seed"]["M1"]["aux_fault_token_auroc"]["mean"]
    m1_aux_sd = boot["arms_3seed"]["M1"]["aux_fault_token_auroc"]["sd"]
    p2f_aux_auc = boot["arms_3seed"]["B5_P2F"]["aux_fault_token_auroc"]["mean"]
    p2f_aux_sd = boot["arms_3seed"]["B5_P2F"]["aux_fault_token_auroc"]["sd"]
    m1_ratio = boot["arms_3seed"]["M1"]["rgb_good_region_attn_mass"]["mean"] / boot["arms_3seed"]["M1"]["rgb_bad_region_attn_mass"]["mean"]
    b3_ratio = boot["arms_3seed"]["B3"]["rgb_good_region_attn_mass"]["mean"] / boot["arms_3seed"]["B3"]["rgb_bad_region_attn_mass"]["mean"]

    vals = [m1_rgb_auc, m1_aux_auc, p2f_aux_auc, m1_ratio / 1.5, b3_ratio / 1.5]
    errs = [m1_rgb_sd, m1_aux_sd, p2f_aux_sd, 0.0, 0.0]
    ax3.bar(np.arange(5), vals, yerr=errs, capsize=3, width=0.56, color=["#1D4ED8", "#15803D", "#F59E0B", "#0D9488", "#94A3B8"], edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax3.axhline(0.5, color="#DC2626", linestyle=":", linewidth=1.0, label="Random AUROC (0.50)")
    for i, txt in enumerate([f"{m1_rgb_auc:.3f}", f"{m1_aux_auc:.3f}", f"{p2f_aux_auc:.3f}", f"{m1_ratio:.2f}x\n(attn)", f"{b3_ratio:.2f}x\n(attn)"]):
        ax3.text(i, vals[i] + errs[i] + 0.025, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.set_xticks(np.arange(5))
    ax3.set_xticklabels(["M1 RGB-7D\nGlare AUROC", "M1 Aux-4D\nFault AUROC", "B5_P2F\nFault AUROC", "M1 Clean/\nGlare Attn", "B3 Clean/\nGlare Attn"], fontsize=7.6)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Zero-Label AUROC / Normalized Ratio", fontsize=8.8, fontweight="bold")
    ax3.set_title("(c) Zero-Label Spatial Corruption Routing", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_pareto_efficiency_and_fault_safety.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_pareto_efficiency_and_fault_safety.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig4_and_fig5(res_root: Path, boot: dict, out_dir: Path) -> None:
    abl = res_root / "ablations"
    octo = res_root / "octosense_8b"

    s_sym = json.loads((abl / "2b_sym_summary.json").read_text(encoding="utf-8"))["results"]["M1"]
    s_pre = json.loads((abl / "2b_previt_summary.json").read_text(encoding="utf-8"))["results"]["M1"]
    s_asym = json.loads((abl / "2b_asym_summary.json").read_text(encoding="utf-8"))["results"]["M1"]

    s_fix = json.loads((abl / "8b_fixed_floor_seed42_summary.json").read_text(encoding="utf-8"))["results"]
    s_anc = json.loads((abl / "8b_self_anchor_seed42_summary.json").read_text(encoding="utf-8"))["results"]
    s_q25 = json.loads((abl / "8b_detached_q25_seed42_summary.json").read_text(encoding="utf-8"))["results"]
    s_gm = json.loads((octo / "seed42_summary.json").read_text(encoding="utf-8"))["results"]

    c_q25 = json.loads((abl / "8b_detached_q25_seed42_calibration.json").read_text(encoding="utf-8"))["M1"]
    c_gm = json.loads((octo / "seed42_calibration.json").read_text(encoding="utf-8"))["M1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.18]})
    stages_2b = ["2B-Sym\n(Symmetric Post-ViT)", "2B-PreViT\n(+ RGB Patch Cues)", "2B-Asym\n(RGB-7D / Aux-4D)"]
    x2 = np.arange(len(stages_2b))
    w = 0.25
    auroc_2b = [s_sym["token_reliability_auroc"] * 100.0, s_pre["token_reliability_auroc"] * 100.0, s_asym["rgb_intrinsic_token_auroc"] * 100.0]
    s3b_2b = [s_sym["3S-B"] * 100.0, s_pre["3S-B"] * 100.0, s_asym["3S-B"] * 100.0]
    swap_2b = [s_sym["fixed_budget_swap_drop"] * 100.0, s_pre["fixed_budget_swap_drop"] * 100.0, s_asym["fixed_budget_swap_drop"] * 100.0]
    ratios_2b = [
        s_sym["rgb_good_region_attn_mass"] / s_sym["rgb_bad_region_attn_mass"],
        s_pre["rgb_good_region_attn_mass"] / s_pre["rgb_bad_region_attn_mass"],
        s_asym["rgb_good_region_attn_mass"] / s_asym["rgb_bad_region_attn_mass"],
    ]

    ax1.bar(x2 - w, auroc_2b, width=w, color="#1D4ED8", edgecolor="#1E293B", label="Synthetic-Mask Glare AUROC (%)")
    ax1.bar(x2, s3b_2b, width=w, color="#15803D", edgecolor="#1E293B", label="3S-B Cross-Dataset Diag. (%)")
    ax1.bar(x2 + w, swap_2b, width=w, color="#D97706", edgecolor="#1E293B", label="Fixed-64 Modality-Swap Drop (pp)")
    for i in range(3):
        ax1.text(i - w, auroc_2b[i] + 1.2, f"{auroc_2b[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E3A8A")
        ax1.text(i, s3b_2b[i] + 1.2, f"{s3b_2b[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#14532D")
        ax1.text(i + w, swap_2b[i] + 1.2, f"+{swap_2b[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#92400E")
        ax1.text(i, (60.0 if i == 0 else 94.0), f"Attn Ratio: {ratios_2b[i]:.2f}x", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F1F5F9", "edgecolor": "#94A3B8"})
    ax1.set_xticks(x2)
    ax1.set_xticklabels(stages_2b, fontsize=8.4)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Percentage (%) / Drop (pp)", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) 2B Descriptor Symmetry Ablation (NYUDepthv2 + FLIR)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)

    steps_8b = [
        "8B-FixedFloor\n(Floor 0.35 + Mixed-K\n+ Q25 Wake)",
        "8B-SelfAnchor\n(+ Bag-Disjoint\nSelf-Clean Anchor)",
        "8B-Detached\n(+ Detached K=4\n& Scaled Floor, Q25)",
        "8B-GlobalMean\n(+ Global-Mean\nWake, Seed 42)",
        "Full Model\n(3-Seed Mean+-SD\n42 / 1337 / 2027)",
    ]
    x8 = np.arange(len(steps_8b))
    m1_8b = [s_fix["M1"]["sync_3sensor_degraded"] * 100.0, s_anc["M1"]["sync_3sensor_degraded"] * 100.0, s_q25["M1"]["sync_3sensor_degraded"] * 100.0, s_gm["M1"]["sync_3sensor_degraded"] * 100.0, boot["arms_3seed"]["M1"]["sync_3sensor_degraded"]["mean"] * 100.0]
    m1s_8b = [s_fix["M1_stream"]["sync_3sensor_degraded"] * 100.0, s_anc["M1_stream"]["sync_3sensor_degraded"] * 100.0, s_q25["M1_stream"]["sync_3sensor_degraded"] * 100.0, s_gm["M1_stream"]["sync_3sensor_degraded"] * 100.0, boot["arms_3seed"]["M1_stream"]["sync_3sensor_degraded"]["mean"] * 100.0]
    ax2.plot(x8, m1s_8b, marker="s", linestyle="--", color="#0D9488", linewidth=1.8, markersize=6.5, label="M1_stream (Stream-Only Routing)")
    ax2.errorbar(x8[-1], m1s_8b[-1], yerr=boot["arms_3seed"]["M1_stream"]["sync_3sensor_degraded"]["sd"] * 100.0, fmt="s", color="#0D9488", capsize=3.5)
    ax2.plot(x8, m1_8b, marker="o", linestyle="-", color="#15803D", linewidth=2.2, markersize=7.5, label="M1 (Full Token + Stream Routing)")
    ax2.errorbar(x8[-1], m1_8b[-1], yerr=boot["arms_3seed"]["M1"]["sync_3sensor_degraded"]["sd"] * 100.0, fmt="o", color="#15803D", capsize=4.0, linewidth=1.8)
    ax2.axhline(boot["arms_3seed"]["B5_P2F"]["sync_3sensor_degraded"]["mean"] * 100.0, color="#D97706", linestyle=":", linewidth=1.4, label="B5_P2F 3-Seed Mean (62.15%)")
    for i in range(len(x8)):
        ax2.text(i, m1_8b[i] + (-4.7 if i == 4 else (-1.4 if i == 2 else -2.3)), f"{m1_8b[i]:.2f}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#14532D")
        ax2.text(i + (-0.14 if i == 4 else 0.0), m1s_8b[i] + (2.2 if i == 4 else 1.3), f"{m1s_8b[i]:.2f}%", ha="center", va="bottom", fontsize=7.5, color="#0F766E")

    ax2.annotate(
        f"Outdoor Background Wake Shift (Seed 42):\nStage-1 tau_utility: {c_q25['1']['tau_utility']:.3f} (Q25) -> {c_gm['1']['tau_utility']:.3f} (Global-Mean)\nHeld-out Degraded Wake: {c_q25['1']['heldout_wake_eval']['degraded_wake_rate']*100:.1f}% -> {c_gm['1']['heldout_wake_eval']['degraded_wake_rate']*100:.1f}%\n(Identical baseline checkpoints & splits)",
        xy=(3, m1_8b[3]),
        xytext=(1.15, 51.5),
        arrowprops={"arrowstyle": "->", "color": "#15803D", "lw": 1.3},
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0FDF4", "edgecolor": "#16A34A"},
    )
    ax2.set_xticks(x8)
    ax2.set_xticklabels(steps_8b, fontsize=7.7)
    ax2.set_ylim(48, 80)
    ax2.set_ylabel("OctoSense 3S Degraded Accuracy (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(b) 8B Calibration & Wake-Aggregation Ablations (OctoSense)", fontsize=9.8, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_domain_crossover_and_ablation_ladder.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_domain_crossover_and_ablation_ladder.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Held-out calibration diagnostics
    calibs = [json.loads((octo / f"seed{s}_calibration.json").read_text(encoding="utf-8"))["M1"] for s in (42, 1337, 2027)]
    summaries = [json.loads((octo / f"seed{s}_summary.json").read_text(encoding="utf-8"))["results"] for s in (42, 1337, 2027)]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.7))
    s1_anchors = [c["1"]["effective_clean_anchor_for_floor"] for c in calibs]
    s1_floors = [c["1"]["effective_aux_safety_floor"] for c in calibs]
    s2_anchors = [c["2"]["effective_clean_anchor_for_floor"] for c in calibs]
    s2_floors = [c["2"]["effective_aux_safety_floor"] for c in calibs]

    xa = np.arange(2)
    w = 0.30
    anc_m, anc_s = [np.mean(s1_anchors), np.mean(s2_anchors)], [np.std(s1_anchors, ddof=1), np.std(s2_anchors, ddof=1)]
    flr_m, flr_s = [np.mean(s1_floors), np.mean(s2_floors)], [np.std(s1_floors, ddof=1), np.std(s2_floors, ddof=1)]
    ax1.bar(xa - w / 2, anc_m, yerr=anc_s, width=w, capsize=3.5, color="#3B82F6", edgecolor="#1E293B", label="Self-Clean Anchor q_clean")
    ax1.bar(xa + w / 2, flr_m, yerr=flr_s, width=w, capsize=3.5, color="#15803D", edgecolor="#1E293B", label="Safety Floor tau_floor ((0.35/0.88)*q_clean)")
    ax1.axhline(0.35, color="#DC2626", linestyle="--", linewidth=1.3, label="Fixed Threshold (0.35)")
    for i in range(2):
        ax1.text(i - w / 2, anc_m[i] + anc_s[i] + 0.02, f"{anc_m[i]:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E3A8A")
        ax1.text(i + w / 2, flr_m[i] + flr_s[i] + 0.02, f"{flr_m[i]:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#14532D")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(["Stage 1: Depth\n(Outdoor Sparse Proxy)", "Stage 2: Thermal\n(High Clean Proxy)"], fontsize=8.4)
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel("Outcome-Proxy Score", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Clean Anchors & Scaled Safety Floors", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True)

    head_specs = [("1", "rgb", "S1 RGB\n(n=256)"), ("1", "aux", "S1 Depth\n(n=192)"), ("2", "rgb", "S2 RGB\n(n=256)"), ("2", "aux", "S2 Thermal\n(n=192)")]
    xb = np.arange(len(head_specs))
    nll_raw = [float(np.mean([c[stg]["heldout_calib_eval"][hk]["raw_before"]["nll"] for c in calibs])) for stg, hk, _ in head_specs]
    nll_raw_sd = [float(np.std([c[stg]["heldout_calib_eval"][hk]["raw_before"]["nll"] for c in calibs], ddof=1)) for stg, hk, _ in head_specs]
    nll_platt = [float(np.mean([c[stg]["heldout_calib_eval"][hk]["platt_after"]["nll"] for c in calibs])) for stg, hk, _ in head_specs]
    nll_platt_sd = [float(np.std([c[stg]["heldout_calib_eval"][hk]["platt_after"]["nll"] for c in calibs], ddof=1)) for stg, hk, _ in head_specs]
    ax2.bar(xb - 0.17, nll_raw, yerr=nll_raw_sd, capsize=3, width=0.32, color="#94A3B8", edgecolor="#1E293B", label="Held-Out Raw NLL (Before Platt)")
    ax2.bar(xb + 0.17, nll_platt, yerr=nll_platt_sd, capsize=3, width=0.32, color="#0D9488", edgecolor="#1E293B", label="Held-Out Platt NLL (Mean+-SD)")
    for i in range(len(xb)):
        ax2.text(i + 0.17, nll_platt[i] + nll_platt_sd[i] + 0.018, f"{nll_platt[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#115E59")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([h[2] for h in head_specs], fontsize=8.1)
    ax2.set_ylim(0, 0.82)
    ax2.set_ylabel("Out-of-Sample Held-Out NLL (nats)", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Bag-Disjoint Platt Calibration NLL", fontsize=9.6, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True)

    s1_span = [c["1"]["heldout_calib_eval"]["aux"]["sdpa_log_bias_q05_q95_span_nats"] for c in calibs]
    s2_span = [c["2"]["heldout_calib_eval"]["aux"]["sdpa_log_bias_q05_q95_span_nats"] for c in calibs]
    m1_deg = [s["M1"]["degraded_sdpa_log_ratio_nats"] for s in summaries]
    m1s_deg = [s["M1_stream"]["degraded_sdpa_log_ratio_nats"] for s in summaries]
    p2f_deg = [s["B5_P2F"]["degraded_sdpa_log_ratio_nats"] for s in summaries]
    c_means = [np.mean(s1_span), np.mean(s2_span), np.mean(m1_deg), np.mean(m1s_deg), np.mean(p2f_deg)]
    c_sds = [np.std(s1_span, ddof=1), np.std(s2_span, ddof=1), np.std(m1_deg, ddof=1), np.std(m1s_deg, ddof=1), np.std(p2f_deg, ddof=1)]
    ax3.bar(np.arange(5), c_means, yerr=c_sds, capsize=3.5, width=0.55, color=["#3B82F6", "#BE185D", "#15803D", "#0D9488", "#F59E0B"], edgecolor="#1E293B")
    for i in range(5):
        ax3.text(i, c_means[i] + c_sds[i] + 0.10, f"{c_means[i]:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax3.set_xticks(np.arange(5))
    ax3.set_xticklabels(["S1 Depth\nq05-q95 Span", "S2 Thermal\nq05-q95 Span", "M1 Test\nDegraded Shift", "M1_stream\nDegraded Shift", "B5_P2F\nDegraded Shift"], fontsize=7.6)
    ax3.set_ylim(0, 5.2)
    ax3.set_ylabel("Post-Norm SDPA Log-Bias Shift (nats)", fontsize=8.8, fontweight="bold")
    ax3.set_title("(c) Post-QK-Norm Log-Bias Dynamic Range", fontsize=9.6, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_heldout_calibration_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_heldout_calibration_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_style()
    root = Path(__file__).resolve().parents[1]
    res_root = root / "results"
    octo = res_root / "octosense_8b"
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    boot = json.loads((octo / "paired_bootstrap_summary.json").read_text(encoding="utf-8"))
    perm = json.loads((octo / "sign_flip_permutation_summary.json").read_text(encoding="utf-8"))
    seeds = [json.loads((octo / f"seed{s}_summary.json").read_text(encoding="utf-8")) for s in (42, 1337, 2027)]

    build_fig1(out_dir)
    build_fig2(boot, perm, out_dir)
    build_fig3(boot, seeds, out_dir)
    build_fig4_and_fig5(res_root, boot, out_dir)
    print(f"Generated Figures 1-5 (PDF + PNG) in {out_dir.relative_to(root)}/")


if __name__ == "__main__":
    main()
