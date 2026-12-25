# OmniCerebellum: Adaptive Reliability Routing for Replay-Free Sensor Expansion in Frozen Vision-Language Models

Official reference implementation and statistical evaluation suite for **OmniCerebellum**.

## Overview

OmniCerebellum expands a frozen pretrained Vision-Language Model (`Qwen3-VL-2B-Thinking` / `Qwen3-VL-8B-Thinking`) sequentially across pairwise auxiliary sensors (`(RGB, Depth)` in Stage 1 and `(RGB, Thermal)` in Stage 2) without historical replay, and routes multi-sensor tokens at test time through two post-encoder mechanisms:

1. **Replay-Free Pairwise Registration (`OrthoSlot`)**: Per-stage spatial residual adapters (`0.80M` parameters) paired with Gram-Schmidt orthogonal low-rank coordination slots (`r=32`, `0.26M` parameters) and detached `K=4` summary queries.
2. **Modality-Asymmetric Descriptors & Bag-Disjoint Platt Calibration**: `RGB-7D` (combining 3D pre-ViT highlight saturation, contrast, and spatial gradient statistics with 4D post-ViT local dispersion) and `Aux-4D` (post-ViT `3x3` neighborhood spectral rank, energy contrast, neighbor cosine, and norm deviation), calibrated against unimodal task-outcome proxies with anchor-scaled safety floors.
3. **Post-Encoder Token & Attention-Bias Routing (`DormantShellRouter` + Post-Norm `SDPA` Bias)**: Compresses dormant or faulted auxiliary streams from `64 -> 4` decoder summary tokens (`89.07%` clean auxiliary token reduction; `0.65%` synthetic-fault false-wake rate) while injecting pre-softmax log-reliability biases directly after `RMSNorm` and `QK-Norm`.

---

## Repository Structure

```text
.
├── configs/
│   ├── octosense_8b.yaml              # Frozen Qwen3-VL-8B-Thinking synchronized OctoSense benchmark (default main model)
│   ├── nyu_flir_2b.yaml               # Frozen Qwen3-VL-2B-Thinking NYUDepthv2 + FLIR component benchmark
│   ├── profiles/                      # 2B descriptor symmetry profiles (2b_sym, 2b_previt, 2b_asym, ...)
│   ├── ablations/                     # Single-factor method ablations
│   └── octosense_ablations/           # OctoSense calibration, wake-aggregation, and safety-floor ablations
├── results/
│   ├── octosense_8b/                  # 3-seed (42, 1337, 2027) summaries, calibration diagnostics, and
│   │                                  # 104,064 item-level four-choice trial logits (.jsonl.gz)
│   └── ablations/                     # Precomputed 2B and 8B ablation summaries
├── scripts/
│   ├── compute_paired_statistics.py   # Recomputes 10,000-resample bootstrap CIs, exact 2^20 bag sign-flip
│   │                                  # permutation p-values, and Holm-Bonferroni adjustments
│   └── plot_paper_figures.py          # Regenerates Figures 1-5 from `results/`
├── src/                               # Model adapters, OrthoSlot, calibration, SDPA routing, data & scoring
└── tests/                             # Deterministic CPU unit tests for architecture, routing, and splits
```

No raw third-party imagery is redistributed in this repository; full training streams sensor recordings directly from their official upstream repositories (`anthonytec2/OctoSense`, `NYUDepthv2`, and `Teledyne FLIR ADAS v2`).

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Reproducing Statistical Analyses, Figures, and Unit Tests (CPU, < 10 seconds)

### 1. Run the Unit Test Suite

```bash
pytest
```

### 2. Recompute All Paired Bootstrap CIs and Exact $2^{20}$ Sign-Flip Permutation $p$-Values

Verifies all `3 x 34,688 = 104,064` item-level four-choice predictions against the three-seed summaries (`seeds = {42, 1337, 2027}`) to `1e-12` precision, then computes scene-level ($N=128$) and bag-clustered ($G=20$) paired percentile bootstrap $95\%$ CIs ($B=10,000$), exact $2^{20} = 1,048,576$ recording-bag sign-flip permutation $p$-values, and Holm-Bonferroni adjusted $p$-values:

```bash
python3 scripts/compute_paired_statistics.py
```

### 3. Regenerate Publication Figures (Figures 1–5)

```bash
python3 scripts/plot_paper_figures.py
```

Vector PDFs and 300-DPI PNGs are written to `figures/`.

---

## Running Full GPU Training and Evaluation

Full multi-sensor training and evaluation require an `NVIDIA A100-80GB` (or equivalent `>= 48 GB` VRAM) CUDA GPU supporting `bf16` and PyTorch `sdpa`.

### Main Synchronized Three-Sensor Benchmark (`Qwen3-VL-8B-Thinking` on `OctoSense`)

```bash
for SEED in 42 1337 2027; do
  python3 -m src.main \
    --config configs/octosense_8b.yaml \
    --mode octosense_8b \
    --seed "${SEED}" \
    --output-dir outputs
done
```

### 8B Calibration and Wake-Aggregation Ablations (`seed=42`)

```bash
# Lower-quartile patch wake aggregation (8B-Detached, Q_0.25)
python3 -m src.main --config configs/octosense_8b.yaml \
  --ablation configs/octosense_ablations/ablation_quartile_wake_need.yaml \
  --mode octosense_8b --seed 42 --output-dir outputs

# Fixed clean anchor ablation
python3 -m src.main --config configs/octosense_8b.yaml \
  --ablation configs/octosense_ablations/ablation_fixed_clean_anchor.yaml \
  --mode octosense_8b --seed 42 --output-dir outputs

# Fixed 0.35 safety floor ablation
python3 -m src.main --config configs/octosense_8b.yaml \
  --ablation configs/octosense_ablations/ablation_fixed_safety_floor.yaml \
  --mode octosense_8b --seed 42 --output-dir outputs
```

### 2B Descriptor Symmetry Ablations (`Qwen3-VL-2B-Thinking` on `NYUDepthv2` + `FLIR ADAS`)

```bash
for PROFILE in 2b_sym 2b_previt 2b_asym; do
  python3 -m src.main \
    --config configs/nyu_flir_2b.yaml \
    --profile "${PROFILE}" \
    --mode nyu_flir_2b \
    --seed 42 \
    --output-dir outputs
done
```

---

## Citation

If you find OmniCerebellum or its evaluation benchmark useful in your academic research, please cite:

```bibtex
@article{wang2026omnicerebellum,
  title   = {OmniCerebellum: Adaptive Reliability Routing for Replay-Free Sensor Expansion in Frozen Vision-Language Models},
  author  = {Wang, Jiawei},
  journal = {Preprint},
  year    = {2026}
}
```

---

## License

Copyright (c) 2026 Jiawei Wang. **All Rights Reserved.**

This repository is released strictly under the [OmniCerebellum Non-Commercial Academic Research & Attribution License](LICENSE) solely for academic peer review, scientific reproducibility, and non-commercial scholarly baseline comparison (subject to mandatory citation). Commercial use, redistribution, re-hosting, sub-licensing, and integration into third-party libraries or products are strictly prohibited without prior written permission from the author (`JiaweiWang@proton.me`). Upstream datasets and pretrained VLM weights remain subject to their respective original licenses (`anthonytec2/OctoSense` revision `ba8cd6d8`, `Qwen/Qwen3-VL-8B-Thinking` revision `92f3c4b4`, `Qwen/Qwen3-VL-2B-Thinking`, `NYUDepthv2`, and `Teledyne FLIR ADAS v2`).
