# Day 4 (Gate 1) — Research Gap & Falsifiable Hypothesis

- **Author / Role:** Anagha — Intern 11 (Research & Methods, Team 1)
- **Date:** Day 4 (`2026-12-28`)
- **Status:** Draft for **Day 4 Gate 1 Mentor Review** — **not frozen** until **Day 7 (Gate 2)**
- **Source notes:** [Project Diary (Anagha) — Google Doc](https://docs.google.com/document/d/1O3f-zOtphZTduN8kPuZCDponlVIrKgpBAnE5oAQ_J8Y/edit?tab=t.vve8u4hw4xjo) and the **Research & Methods** tab
- **Related docs:** [`day1_paper_notes.md`](day1_paper_notes.md), [`day2_research_paper_notes.md`](day2_research_paper_notes.md), [`day3_baselines.md`](day3_baselines.md), [`../intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md), [`../shared/paper_comparison.md`](../shared/paper_comparison.md)

> **Honesty & pre-Day-7 rule:** This document defines our gap statement and falsifiable hypothesis **before** viewing any test-set results. No GPU run was executed and no test data was touched. We do not claim `"state-of-the-art"` or `"novel"` — our goal is a fair, controlled test against existing baselines under equal compute budgets.

---

## 1. Research Gap

Our project trains a frozen **SAM ViT-B** backbone with **LoRA** adapters for **prostate MRI segmentation** across **6 hospital sites** (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK`; 116 total cases) using federated learning (FL). Raw MRI scans remain local at each hospital; only adapter updates are sent to the central server for aggregation.

Because MRI scanners, acquisition protocols, and patient cohorts differ across hospitals (non-IID data shift), standard federated averaging (`FedAvg-LoRA`) can produce acceptable average performance while leaving one or more sites substantially weaker.

### How Existing Methods Relate (and Where They Differ)

| Method | Citation | What It Actually Does | Gap Relative to Our Test |
| :--- | :--- | :--- | :--- |
| **q-FFL / q-FedAvg** | Li et al. (ICLR 2020; [arXiv:1905.10497](https://arxiv.org/abs/1905.10497), [OpenReview](https://openreview.net/forum?id=ByexElSYDr)) | Reformulates the FL optimization objective to place higher emphasis on clients with larger local objective loss, encouraging a more uniform performance distribution across clients. | Formulated for general FL full-model updates, not specifically tested for LoRA adapter aggregation on a frozen SAM ViT-B backbone across 6 heterogeneous prostate MRI sites. *(Serves as our fairness baseline `qffl_lora`.)* |
| **FedEx-LoRA** | Singhal, Ponkshe, & Vepakomma (2024 arXiv / ACL 2025; [ACL Anthology](https://aclanthology.org/2025.acl-long.67/), [arXiv:2410.09432](https://arxiv.org/abs/2410.09432)) | Adds a residual error term to the frozen pre-trained weights to eliminate the inexact cross-term error from separately averaging LoRA matrices `A` and `B`. | Addresses **aggregation exactness** on LLM/NLP benchmarks — not **client fairness** or worst-site Dice on medical image segmentation. |
| **FedSA-LoRA** | Guo et al. (ICLR 2025; [arXiv:2410.01463](https://arxiv.org/abs/2410.01463), [OpenReview](https://openreview.net/forum?id=iX3uESGdsO)) | Keeps both LoRA matrices `A` and `B` trainable locally, but **selectively aggregates only matrix `A`** (capturing shared/general knowledge) while keeping `B` local (client-specific personalization). | Addresses **personalization vs. shared knowledge** via selective matrix aggregation — does not reweight global adapter aggregation by per-site validation loss to raise the worst hospital site. |
| *(Additional context)* **FedSCA** | Zhang et al. (2025; [arXiv:2503.15390](https://arxiv.org/abs/2503.15390)) | Uses local PEFT, partial low-level adapter transmission, and **similarity-guided collaborative aggregation (SGCA)** for heterogeneous medical image segmentation. | Guides collaboration by **similarity**, rather than **validation loss** targeting worst-site Dice. |
| *(Additional context)* **Fed-LWR** | Yan et al. (MICCAI 2024; [arXiv:2410.19765](https://arxiv.org/abs/2410.19765)) | Measures **layer-wise feature-representation divergence** between local and global models and reweights aggregation per layer to improve fairness in medical FL segmentation. | Uses **layer-wise feature divergence** (full-model framing), rather than lightweight **client-level validation-loss weighting** of LoRA adapters on frozen SAM ViT-B. |

### Core Question to Test
> **Can client-level, validation-loss-based weighting of LoRA adapter updates improve the worst-performing hospital site (`wDice`) without degrading equal-weight average performance (`aDice`), compared fairly against both `FedAvg-LoRA` (`fedavg_lora`) and `q-FFL`-style weighting (`qffl_lora`) — and without the gain being explained solely by LoRA `B-only` aggregation math (`ffa_lora`)?**

*(Because someone may already have studied parts of loss-weighted federated LoRA aggregation, we narrow our claim strictly to what controlled, equal-budget experiments demonstrate on this 6-site benchmark.)*

---

## 2. Falsifiable Hypothesis

Under identical patient-level splits, equal compute budgets (`rounds`, `local_epochs`, `batch_size`, `max_steps`), the same sites (all 6 sites; fallback floor ≥ 4/6 sites), and at least **3 random seeds** per method:

- **H1 (Proposed hypothesis):** Validation-loss-based weighting of LoRA updates (`loss_weighted`) improves **worst-site Dice (`wDice`)** by at least **`+m_w`** *(proposed: `+0.03`)* without reducing **equal-weight average Dice (`aDice`)** by more than **`m_a`** *(proposed: `0.02`)*, relative to **both** `fedavg_lora` (**C1**) **and** `qffl_lora` (**C2**), and this gain is **not** explained purely by `B-only` aggregation math (`ffa_lora`, **C3**).
- **H0 (Null hypothesis):** Validation-loss-based weighting does **not** reliably improve `wDice` beyond `+m_w` over **both** `fedavg_lora` and `qffl_lora` (or any observed difference falls inside wide small-sample confidence intervals or is explained by `ffa_lora`).

Valid experimental outcomes follow Intern 14's Gate 1 decision table ([`docs/intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md)): **Support**, **No effect / Inconclusive**, or **Harm** — using **direct paired patient-level bootstrap 95% confidence intervals** for `ΔwDice` and `ΔaDice`. A properly reported null or negative result is an acceptable scientific outcome.

---

## 3. Evaluation Plan (Summary)

### Baselines & Controls
1. **`fedavg_lora` (`FedAvg-LoRA`):** Plain averaging baseline (**C1**).
2. **`qffl_lora` (`q-FFL`-style):** Loss-based fairness baseline (**C2**).
3. **`ffa_lora` (`FFA-style` / `B-only`):** Freeze-`A`, train/aggregate-`B` control (**C3**) — checks whether any gain comes from avoiding the `A`/`B` cross-term averaging error rather than fairness weighting.

### Metrics Reported (Across ≥ 3 Seeds)
- **Primary:** Equal-weight average Dice (`aDice`) and worst-site Dice (`wDice`), with paired patient-level bootstrap 95% CIs for `ΔwDice` and `ΔaDice`.
- **Per-site transparency:** Individual Dice scores for all 6 hospitals (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK`) with `n_test` per site and all individual seed scores (never dropping bad seeds or outliers).
- **Hardware & reproducibility:** Peak VRAM (`peak_vram_mb`), GPU name, commit hash, and exact config logged in `experiments/runs/<run_id>.json`.

### Known Limitation Flagged Early
- Total dataset size across the 6 sites is **116 cases** (12–30 cases per site), so per-site test sets are small and confidence intervals will be wide.

---

## 4. Open Points for the Day 4 Gate 1 Mentor Meeting

1. Confirm whether **`qffl_lora`** uses local **training loss** or held-out **validation loss** so the **C2** comparison against `loss_weighted` is strictly fair and clearly documented.
2. Confirm the exact `FedSA-LoRA` / `Fed-LWR` scope (literature context in Related Work & Gap vs. additional baseline under the 8 GB GPU budget).
3. Finalize practical margins (`m_w = +0.03`, `m_a = 0.02` proposed by Intern 14) and confirm primary Dice aggregation level (3D volume vs. 2D slice) **before** the Day 7 plan freeze.
4. Confirm Day 5 weighting formula options and LoRA combining modes (`A+B`, `B-only`, and product combining) with Intern 13.
