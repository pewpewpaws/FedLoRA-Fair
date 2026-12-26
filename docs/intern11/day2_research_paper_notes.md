# Day 2 Research & Methods Notes — Federated LoRA & Fairness

- **Author / Role:** Anagha — Intern 11 (Research & Methods, Team 1)
- **Date:** Day 2 (`2026-12-25` / uploaded `2026-12-26`)
- **Source notes:** [Project Diary (Anagha) — Google Doc](https://docs.google.com/document/d/1O3f-zOtphZTduN8kPuZCDponlVIrKgpBAnE5oAQ_J8Y/edit?tab=t.vve8u4hw4xjo) and the **Research & Methods** tab
- **Companion table:** [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md)
- **Day 3 baselines:** [`docs/intern11/day3_baselines.md`](day3_baselines.md)

> **Honesty & verification note:** All citations, author lists, years, venues, and DOIs/links below were verified against **arXiv**, **MICCAI**, **IEEE**, and **OpenReview** on **2026-12-26**. Unproven `"state-of-the-art"` or `"novel"` claims are omitted. Exact benchmark metrics are not copied unless verified directly from the paper PDF.

---

## Summary of the 4 Papers Reviewed on Day 2

| Paper | Already in Repo? | Status in This PR |
| :--- | :--- | :--- |
| **FLAP-SAM** (*Asokan et al., 2024*) | Covered in open PR #6 (`feat/intern13-day2-literature-review`) | Cross-referenced below (no duplicate row added to `paper_comparison.md` to avoid double-counting once PR #6 merges). |
| **Fed-LWR** (*Yan et al., MICCAI 2024*) | New | Added to `docs/shared/paper_comparison.md`. |
| **FedSCA** (*Zhang et al., arXiv 2025*) | Already **Row #3** on `main` (Day 1, PR #3) | Cross-referenced below (no duplicate row). |
| **FairFedMed / FairLoRA** (*Li et al., 2025*) | New | Added to `docs/shared/paper_comparison.md`. |

*(Note: For Day 3 baseline selection, **FFA-LoRA** by Sun et al., ICLR 2024, is also added as a new verified row in `docs/shared/paper_comparison.md`.)*

---

## 1. Federated SAM + LoRA for 3D Segmentation — FLAP-SAM (2024)

- **Full Title:** *A Federated Learning-Friendly Approach for Parameter-Efficient Fine-Tuning of SAM in 3D Segmentation*
- **Authors:** Mothilal Asokan, Joseph Geo Benjamin, Mohammad Yaqub, Karthik Nandakumar
- **Year / Venue:** 2024 (arXiv preprint, July 2024; LNCS proceedings 2025)
- **Identifier / Link:** [arXiv:2407.21739](https://arxiv.org/abs/2407.21739) · DOI: `10.48550/arXiv.2407.21739` · Proceedings DOI: `10.1007/978-3-031-77610-6_21`

### What the paper actually does
- Combines federated learning with LoRA-based PEFT on SAM to adapt the model for **3D medical image segmentation** without sharing private scans.
- Analyzes granular components of SAM to tune only select layers (keeping most of SAM and its decoder frozen) to improve communication efficiency and reduce catastrophic forgetting on smaller medical datasets.
- *(See open PR #6 by Intern 13, `docs/day2_model_paper_notes.md`, for detailed PDF verification of `Fed-KiTS`, `Fed-IXI`, and the 6-site prostate MRI benchmark parameters, `ΔW = BA` + SVD server aggregation, and communication savings.)*

### How it differs from our loss-weighted LoRA idea
- Uses plain **`FedAvg`** (no fairness objective and no validation-loss weighting) and targets a 3D multi-slice setup rather than testing whether loss-based reweighting improves worst-site Dice on our 2D SAM ViT-B setup.

---

## 2. Fed-LWR (MICCAI 2024)

- **Full Title:** *A New Perspective to Boost Performance Fairness for Medical Federated Learning*
- **Authors:** Yunlu Yan, Lei Zhu, Yuexiang Li, Xinxing Xu, Rick Siow Mong Goh, Yong Liu, Salman Khan, Chun-Mei Feng
- **Year / Venue:** 2024 (MICCAI 2024)
- **Identifier / Link:** [MICCAI 2024 DOI: `10.1007/978-3-031-72117-5_2`](https://doi.org/10.1007/978-3-031-72117-5_2) · [arXiv:2410.19765](https://arxiv.org/abs/2410.19765) · DOI: `10.48550/arXiv.2410.19765`
- **Official Code:** [github.com/IAMJackYan/Fed-LWR](https://github.com/IAMJackYan/Fed-LWR)

### What the paper actually does
- Frames performance fairness in medical FL around **domain shift / feature shift** caused by scanner, protocol, and demographic differences across hospitals.
- Introduces **layer-wise dynamic bias perception** (measuring differences between local and global feature representations per layer) and **layer-wise re-aggregation** (assigning higher aggregation weights to hospitals with larger representation divergence at specific layers).
- Evaluated on federated medical image segmentation benchmarks (exact dataset list, backbone, and per-site numbers pending full-PDF reading before Day 4 Gate 1).

### How it differs from our loss-weighted LoRA idea
- **Fed-LWR** reweights aggregation **per layer** using **feature-representation divergence** between local and global models (full-model segmentation framing).
- **Our idea** tests a simpler **client-level validation-loss weighting** when aggregating **LoRA adapters** on a frozen **SAM ViT-B** backbone — cheaper to compute and compare against `FedAvg-LoRA` and `q-FFL`-style baselines on an 8 GB GPU.

---

## 3. FedSCA (2025) *(Already Row #3 on `main`)*

- **Full Title:** *FedSCA: Federated Tuning with Similarity-guided Collaborative Aggregation for Heterogeneous Medical Image Segmentation*
- **Authors:** Yumin Zhang, Yan Gao, Haoran Duan, Hanqing Guo, Tejal Shah, Rajiv Ranjan, Bo Wei
- **Year / Venue:** 2025 (arXiv preprint, March 2025)
- **Identifier / Link:** [arXiv:2503.15390](https://arxiv.org/abs/2503.15390) · DOI: `10.48550/arXiv.2503.15390`

See [`docs/intern11/day1_paper_notes.md`](day1_paper_notes.md) for the full Day 1 summary. In short, FedSCA combines local PEFT, partial low-level adapter transmission, and **similarity-guided collaborative aggregation (SGCA)** to handle non-IID heterogeneity across hospitals — distinct from up-weighting higher-loss sites by validation loss.

---

## 4. FairFedMed / FairLoRA (2025 / IEEE TMI)

- **Full Title:** *FairFedMed: Benchmarking Group Fairness in Federated Medical Imaging with FairLoRA*
- **Authors:** Minghan Li, Congcong Wen, Yu Tian, Min Shi, Yan Luo, Hao Huang, Yi Fang, Mengyu Wang
- **Year / Venue:** 2025 (arXiv preprint, August 2025; *IEEE Transactions on Medical Imaging*)
- **Identifier / Link:** [IEEE TMI DOI: `10.1109/TMI.2025.3622522`](https://doi.org/10.1109/TMI.2025.3622522) · [arXiv:2508.00873](https://arxiv.org/abs/2508.00873) · DOI: `10.48550/arXiv.2508.00873`

### What the paper actually does
- Introduces **FairFedMed**, a medical FL benchmark specifically targeting **demographic group fairness** across two components:
  - `FairFedMed-Oph` (2D fundus and 3D OCT ophthalmology images with six demographic attributes)
  - `FairFedMed-Chest` (cross-institutional subsets of `CheXpert` and `MIMIC-CXR`)
- Evaluates six representative FL methods on medical image classification across demographic groups and modalities.
- Proposes **FairLoRA**, an SVD-based low-rank adaptation approach that **shares singular vectors** globally while **customizing singular value matrices per demographic group**.

### How it differs from our loss-weighted LoRA idea
- Targets **demographic group fairness** in **medical image classification** (ophthalmology / chest X-ray) by personalizing singular values per demographic attribute.
- **Our idea** targets **cross-site worst-hospital fairness** in **prostate MRI segmentation** (no demographic group labels) using a single shared global LoRA update weighted by per-site validation loss.

---

## 5 Open Questions (Day 2 Hand-In)

1. **Fed-LWR vs. loss weighting:** Should Day 4's gap statement compare validation-loss client weighting explicitly against feature-shift layer-wise re-aggregation (`Fed-LWR`), and does our 8 GB GPU budget allow checking `Fed-LWR` only as literature context rather than an extra baseline?
2. **Exactness vs. weighting:** Between `FedEx-LoRA` (residual correction), `FLAP-SAM` (`ΔW = BA` + SVD re-factorization), and `FFA-LoRA` (freeze `A`, aggregate `B`), which combining rule isolates **loss-based weighting** most cleanly?
3. **Training vs. validation loss:** For the `q-FFL`-style baseline and our custom weighting rule, should client weights use local training loss or held-out validation loss (ensuring zero test-set leakage before Day 7)?
4. **Full-PDF verification for Fed-LWR & FedSCA:** Check exact prostate MRI dataset overlap (if any) and split protocols before drafting the Gate 1 gap statement on Day 4.
5. **Reconciling team comparison table rows:** Open PR #5 (Intern 14) and PR #6 (Intern 13) also add rows to `docs/shared/paper_comparison.md`; confirm unique count and final row numbering once all Day 2 PRs merge.
