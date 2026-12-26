# Day 1 Literature Notes — FedSCA, FedEx-LoRA, and q-FFL

- **Author / Role:** Anagha — Intern 11 (Research & Methods, Team 1)
- **Date:** Day 1 (2026-12-24)
- **Source notes:** [Project Diary (Anagha) — Google Doc](https://docs.google.com/document/d/1O3f-zOtphZTduN8kPuZCDponlVIrKgpBAnE5oAQ_J8Y/edit?tab=t.vve8u4hw4xjo)
- **Companion table:** [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md)

> **Honesty & verification note:** Citations, author lists, years, venues, and DOIs below were verified against **arXiv**, **ACL Anthology**, and **OpenReview** on **2026-12-24**. No quantitative benchmark numbers are quoted here because full-PDF checking is scheduled for Day 2.

---

## Project Overview (Context for Reading)

We aim to segment the prostate gland in T2-weighted MRI scans across **6 hospital sites** without sharing raw patient scans. Using **federated learning (FL)**, each hospital trains locally and sends only small model updates to a central server, which aggregates them into a global update and sends it back to the hospitals.

- **SAM (Segment Anything Model) — ViT-B:** A pre-trained foundation model for image segmentation built on a **Vision Transformer (ViT)** backbone. In our planned setup, the SAM ViT-B backbone remains frozen at both the server and local sites.
- **LoRA (Low-Rank Adaptation):** A small trainable low-rank add-on attached to frozen weights. Compared to full fine-tuning, LoRA reduces the number of trainable parameters, optimizer/gradient memory footprint, and communication size, since only the LoRA adapter updates are sent to the central server.
- **Our hypothesis to test (FedLoRA-Fair):** If hospital sites with higher **validation loss** receive greater weight when aggregating LoRA adapters, does the **worst-performing site** (worst-site Dice) improve without hurting average performance (average Dice) compared to plain averaging (`FedAvg-LoRA`) and a `q-FFL`-style baseline?

---

## 1. FedSCA (2025)

- **Full Title:** *FedSCA: Federated Tuning with Similarity-guided Collaborative Aggregation for Heterogeneous Medical Image Segmentation*
- **Authors:** Yumin Zhang, Yan Gao, Haoran Duan, Hanqing Guo, Tejal Shah, Rajiv Ranjan, Bo Wei
- **Year / Venue:** 2025 (arXiv preprint, March 2025)
- **Identifier / Link:** [arXiv:2503.15390](https://arxiv.org/abs/2503.15390) · DOI: `10.48550/arXiv.2503.15390`

### What the paper actually does
- Targets federated fine-tuning of foundation models for **medical image segmentation** under **non-IID** (heterogeneous) data distributions, with limited compute and communication budgets.
- Combines three components across the FL pipeline:
  1. **Local PEFT:** Parameter-efficient fine-tuning on client devices to keep local training lightweight.
  2. **Partial low-level adapter transmission:** Sends only selected low-level adapters to reduce communication overhead.
  3. **Similarity-Guided Collaborative Aggregation (SGCA):** On the server, uses similarity between client model/adapter information to guide aggregation when hospital datasets differ, rather than relying purely on plain averaging.
- Evaluated in the paper across three federated medical image segmentation benchmarks (exact dataset list and metrics to be checked directly in the PDF on Day 2).

### How it differs from our loss-weighted LoRA idea
- **FedSCA** guides aggregation by **similarity** among client updates to mitigate negative interference from heterogeneous data distributions, alongside partial low-level adapter transmission.
- **Our idea** instead uses each site's **validation loss** to weight adapter aggregation, directly testing whether prioritizing higher-loss sites improves worst-site Dice without degrading mean Dice.

---

## 2. FedEx-LoRA (2024 arXiv / 2025 ACL)

- **Full Title (ACL 2025):** *FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models*
  *(Note: the 2024 arXiv preprint uses "Foundation Models" instead of "Large Language Models".)*
- **Authors:** Raghav Singhal, Kaustubh Ponkshe, Praneeth Vepakomma
- **Year / Venue:** 2024 (arXiv) / July 2025 (ACL 2025, 63rd Annual Meeting, Vol. 1: Long Papers, pp. 1316–1336)
- **Identifier / Link:** [ACL Anthology (`2025.acl-long.67`)](https://aclanthology.org/2025.acl-long.67/) · DOI: `10.18653/v1/2025.acl-long.67` · [arXiv:2410.09432](https://arxiv.org/abs/2410.09432) · DOI: `10.48550/arXiv.2410.09432`

### What the paper actually does
- Points out that standard federated averaging separately averages the low-rank LoRA matrices (`A` and `B`), which introduces mathematical error relative to averaging their product (`BA`).
- Proposes **Federated Exact LoRA (FedEx-LoRA)**, adding a residual error term to the frozen pre-trained weight matrix so the aggregated update matches the exact weighted average of client updates with low computational and communication overhead.
- Evaluated on NLP tasks (arithmetic reasoning, commonsense reasoning, NLU, and NLG) — **not** validated on prostate MRI segmentation in the metadata/abstract we checked.

### How it differs from our loss-weighted LoRA idea
- **FedEx-LoRA** addresses **aggregation exactness** (correcting cross-term bias from separately averaging `A` and `B`), not **client fairness** or loss-based reweighting.
- However, it directly informs our Day 5 method spec and Day 12 ablations: if worst-site gains appear, they could come from how `A` and `B` are combined rather than from loss-based weighting, which is why our plan includes `A+B` vs. `B-only` controls and explicit product-combining checks.

---

## 3. q-FFL (2020)

- **Full Title:** *Fair Resource Allocation in Federated Learning*
- **Authors:** Tian Li, Maziar Sanjabi, Ahmad Beirami, Virginia Smith
- **Year / Venue:** 2020 (ICLR 2020; arXiv preprint 2019)
- **Identifier / Link:** [OpenReview (`ByexElSYDr`)](https://openreview.net/forum?id=ByexElSYDr) · [arXiv:1905.10497](https://arxiv.org/abs/1905.10497) · DOI: `10.48550/arXiv.1905.10497`

### What the paper actually does
- Observes that standard FL objectives (optimizing aggregate average loss) can leave some heterogeneous clients performing poorly even when average performance looks acceptable.
- Proposes **q-Fair Federated Learning (q-FFL)**, an optimization objective inspired by fair resource allocation in wireless networks that assigns greater emphasis to clients with higher loss (controlled by parameter `q`), promoting a more uniform accuracy/performance distribution across clients.
- Introduces **q-FedAvg**, a communication-efficient optimization algorithm for federated networks to minimize the q-FFL objective.

### How it differs from our loss-weighted LoRA idea
- **q-FFL / q-FedAvg** defines a general FL fairness objective and update rule over full client models across federated benchmarks.
- **Our idea** focuses specifically on **validation-loss-based weighting when aggregating LoRA adapters** on a frozen **SAM ViT-B** model for multi-site prostate MRI segmentation. We must compare our weighting fairly against a **q-FFL-style baseline** under equal budgets and seeds (≥ 3 seeds), rather than claiming fairness weighting itself is new.

---

## Open Questions for Day 2+

1. Check the full **FedSCA** PDF to confirm which exact medical segmentation datasets and foundation models it evaluates, and whether any of our 6 prostate MRI sites overlap.
2. Read **FedSA-LoRA** and **FFA-LoRA** (for Day 3 baseline selection and Day 4 Gate 1 gap statement).
3. Record exact aggregation equations and check whether `q-FFL`-style weighting should use training loss or validation loss in our fair comparison baseline.
4. Expand [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md) toward ≥ 12 team papers (≥ 8 from 2024–2026).
