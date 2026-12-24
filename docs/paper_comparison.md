# Shared Paper Comparison Table (FedLoRA-Fair)

Team-wide literature comparison table started on **Day 1 (Intern 11 — Research & Methods)**.

- **Target (Day 2):** ≥ 12 papers total across the team, with ≥ 8 published in **2024–2026**.
- **Current progress:** **3 / 12 papers** (**2 / 8 from 2024–2026**).
- **Verification rule:** Every row must use real titles, authors, years, and verified DOIs/links. Do not add invented numbers or unproven claims (avoid "state-of-the-art" or "novel" unless directly demonstrated). Clearly separate what each paper actually does from our validation-loss-weighted LoRA aggregation idea.

> Detailed Day 1 reading notes for the first three rows are in [`docs/day1_paper_notes.md`](day1_paper_notes.md).

---

## Comparison Table

| # | Paper (Short Name) | Full Title | Authors | Year / Venue | DOI / Link | Domain & Setting | What the Paper Actually Does | Difference vs. Our Loss-Weighted LoRA Idea | Relevance to FedLoRA-Fair | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **q-FFL** | *Fair Resource Allocation in Federated Learning* | Tian Li, Maziar Sanjabi, Ahmad Beirami, Virginia Smith | 2020 (ICLR 2020; arXiv preprint 2019) | [OpenReview](https://openreview.net/forum?id=ByexElSYDr) · [arXiv:1905.10497](https://arxiv.org/abs/1905.10497) · DOI: `10.48550/arXiv.1905.10497` | General federated learning (non-IID clients; full-model updates) | Reformulates the FL optimization objective (q-FFL) to give higher-loss clients greater weight via `q-FedAvg`, encouraging a more uniform performance distribution across clients. | Modifies the general FL objective/update step across clients; does not specifically address LoRA adapter aggregation on a frozen SAM ViT-B backbone or multi-site prostate MRI segmentation. | Motivates our fairness goal (improving worst-performing hospital site rather than average alone) and serves as the basis for our q-FFL-style fairness baseline. | Verified via arXiv & OpenReview (`2026-12-24`); exact benchmark numbers not copied yet (to check from PDF on Day 2). |
| 2 | **FedEx-LoRA** | *FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models* *(arXiv preprint title uses "Foundation Models" in place of "Large Language Models")* | Raghav Singhal, Kaustubh Ponkshe, Praneeth Vepakomma | 2024 (arXiv) / 2025 (ACL 2025, Vol. 1: Long Papers, pp. 1316–1336) | [ACL Anthology](https://aclanthology.org/2025.acl-long.67/) · DOI: `10.18653/v1/2025.acl-long.67` · [arXiv:2410.09432](https://arxiv.org/abs/2410.09432) · DOI: `10.48550/arXiv.2410.09432` | Federated LoRA fine-tuning of LLMs (arithmetic reasoning, commonsense reasoning, NLU, NLG) | Addresses inexact updates caused by separately averaging LoRA matrices `A` and `B` across clients by adding a residual error term to the frozen pre-trained weight matrix to achieve exact aggregated updates with low overhead. | Focuses on **exactness** of aggregating LoRA `A` and `B` matrices (error correction), not on **fairness** or reweighting clients by validation loss. Evaluated on NLP tasks rather than medical image segmentation. | Highlights a key mathematical caveat when combining LoRA adapters and informs our planned adapter-combining comparisons (`A+B` vs. `B-only` control and product options). | Verified via ACL Anthology & arXiv (`2026-12-24`); no prostate MRI experiments verified. |
| 3 | **FedSCA** | *FedSCA: Federated Tuning with Similarity-guided Collaborative Aggregation for Heterogeneous Medical Image Segmentation* | Yumin Zhang, Yan Gao, Haoran Duan, Hanqing Guo, Tejal Shah, Rajiv Ranjan, Bo Wei | 2025 (arXiv, March 2025) | [arXiv:2503.15390](https://arxiv.org/abs/2503.15390) · DOI: `10.48550/arXiv.2503.15390` | Federated medical image segmentation with foundation models under non-IID data | Combines (1) parameter-efficient fine-tuning (PEFT) locally on client devices, (2) selective transmission of partial low-level adapters to reduce communication overhead, and (3) Similarity-Guided Collaborative Aggregation (SGCA) on the server to mitigate non-IID heterogeneity across three federated medical image segmentation benchmarks. | Weights/guides collaboration using **similarity** across client adapters/information to handle heterogeneity, rather than up-weighting clients by **validation loss** to specifically target worst-site performance. | Provides direct domain context for federated PEFT fine-tuning of foundation models under hospital data heterogeneity. Need to read full PDF on Day 2 to confirm exact datasets and whether prostate MRI sites overlap. | Verified via arXiv metadata & abstract (`2026-12-24`); full PDF details & metrics pending Day 2 reading. |

---

## How to Add Rows (Day 2+)

1. Verify the exact title, full author list, year/venue, and DOI or official link (`arXiv`, `ACL Anthology`, `OpenReview`, `Crossref`, `IEEE/MICCAI`, etc.).
2. Fill **What the Paper Actually Does** strictly from verified paper content — do not copy metrics without checking the PDF.
3. Explicitly contrast each method against our **FedLoRA-Fair** hypothesis (validation-loss-weighted aggregation of LoRA adapters on a frozen SAM ViT-B across 6 prostate MRI sites).
4. Update the counter at the top of this file when adding rows.
