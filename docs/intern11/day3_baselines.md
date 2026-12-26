# Day 3 — Baseline Selection & Open Questions (Intern 11)

- **Author / Role:** Anagha — Intern 11 (Research & Methods, Team 1)
- **Date:** Day 3 (`2026-12-26`)
- **Source notes:** [Project Diary (Anagha) — Google Doc](https://docs.google.com/document/d/1O3f-zOtphZTduN8kPuZCDponlVIrKgpBAnE5oAQ_J8Y/edit?tab=t.vve8u4hw4xjo) and the **Research & Methods** tab
- **Related specs:** [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md) (`method` values: `fedavg_lora`, `ffa_lora`, `qffl_lora`, `loss_weighted`), [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md)

> **Important clarification on `FFA-style`:** In the Google Doc draft, `FFA-style` was briefly labeled *"a fairness-oriented baseline."* In the federated LoRA literature, **FFA-LoRA** (*Improving LoRA in Privacy-preserving Federated Learning*, Sun et al., ICLR 2024, [`arXiv:2403.12313`](https://arxiv.org/abs/2403.12313)) actually stands for **Federated Freeze-A LoRA** — it **freezes the randomly initialized matrix `A` and trains/aggregates only the zero-initialized matrix `B`**. It is an **adapter-aggregation control** (matching our Day 12 `A+B` vs. `B-only` ablation), **not** a fairness-reweighting objective. We record that correction here so our baselines and claims stay strictly accurate.

---

## Selected Baselines (Equal Budget, ≥ 3 Seeds Each)

| Baseline | Run-Log `method` | What It Actually Does | Role in FedLoRA-Fair | Points to Confirm Before Day 5 / Day 7 Freeze |
| :--- | :--- | :--- | :--- | :--- |
| **FedAvg-LoRA** | `fedavg_lora` | Combines LoRA adapter updates from hospital sites using plain averaging (uniform or sample-count weighted). | Core non-fairness federated LoRA baseline. | (1) Uniform per-site average vs. sample-count-weighted average? (2) How are LoRA matrices `A` and `B` combined (`A+B` averaging vs. `ΔW = BA` product averaging)? |
| **FFA-style (`FFA-LoRA`-style)** | `ffa_lora` | Based on **FFA-LoRA** (Sun et al., ICLR 2024, [`arXiv:2403.12313`](https://arxiv.org/abs/2403.12313)): freezes randomly initialized matrix `A` and fine-tunes/aggregates **only** zero-initialized matrix `B`. Avoids the `A`/`B` cross-term averaging error and halves trainable/communicated adapter parameters. | **Adapter-aggregation control** (`B-only` vs. `A+B`) — checks whether any gain comes from fixing how LoRA matrices are averaged rather than from loss weighting. *(Not a fairness-reweighting baseline.)* | (1) Confirm the exact `FFA-LoRA` variant/formula and whether `A` is shared identically across all 6 sites at initialization. (2) Confirm which decoder layers (if any) are also trained and aggregated. (3) Confirm whether `FFA-style` runs on full 3+ seeds or as the Day 12 `A+B` vs. `B-only` ablation under the 8 GB GPU budget. |
| **q-FFL-style** | `qffl_lora` | Adapts the fairness-oriented **q-FFL / q-FedAvg** objective (Li et al., ICLR 2020, [`arXiv:1905.10497`](https://arxiv.org/abs/1905.10497)) to give greater weight/attention to higher-loss sites, targeting more uniform performance across hospitals. | Core **fairness baseline** required by the project plan for comparison against our custom validation-loss weighting. | (1) How is `q-FedAvg` adapted to LoRA adapter updates on frozen SAM ViT-B (gradient/Lipschitz approximation vs. simplified loss-power weighting)? (2) What value(s) of `q` will be fixed before the Day 7 plan freeze? (3) Should the loss term use training loss or held-out validation loss? |

---

## How These Compare Against Our Proposed Method (`loss_weighted`)

- **`FedAvg-LoRA`:** Standard averaging, no fairness weighting; tests whether LoRA `A+B` averaging suffers from domain shifts across the 6 sites.
- **`FFA-style` (`B-only`):** Fixes the `A`/`B` averaging cross-term issue by freezing `A`; **no fairness weighting**. Separates aggregation-math gains from fairness-weighting gains.
- **`q-FFL-style`:** Existing loss-based fairness objective from Li et al. (2020), adapted to LoRA updates.
- **Proposed `loss_weighted`:** Uses each site's **validation loss** to weight aggregation of LoRA adapters, testing whether worst-site Dice improves without hurting average Dice relative to **both** `FedAvg-LoRA` and `q-FFL-style` under equal rounds, local epochs, batch size, split version, and ≥ 3 random seeds.

---

## Next Steps (Day 4 — Gate 1)

1. Confirm the exact answers to the open questions above with Intern 13 (Model & Federation) and Intern 14 (Eval & Experiments) before the Day 4 Gate 1 mentor meeting.
2. Draft the **1-page Gate 1 gap statement** comparing our hypothesis against `q-FFL`, `FedEx-LoRA`, `FedSA-LoRA`, `FedSCA`, and `Fed-LWR`, plus a falsifiable hypothesis paired with Intern 14's `support / no effect / harm` criteria.
3. Ensure every baseline runs strictly with **no test-set access before Day 7** and logs all runs via `scripts/validate_logs.py`.
