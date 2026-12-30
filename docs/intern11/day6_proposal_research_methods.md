# Day 6 — Proposal Draft v1: Abstract, Problem, Literature Review, Gap, Hypothesis & Method (Intern 11 / I1)

- **Author / Role:** Arjun H Nair (`@pewpewpaws`) — **Intern 11 / I1 (Research & Methods, Team 1)**
- **Date:** Day 6 (`2026-12-29`)
- **Status:** **Draft v1 (pre-freeze)** — pending team cross-review and **Day 7 (Gate 2)** plan freeze.
- **Role context:** Continuation of Anagha's Days 1–4 Research & Methods work ([`day1_paper_notes.md`](day1_paper_notes.md), [`day2_research_paper_notes.md`](day2_research_paper_notes.md), [`day3_baselines.md`](day3_baselines.md), and open [PR #21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21)) and Arjun's Day 5 method note (open [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22)).
- **Shared trackers on `main`:** [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md) · [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md) · [`docs/intern14/day3_metric_definitions.md`](../intern14/day3_metric_definitions.md) · [`docs/intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md)
- **Companion Day 6 / Gate 1–2 PRs (open, not yet merged on `main`):**
  - **I4 Proposal Draft v1** (Metrics, Experiment Plan, GPU-Hour Formula, Limitations & Risks): [PR #24](https://github.com/pewpewpaws/FedLoRA-Fair/pull/24)
  - **I2 Split & Leakage Plan (`zenodo.7013610` proposal)**: [PR #23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23) · [PR #20](https://github.com/pewpewpaws/FedLoRA-Fair/pull/20)
  - **I3 Memory Feasibility Risk & Mitigation**: [PR #19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19)
  - **Open Gate 1 blocker issues:** [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) (small `n_test` & Radboud overlap), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) (`I2CVB` restricted / open 6th site), [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) (`8,192 MB` peak training VRAM proof)

> **Pre-Day-7 & Honesty Notice:** This document is a **proposal draft** prepared before the Day 7 plan freeze. No model training, hyperparameter tuning, or held-out test-set evaluation has been performed. All hyperparameter defaults (`gamma`, `w_max`, `ema_lambda`, `q`, `m_w`, `m_a`), dataset choices, and split ratios are explicitly marked as **proposed candidates to lock at Gate 2**. All hardware timings cite verified synthetic smoke-test JSON logs verbatim (`d01`, `d03`). We make no claims of "novelty" or "state-of-the-art" performance, and a well-controlled null, inconclusive, or harm outcome is an acceptable scientific result.

---

## 1. Abstract

Multi-site federated learning (FL) allows hospitals to collaboratively adapt foundation models such as the Segment Anything Model (`SAM ViT-B`) for prostate MRI segmentation without sharing patient scans. However, differences in scanner vendors, magnetic field strengths, acquisition protocols, and cohort distributions create non-IID domain shift across sites. Under standard federated averaging of Low-Rank Adaptation (`LoRA`) parameters (`FedAvg-LoRA`), aggregate average performance can mask substantially weaker segmentation accuracy at individual hospitals. At the same time, clinical deployment and reproducible research settings often impose strict GPU memory limits (`8,192 MB` VRAM ceiling in this study), constraining which layers can be adapted and which FL baselines fit within budget.

**FedLoRA-Fair** proposes a controlled, equal-budget empirical study across 6 open-licensed prostate MRI sites investigating whether **client-level, validation-loss-weighted aggregation of LoRA adapter updates (`loss_weighted`)** improves **worst-site Dice (`wDice`)** without degrading **equal-weight average Dice (`aDice`)** relative to two baselines: plain averaging (`fedavg_lora`) and `q-FFL`-style fairness weighting (`qffl_lora`). Crucially, we include a dedicated **freeze-`A`, train-`B` adapter-aggregation control (`ffa_lora`, based on `FFA-LoRA`)** to separate potential fairness-weighting effects from LoRA's `A`/`B` cross-term averaging error. All methods are evaluated on patient-level splits across at least 3 matched random seeds, reporting per-site scores with `n_test`, direct paired patient-level bootstrap 95% confidence intervals for `ΔwDice` and `ΔaDice`, and peak GPU memory logs. No experimental outcomes are reported in this proposal draft; all success, null/inconclusive, and harm conditions are pre-specified prior to the Day 7 Gate 2 freeze.

---

## 2. Problem Statement

Prostate cancer diagnosis and treatment planning rely on accurate segmentation of the prostate gland in T2-weighted (T2w) MRI. Training segmentation models centrally requires pooling sensitive medical imaging across institutions, which is often restricted by privacy governance. Federated learning keeps imaging data local and shares only parameter updates — and parameter-efficient fine-tuning (`PEFT`) with LoRA further reduces trainable parameters and communication payload when adapting a frozen foundation model (`SAM ViT-B`, `93.74M` base parameters).

Three concrete problems complicate fair, reproducible federated LoRA segmentation in practice:

1. **Cross-site performance disparity under non-IID MRI shift:** Even on the same 6-site prostate MRI benchmark, strong mean Dice can hide lagging sites. For example, in `FLAP-SAM` (Asokan et al., 2024, Table A, p. 12), federated mean Dice is `0.8867`, yet the lowest-performing site (`Site C`) trails at `0.8516` (`3.51` Dice points below the mean and `8.20` points below `Site A` at `0.9336`).
2. **Confounding between fairness weighting and LoRA aggregation math:** Standard FL averages LoRA factors `A` and `B` independently, producing a non-zero cross-term error when local updates diverge across heterogeneous sites (`FedEx-LoRA`, Singhal et al., ACL 2025; `FFA-LoRA`, Sun et al., ICLR 2024). Without a `B-only` control, any observed improvement from a proposed FL LoRA method could be misattributed to fairness reweighting when it actually stems from eliminating cross-term aggregation error.
3. **Strict compute, memory, and sample-size constraints:** Fine-tuning full-encoder LoRA on `SAM ViT-B` is activation-gradient bound and can exceed `8,192 MB` VRAM even at `batch_size=1` (`PEFT-SAM`, Teuber et al., MIDL 2025). Meanwhile, public prostate MRI cohorts contain small per-site test sets, yielding wide confidence intervals and minimum bias on `wDice`, while naive multi-archive combination risks patient leakage across sites (verified in our team's audit of raw `RUNMC` vs. `PROMISE12`, see Issue [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [PR #23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23)).

This project asks a focused, testable question under an `8,192 MB` GPU budget: *When higher-validation-loss sites receive greater aggregation weight during federated LoRA adaptation of frozen `SAM ViT-B`, does worst-site Dice reliably improve without hurting average Dice — beyond both `FedAvg-LoRA`, `q-FFL`-style weighting, and a `B-only` aggregation control?*

---

## 3. Literature Review & Related Work

Our team's verified literature table ([`docs/shared/paper_comparison.md`](../shared/paper_comparison.md)) currently tracks **18 unique peer-reviewed/arXiv papers (16 from 2024–2026) + 1 technical primer** on `main` (rows 1–19), plus **`FedSA-LoRA`** (Guo et al., ICLR 2025) staged as row 20 in open [PR #21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21) (**19 unique papers, 17 from 2024–2026, + 1 technical primer** total). Full reading notes are maintained in [`day1_paper_notes.md`](day1_paper_notes.md), [`day2_research_paper_notes.md`](day2_research_paper_notes.md), [`../intern12/day2_data_paper_notes.md`](../intern12/day2_data_paper_notes.md), [`../intern13/day2_model_paper_notes.md`](../intern13/day2_model_paper_notes.md), and [`../intern14/day2_eval_paper_notes.md`](../intern14/day2_eval_paper_notes.md). Below we synthesize these works across four thematic areas.

### 3.1 Fairness & Resource Allocation in Federated Learning

- **`q-FFL` / `q-FedAvg`** (Li et al., ICLR 2020; [`arXiv:1905.10497`](https://arxiv.org/abs/1905.10497)): Reformulates the FL optimization objective to up-weight clients with higher local loss via exponent `q`, encouraging a more uniform performance distribution across clients. It targets general full-model FL updates rather than LoRA adapters on frozen `SAM ViT-B` or multi-site prostate MRI segmentation, and serves as our core fairness baseline (`qffl_lora`).
- **`Fed-LWR`** (Yan et al., MICCAI 2024; [`arXiv:2410.19765`](https://arxiv.org/abs/2410.19765)): Addresses performance fairness in medical FL segmentation under inter-hospital feature shift by measuring **layer-wise feature-representation divergence** between local and global models and reweighting aggregation per layer. Unlike our lightweight client-level validation-loss weighting of LoRA adapters, `Fed-LWR` requires layer-wise representation comparisons framed around full-model updates.
- **`FairFedMed` / `FairLoRA`** (Li et al., *IEEE TMI* 2025; [`arXiv:2508.00873`](https://arxiv.org/abs/2508.00873)): Benchmarks demographic **group fairness** in federated medical image **classification** (`FairFedMed-Oph`, `FairFedMed-Chest`) and proposes SVD-based low-rank adaptation that shares singular vectors globally while personalizing singular value matrices per demographic group. This differs from our **cross-site worst-hospital fairness** goal in **segmentation** using a single global model.

### 3.2 Federated LoRA & Adapter Aggregation Math

- **`FedEx-LoRA`** (Singhal, Ponkshe, & Vepakomma, 2024 arXiv / ACL 2025; [`arXiv:2410.09432`](https://arxiv.org/abs/2410.09432)): Shows that separately averaging LoRA matrices `A` and `B` introduces an inexact cross-term error, and adds a residual error term `R` to the frozen pre-trained weight matrix to restore exact updates in LLM benchmarks. It targets **aggregation exactness** rather than **fairness** or medical image segmentation.
- **`FFA-LoRA`** (Sun et al., ICLR 2024; [`arXiv:2403.12313`](https://arxiv.org/abs/2403.12313)): Freezes the randomly initialized matrix `A` and trains/aggregates **only** the zero-initialized matrix `B`, eliminating the `A`/`B` cross-term error while lowering communication and privacy-noise overhead. Importantly, it is an **aggregation-exactness and efficiency method, not a fairness objective**; it directly underpins our mandatory `C3` control (`ffa_lora`, documented in [`day3_baselines.md`](day3_baselines.md)).
- **`FedSA-LoRA`** (Guo et al., ICLR 2025; [`arXiv:2410.01463`](https://arxiv.org/abs/2410.01463), staged in [PR #21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21)): Trains both `A` and `B` locally on LLMs, but selectively aggregates only `A` (capturing general knowledge) while keeping `B` local (client-specific personalization). It produces **personalized** client models rather than a single shared global model and does not reweight aggregation by validation loss.
- **`FedSCA`** (Zhang et al., 2025; [`arXiv:2503.15390`](https://arxiv.org/abs/2503.15390)): Combines local PEFT, selective transmission of partial low-level adapters, and **Similarity-Guided Collaborative Aggregation (SGCA)** across heterogeneous medical image segmentation benchmarks. It guides collaboration by **adapter similarity** rather than **validation loss** targeting the worst site.

### 3.3 SAM, PEFT, Medical FL Segmentation & 8 GB Memory Constraints

- **`FLAP-SAM`** (Asokan et al., 2024; [`arXiv:2407.21739`](https://arxiv.org/abs/2407.21739)): Applies LoRA (`r=32`, q/v) plus selective decoder output layers (`θ_UP`, `θ_HYP`) to `SAM vit_b` (`1.712M / 91.767M = 1.9%` trainable on single-class prostate MRI), reconstructing `ΔW = BA`, running plain `FedAvg`, and decomposing back via SVD. While evaluated on the 6-site prostate MRI benchmark (`N=5` slices at `224×224`, `batch_size=32`, `A100-40GB`), it uses no fairness weighting and **reports no peak training VRAM** (hardware capacity only).
- **`pFedSAM`** (Wang et al., 2025; [`arXiv:2509.15638`](https://arxiv.org/abs/2509.15638)): Combines global SAM parameter aggregation with personalized local `L-MoE` modules and decoupled teacher-student knowledge distillation on two public medical segmentation datasets, reinforcing explicit site identity under heterogeneity.
- **`PEFT-SAM`** (Teuber, Archit, & Pape, MIDL 2025; [`arXiv:2502.00418`](https://arxiv.org/abs/2502.00418)): Demonstrates that ViT fine-tuning is **activation-gradient bound** (parameter-to-sequence ratio `~20,000` for ViT-B). In Table 8 (single-image microscopy), full-encoder LoRA (`12.8 GB`) saved only `0.5 GB` over full fine-tuning (`13.3 GB`) — both exceeding `8 GB` — whereas freezing early encoder blocks (**Late PEFT**) substantially reduced VRAM (`Late FT` `9.6–9.7 GB`, `Freeze Encoder` `5.2–5.8 GB`). Note: precision (`fp32` vs. AMP) is unconfirmed in the checked excerpts and `Figure 5` referenced in draft notes was absent in `v2` HTML ([`../intern13/day2_model_paper_notes.md`](../intern13/day2_model_paper_notes.md)).
- **`SAM Fine-tuning Study`** (Gu et al., *MELBA* 2025; [`arXiv:2404.09957`](https://arxiv.org/abs/2404.09957)): Evaluates 18 SAM backbone/scope/PEFT combinations across 17 radiology datasets (including `I2CVB`). In Table 3 (`ViT-B`, `1024×1024`, `batch_size=4`, `A6000`), adding encoder LoRA (`30,578 MB`, `0.80M` trainable) nearly triples VRAM over decoder-only LoRA (`11,530 MB`, `0.65M` trainable; `~2.65×`), quantifying the accuracy-versus-memory trade-off (cannot divide `batch_size=4` VRAM by 4 to estimate `batch_size=1`).
- **`MedSAGa`** (Mahla et al., 2024; [`arXiv:2407.15042`](https://arxiv.org/abs/2407.15042)): Replaces LoRA with `GaLore` low-rank gradient projection on `SAM vit_b`. Flagged as a **caution case**: raw MB/GB values are omitted (so headline `66%`/`61%` claims cannot be independently verified) and §4.3 contradicts Figure 1's legend.

### 3.4 Benchmarks, Leakage Prevention & Fairness Evaluation Statistics

- **`FL-MedSegBench`** (Zhu et al., 2026; [`arXiv:2603.11659`](https://arxiv.org/abs/2603.11659)): Comprehensive FL medical segmentation benchmark (including 2D `Fed-Prostate`) defining our core fairness reporting terminology: `aDice` (equal-weight site mean), `wDice` (worst-client Dice), and `Std`.
- **Moradi et al. (2025)** (*Radiology: AI*; [`arXiv:2507.22790`](https://arxiv.org/abs/2507.22790)): Multi-client T2w prostate MRI FL simulation (`nnU-Net`, 1,294 segmentation patients) underscoring evaluation hygiene (independent test sets, local vs. FL gap) and showing how modest public multi-site cohorts are by comparison.
- **`REFORMS`** (Kapoor et al., *Science Advances* 2024; [`10.1126/sciadv.adk3452`](https://doi.org/10.1126/sciadv.adk3452)) and **Yagis et al. (2021)** (*Scientific Reports*; [`10.1038/s41598-021-01681-w`](https://doi.org/10.1038/s41598-021-01681-w)): Anchor our mandatory **patient-level splitting before 2D slice extraction**, preprocessing isolation, and cross-archive deduplication audits.
- **`Metrics Reloaded`** (Maier-Hein et al., *Nature Methods* 2024; [`10.1038/s41592-023-02151-z`](https://doi.org/10.1038/s41592-023-02151-z)), **El Jurdi et al. (2025)** (*Medical Image Analysis*; [`10.1016/j.media.2025.103565`](https://doi.org/10.1016/j.media.2025.103565)), **CVaR Multi-Group Fairness** (Paes et al., *IEEE JSAIT* 2024; [`10.1109/JSAIT.2024.3397741`](https://doi.org/10.1109/JSAIT.2024.3397741)), and **Wang (2026) Fairness Stats Primer** (non-peer-reviewed technical reference): Motivate explicit empty-mask rules, conditional `HD95` reporting, wide patient-level CIs on small cohorts, minimum-bias awareness on strict `wDice` (tracking `w2Dice` alongside), direct paired bootstrap CIs for method *differences* (never eyeballing bar overlap), and keeping outliers visible.

---

## 4. Research Gap

Across the reviewed literature, three distinct threads remain disconnected under a single controlled comparison:

| Existing Method / Group | Primary Goal | What It Actually Does | Gap Relative to FedLoRA-Fair |
| :--- | :--- | :--- | :--- |
| **`q-FFL` / `q-FedAvg`** (Li et al., 2020) | Global FL fairness | Loss-power objective reweighting on general full-model FL updates | Not specifically controlled against LoRA `A`/`B` cross-term error on frozen `SAM ViT-B` prostate MRI segmentation *(baseline `qffl_lora`)*. |
| **`FedEx-LoRA`** (Singhal et al., 2025) | Adapter aggregation exactness | Adds dense residual `R` to `W₀` to cancel `A`/`B` cross-term error (LLMs) | Does not target worst-site fairness or medical segmentation. |
| **`FFA-LoRA`** (Sun et al., 2024) | Exactness & privacy efficiency | Freezes `A`, trains/aggregates only `B` | Does not reweight clients by loss *(mandatory `C3` control `ffa_lora`)*. |
| **`FedSA-LoRA`** (Guo et al., 2025) | Personalization vs. sharing | Shares `A` globally, keeps `B` local (LLMs) | Produces personalized models, not validation-loss-weighted global aggregation for worst-site Dice. |
| **`FedSCA`** (Zhang et al., 2025) | Heterogeneity mitigation | Partial low-level adapters + similarity-guided aggregation | Reweights by **similarity**, not **validation loss** targeting worst-site Dice. |
| **`Fed-LWR`** (Yan et al., 2024) | Medical FL fairness | Layer-wise re-aggregation by feature-representation divergence | Uses **layer-wise feature divergence** (full-model framing), not lightweight client-level validation-loss weighting on frozen `SAM ViT-B`. |
| **`FairFedMed` / `FairLoRA`** (Li et al., 2025) | Demographic group fairness | SVD-based personalized singular values for classification | Targets **demographic subgroups** in **classification**, not **worst-hospital site** in **segmentation**. |
| **`FLAP-SAM`** (Asokan et al., 2024) | Comm-efficient 3D SAM FL | LoRA + `UP`/`HYP`, `ΔW = BA` + SVD with plain **`FedAvg`** | No fairness objective and no peak training VRAM reported under `8,192 MB`. |

**Narrow, honest gap statement:** Prior work has separately studied (i) loss-based fairness objectives in full-model FL (`q-FFL`), (ii) LoRA aggregation exactness and selective sharing (`FedEx-LoRA`, `FFA-LoRA`, `FedSA-LoRA`), (iii) layer-wise or similarity-guided medical FL (`Fed-LWR`, `FedSCA`), and (iv) parameter-efficient federated SAM segmentation (`FLAP-SAM`, `pFedSAM`). **We test a single, tightly scoped empirical question that none of these papers isolate directly:** *Under an `8,192 MB` GPU constraint, equal compute budgets, and patient-level splits across 6 open-licensed prostate MRI sites, does client-level validation-loss-weighted global LoRA aggregation improve worst-site Dice without degrading average Dice relative to both `FedAvg-LoRA` and `q-FFL`-style weighting — while ruling out `B-only` LoRA aggregation math as the sole explanation?*

*(We deliberately avoid claiming this is the "first" study of loss-weighted federated LoRA, since related ideas may appear concurrently; our contribution is bounded strictly to what controlled, reproducible experiments demonstrate.)*

---

## 5. Falsifiable Hypothesis & Decision Criteria

Following Anagha's Day 4 Gate 1 gap/hypothesis draft (open [PR #21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21)) and Intern 14's merged decision criteria ([`docs/intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md)), under identical patient-level splits, equal budgets (`rounds`, `local_epochs`, `batch_size`, `max_steps`), the same 6 sites (fallback floor `>= 4/6` sites), and `>= 3` matched random seeds per method:

- **H1 (Proposed Hypothesis):** Validation-loss-weighted LoRA aggregation (`loss_weighted`) improves **worst-site Dice (`wDice`)** by at least **`+m_w`** *(proposed: `+0.03`)* without reducing **equal-weight average Dice (`aDice`)** by more than **`m_a`** *(proposed: `0.02`)*, relative to **both**:
  - **C1:** plain averaging (`fedavg_lora`), and
  - **C2:** `q-FFL`-style fairness weighting (`qffl_lora`),
  - and this gain is **not** explained purely by LoRA `B-only` aggregation math (**C3:** `ffa_lora`).
- **H0 (Null Hypothesis):** `loss_weighted` does **not** reliably improve `wDice` beyond `+m_w` over both `fedavg_lora` and `qffl_lora` (or the improvement falls inside wide small-sample confidence intervals, hurts `aDice` beyond `m_a`, or is matched by `ffa_lora` alone).

Decisions are evaluated strictly via **direct paired patient-level bootstrap 95% confidence intervals** (`B = 5000` proposed) for `ΔwDice` and `ΔaDice` (never by eyeballing overlapping error bars). Pre-registered outcome labels are **Support**, **No effect / Inconclusive**, or **Harm**, and every individual seed and low-Dice outlier is reported transparently.

---

## 6. Method (Aligned with Day 5 Specification)

All formulas, `method` values, and `aggregation` keys below align with [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md) and the full Day 5 method note in open [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22).

### 6.1 Problem Setup & Local Validation-Loss Protocol

- **Sites & rounds:** $K$ hospital sites ($k \in \{1, \dots, K\}$, target $K = 6$; minimum fallback $K \ge 4$) trained for $T$ federated rounds ($t \in \{1, \dots, T\}$).
- **Backbone & adapters:** Frozen `SAM ViT-B` weight matrices $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ augmented at selected layers with LoRA factors:

$$
A_k^{(t)} \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad
B_k^{(t)} \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad
s = \frac{\alpha}{r}, \qquad
\Delta W_k^{(t)} = s \, B_k^{(t)} A_k^{(t)}.
$$

- **Privacy-preserving loss signal:** Before round $t$'s local updates (using the global model broadcast from round $t-1$), each site $k$ evaluates a scalar loss $\ell_k^{(\text{val}, t)} \ge 0$ strictly on its local **validation** split (never test data). Only adapter updates and scalar losses leave each site; no MRI scans are shared.
- **Aggregation weights:** Every method produces normalized non-negative weights $w_k^{(t)} \ge 0$ with $\sum_{k=1}^{K} w_k^{(t)} = 1$, cleanly decoupled from the LoRA combining rule.

### 6.2 Client Weighting Functions (`method` Key)

*(Hyperparameter names use `gamma`, `w_max`, `ema_lambda`, `eps`, and `q` to avoid collision with LoRA's scaling hyperparameter `alpha`.)*

1. **`fedavg_lora` (C1 — plain averaging baseline, non-fairness):**
   - Uniform per-site weights $w_k = 1/K$ *(recommended default, matching equal-weight `aDice`)* vs. sample-count weights $w_k = n_k / \sum_j n_j$. One choice will be locked at Gate 2.
2. **`qffl_lora` (C2 — `q-FFL`-style fairness baseline, Li et al. 2020):**
   - Objective: $\min_{\theta} \sum_{k=1}^{K} \frac{p_k}{q+1} F_k(\theta)^{q+1}$ with fixed $q \ge 0$ (e.g., `q = 2.0`).
   - Either **exact `q-FedAvg`** (with Lipschitz estimate $L$, $\Delta_k^{(t)} = L(\theta^{(t)} - \theta_k^{(t+1)})$, $g_k^{(t)} = F_k^{q}\Delta_k^{(t)}$, $h_k^{(t)} = q F_k^{q-1}\|\Delta_k^{(t)}\|_2^2 + L F_k^{q}$) or **simplified loss-power weighting** $w_k^{(t)} \propto p_k \max(F_k, \varepsilon)^q$.
   - *Gate 2 guard:* We must explicitly lock (a) exact vs. simplified variant, (b) training loss vs. validation loss, and (c) fixed $q$ so that `qffl_lora` and `loss_weighted` remain genuinely distinct (not identical formulas with renamed parameters).
3. **`loss_weighted` (Proposed method — validation-loss power-law weighting):**
   - Optional EMA smoothing (damps variance from small validation splits; $\lambda = 1.0$ disables smoothing):

   $$
   \hat{\ell}_k^{(t)} = (1 - \lambda)\,\hat{\ell}_k^{(t-1)} + \lambda\,\ell_k^{(\text{val}, t)}, \qquad \lambda \in (0, 1].
   $$

   - Power-law raw weights ($\gamma \ge 0$; $\gamma = 0$ recovers uniform `fedavg_lora` identically; proposed default $\gamma = 1.0$, Day 12 sweep $\{0.0, 0.5, 1.0, 2.0\}$):

   $$
   \tilde{w}_k^{(t)} = \left(\max\!\left(\hat{\ell}_k^{(t)},\, \varepsilon\right)\right)^{\gamma}, \qquad \varepsilon = 10^{-6}.
   $$

   - **Water-filling weight cap** ($w_k^{(t)} \le w_{\max}$, proposed default $w_{\max} = 0.50$, keeping $\sum_k w_k^{(t)} = 1$): prevents one noisy or corrupted site from dominating a round.
   - **Edge-case rules:** `NaN`/`Inf`/negative losses fail the round explicitly (`status: "failed"`, never silently dropped); all-zero losses fall back to uniform $1/K$ with a logged warning; high-variance splits ($n_{\text{val}} \le 3$) are flagged and raw per-round loss vectors are logged alongside $w_k^{(t)}$.
   - *(Optional `softmax` temperature weighting $\propto \exp(\beta \hat{\ell}_k^{(t)})$ is documented in [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) as an alternative only — not run unless swapped before Gate 2.)*
4. **`ffa_lora` (C3 — adapter-aggregation control, NOT a fairness objective):**
   - Uses uniform weights $w_k = 1/K$ with `aggregation = "b_only"` (Sun et al., ICLR 2024) to test whether improvements stem from removing the `A`/`B` cross-term error rather than loss reweighting.

### 6.3 LoRA Combining Options (`aggregation` Key)

| Option | Rule | Cross-Term Error | Truncation Error | Mutates `W₀`? | `attn.qkv` (`768×2304, r=4`) Upload / Block (`fp32`) | Separate `q+v` (`2×768×768, r=4`) Upload / Block (`fp32`) | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ab`** | $\Delta W = s\,\bar{B}\bar{A}$ | Non-zero ($E_{\text{cross}}$) | None | No | `12,288` params (`48.0 KB`) | `12,288` params (`48.0 KB`) | Default FL LoRA baseline |
| **`b_only`** (`FFA-LoRA`) | Shared frozen $A^{(0)}$; $\Delta W = s\,\bar{B}A^{(0)}$ | **Zero** (exact) | None | No | `9,216` params (`36.0 KB`, **`-25.0%`**) | `6,144` params (`24.0 KB`, **`-50.0%`**) | **C3 control** & Day 12 ablation |
| **`product`-SVD** (`FLAP-SAM`) | $\overline{\Delta W} = s\sum w_k B_k A_k \rightarrow$ rank-$r$ SVD | Zero | Yes (if rank $> r$) | No | `12,288` client; `6.75 MB` server | `12,288` client; `4.50 MB` server | Optional stretch check |
| **`product`-Residual** (`FedEx-LoRA`) | Add $R = \overline{\Delta W} - s\,\bar{B}\bar{A}$ to $W_0$ | Zero | **Zero** (exact) | **Yes** | `12,288` upload; `6.75 MB` dense `R` broadcast | `12,288` upload; `4.50 MB` dense `R` broadcast | Optional exactness reference |

*(`FedSA-LoRA` is kept as literature contrast only — not an `aggregation` key — because keeping `B` local creates personalized models rather than one shared global model. Exact `attn.qkv` parameter accounting clarifies that `b_only` saves `25.0%` on fused `qkv` projections vs. `50.0%` on square `q`/`v` projections, and does not reduce early ViT activation memory.)*

If any non-LoRA modules (e.g., mask decoder or selective `UP`/`HYP` layers) are unfrozen, they must be **identical across all compared methods** and aggregated via $\bar{\phi}^{(t)} = \sum_k w_k^{(t)} \phi_k^{(t)}$ using the same weights $w_k^{(t)}$.

### 6.4 Verified Memory Footprint Baseline & 8,192 MB Feasibility

Current verified smoke-test evidence on Colab `Tesla T4` (`14,912.69 MB` total VRAM, `8,192 MB` software cap):
- **Day 1 inference-only baseline** ([`d01-smoke-none-s0-20261224-183833.json`](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json)): `sam_vit_b_01ec64.pth` (`93,735,472` params, `357.7 MB`), synthetic `1024×1024×3` `inference_mode()` — **`2,771.21 MB`** peak allocated (`3,104.0 MB` reserved).
- **Day 3 single-block, 1-step LoRA smoke test** ([`d03-smoke-none-s0-20261226-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json)): `image_encoder.blocks.11.attn.qkv` (`r=4`, `alpha=4`, `fp32`, `AdamW`, `12,288 / 93,747,760` trainable params) — **`3,537.25 MB`** peak allocated (`3,894.0 MB` reserved), `duration_sec = 11.916 s`, `frozen_unchanged = true`.

As documented in Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) and open [PR #19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19), a single-block 1-step synthetic run **does not prove** full multi-step, multi-client federated training fits under `8,192 MB` (and `lora_A` receives zero gradient on step 1 because `B = 0`). Early-block activation retention will be profiled before freezing the final LoRA block range, resolution, and mixed-precision settings.

### 6.5 Planned Week 2 Unit Tests (Summary)

When federation code is implemented (Day 9, not yet written), automated tests will verify: (1) weight normalization and non-negativity, (2) exact equivalence `loss_weighted(gamma=0.0) == uniform`, (3) water-filling cap enforcement, (4) `NaN`/`Inf`/negative loss rejection and all-zero fallback, (5) `b_only` zero cross-term error, (6) `ab` analytical cross-term residual match, (7) `product`-Residual exactness, (8) CPU determinism, and (9) matching non-LoRA layer aggregation (full 9-item checklist in [PR #22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) §5).

---

## 7. Integration with Team Proposal v1 Sections & Day 7 Freeze Checklist

To keep Proposal v1 modular and conflict-free, the remaining sections live with their respective owners:
- **Dataset Scope, Citations, Patient-Level Splits & Leakage Protocol (I2):** Open [PR #23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23) proposes switching from the legacy 6-site manifest (`116` cases; restricted `I2CVB` + `12` exact Radboud pixel duplicates between raw `PROMISE12` and `RUNMC` + `0` masks in raw TCIA downloads) to **`zenodo.7013610` (`CC BY 4.0`, `Inst 2–7` = 6 open sites, `268` patients)** with `60/20/20` splits (`min n_test = 4`).
- **Memory Feasibility & Runtime Profile (I3):** Open [PR #19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19) & Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18).
- **Metrics, Experiment Plan, Parametric GPU-Hour Estimate, Limitations & Risks (I4):** Open [PR #24](https://github.com/pewpewpaws/FedLoRA-Fair/pull/24) (`E0`–`E6`, `A1`–`A2`, `V1`, and `R1`–`R10`; `t_step` explicitly unmeasured until Day 8 `E0`).

### Decisions Required Before Day 7 (Gate 2) Plan Freeze
1. **Dataset & split scheme** (Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), [PR #23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23)): Confirm `zenodo.7013610` `Inst 2–7` (`268` patients) vs. legacy manifest, and `60/20/20` vs. `70/15/15` vs. `5-fold CV`.
2. **`fedavg_lora` base weight:** Uniform `1/K` *(recommended)* vs. sample-count `n_k / Σ n_j`.
3. **`qffl_lora` formulation:** Exact `q-FedAvg` (train loss) vs. simplified loss-power (val loss), and fixed `q`.
4. **`loss_weighted` defaults:** Confirm `gamma = 1.0`, `w_max = 0.50`, `ema_lambda = 1.0` (no post-freeze test tuning).
5. **Primary `aggregation` mode & `C3` seed budget:** `ab` vs. `b_only`, optional `product` scope, and `ffa_lora` seed count.
6. **Practical margins & Dice unit:** Confirm `m_w = +0.03`, `m_a = 0.02`, 3D volume vs. 2D slice Dice, and whether `HD95` is included.
7. **LoRA placement, target resolution & precision** (Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18), [PR #19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19)): Block cutoff (Late LoRA vs. `blocks.11.attn.qkv`), fused `attn.qkv` vs. separate `q`/`v`, input resolution, and `fp32` vs. AMP.

### Day 6 Cross-Team Review Log *(Pending — Do Not Fabricate)*
- `[ ]` Leave `>= 5` substantive review comments on another team's proposal draft and record the link here once completed.

---

## 8. Verified References

1. Li, T., Sanjabi, M., Beirami, A., & Smith, V. (2020). *Fair Resource Allocation in Federated Learning*. ICLR 2020. [arXiv:1905.10497](https://arxiv.org/abs/1905.10497) · [OpenReview](https://openreview.net/forum?id=ByexElSYDr).
2. Singhal, R., Ponkshe, K., & Vepakomma, P. (2024/2025). *FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Large Language Models*. ACL 2025 (Vol. 1: Long Papers, pp. 1316–1336). [DOI: `10.18653/v1/2025.acl-long.67`](https://aclanthology.org/2025.acl-long.67/) · [arXiv:2410.09432](https://arxiv.org/abs/2410.09432).
3. Sun, Y., Li, Z., Li, Y., & Ding, B. (2024). *Improving LoRA in Privacy-preserving Federated Learning* (`FFA-LoRA`). ICLR 2024. [arXiv:2403.12313](https://arxiv.org/abs/2403.12313) · [OpenReview](https://openreview.net/forum?id=NLPzL6HWNl).
4. Guo, P., Zeng, S., Wang, Y., Fan, H., Wang, F., & Qu, L. (2024/2025). *Selective Aggregation for Low-Rank Adaptation in Federated Learning* (`FedSA-LoRA`). ICLR 2025. [arXiv:2410.01463](https://arxiv.org/abs/2410.01463) · [OpenReview](https://openreview.net/forum?id=iX3uESGdsO).
5. Zhang, Y., Gao, Y., Duan, H., Guo, H., Shah, T., Ranjan, R., & Wei, B. (2025). *FedSCA: Federated Tuning with Similarity-guided Collaborative Aggregation for Heterogeneous Medical Image Segmentation*. [arXiv:2503.15390](https://arxiv.org/abs/2503.15390).
6. Yan, Y., Zhu, L., Li, Y., Xu, X., Goh, R. S. M., Liu, Y., Khan, S., & Feng, C.-M. (2024). *A New Perspective to Boost Performance Fairness for Medical Federated Learning* (`Fed-LWR`). MICCAI 2024. [DOI: `10.1007/978-3-031-72117-5_2`](https://doi.org/10.1007/978-3-031-72117-5_2) · [arXiv:2410.19765](https://arxiv.org/abs/2410.19765).
7. Li, M., Wen, C., Tian, Y., Shi, M., Luo, Y., Huang, H., Fang, Y., & Wang, M. (2025). *FairFedMed: Benchmarking Group Fairness in Federated Medical Imaging with FairLoRA*. *IEEE Transactions on Medical Imaging*. [DOI: `10.1109/TMI.2025.3622522`](https://doi.org/10.1109/TMI.2025.3622522) · [arXiv:2508.00873](https://arxiv.org/abs/2508.00873).
8. Asokan, M., Benjamin, J. G., Yaqub, M., & Nandakumar, K. (2024). *A Federated Learning-Friendly Approach for Parameter-Efficient Fine-Tuning of SAM in 3D Segmentation* (`FLAP-SAM`). [arXiv:2407.21739](https://arxiv.org/abs/2407.21739).
9. Wang, T., Zhao, X., Zhuang, L., Zhao, H., Yin, J., He, Y., Yu, G., & Lin, B. (2025). *pFedSAM: Personalized Federated Learning of Segment Anything Model for Medical Image Segmentation*. [arXiv:2509.15638](https://arxiv.org/abs/2509.15638).
10. Teuber, C., Archit, A., & Pape, C. (2025). *Parameter Efficient Fine-Tuning of Segment Anything Model for Biomedical Imaging* (`PEFT-SAM`). MIDL 2025. [arXiv:2502.00418](https://arxiv.org/abs/2502.00418).
11. Gu, H., Dong, H., Yang, J., & Mazurowski, M. A. (2024/2025). *How to build the best medical image segmentation algorithm using foundation models: a comprehensive empirical study with Segment Anything Model*. *MELBA* (2025). [DOI: `10.59275/j.melba.2025-86a6`](https://doi.org/10.59275/j.melba.2025-86a6) · [arXiv:2404.09957](https://arxiv.org/abs/2404.09957).
12. Mahla, N., D'souza, A., Gupta, S., Kanekar, B., & Jadhav, K. S. (2024). *MedSAGa: Few-shot Memory Efficient Medical Image Segmentation using Gradient Low-Rank Projection in SAM*. [arXiv:2407.15042](https://arxiv.org/abs/2407.15042).
13. Zhu, M., Wang, Z., Mao, A., Li, Y., Xing, X., Yuan, Y., & Lam, E. Y. (2026). *FL-MedSegBench: A Comprehensive Benchmark for Federated Learning on Medical Image Segmentation*. [arXiv:2603.11659](https://arxiv.org/abs/2603.11659).
14. Moradi, A., et al. (2025). *Optimizing Federated Learning Configurations for MRI Prostate Segmentation and Cancer Detection: A Simulation Study*. *Radiology: Artificial Intelligence*, Vol. 7, Issue 5. [DOI: `10.1148/ryai.240485`](https://doi.org/10.1148/ryai.240485) · [arXiv:2507.22790](https://arxiv.org/abs/2507.22790).
15. Kapoor, S., et al. (2024). *REFORMS: Consensus-based Recommendations for Machine-learning-based Science*. *Science Advances*, Vol. 10. [DOI: `10.1126/sciadv.adk3452`](https://doi.org/10.1126/sciadv.adk3452).
16. Yagis, E., et al. (2021). *Effect of data leakage in brain MRI classification using 2D convolutional neural networks*. *Scientific Reports*, Vol. 11. [DOI: `10.1038/s41598-021-01681-w`](https://doi.org/10.1038/s41598-021-01681-w).
17. Maier-Hein, L., et al. (2024). *Metrics reloaded: recommendations for image analysis validation*. *Nature Methods*, Vol. 21, pp. 195–212. [DOI: `10.1038/s41592-023-02151-z`](https://doi.org/10.1038/s41592-023-02151-z).
18. El Jurdi, R., Varoquaux, G., & Colliot, O. (2025). *Confidence intervals for performance estimates in brain MRI segmentation*. *Medical Image Analysis*, Vol. 103, Article 103565. [DOI: `10.1016/j.media.2025.103565`](https://doi.org/10.1016/j.media.2025.103565).
19. Paes, L. M., Suresh, A. T., Beutel, A., Calmon, F. P., & Beirami, A. (2024). *Multi-Group Fairness Evaluation via Conditional Value-at-Risk Testing*. *IEEE JSAIT*, Vol. 5, pp. 659–674. [DOI: `10.1109/JSAIT.2024.3397741`](https://doi.org/10.1109/JSAIT.2024.3397741).
20. Wang, A. (2026). *A Statistics Primer for Fairness in Machine Learning* (non-peer-reviewed technical primer). [Cornell PDF](https://angelina-wang.infosci.cornell.edu/website_files/A_Statistics_Primer_for_Fairness_in_Machine_Learning.pdf).
