# FedLoRA-Fair — 13-Section Proposal Master Index (Day 7 · Gate 2)

- **Compiled by:** Anagha (`@anaghagowri2-dot`) — Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 7 (`2026-12-30`)
- **Status:** **Gate 2 Plan-Freeze Candidate — Pending Mentor Sign-Off** *(no Mentor approval is assumed or fabricated; after sign-off, any change requires `.github/ISSUE_TEMPLATE/plan_change.md` and must be reported in the paper).*
- **Baseline commit:** `d51b65e` (`main`, after PRs #19–#26 merged)

> **Pre-freeze honesty note:** All 13 sections are complete as linked, peer-reviewed markdown drafts on `main`. No real MRI training, hyperparameter tuning, or held-out test-set evaluation has been performed. Open Gate 1/2 items remain explicitly tracked in Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), and [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18).

---

## All 13 Required Proposal Sections

| # | Section | Primary Merged Source on `main` | Owner | Key Supporting Doc(s) |
| :-: | :--- | :--- | :---: | :--- |
| 1 | **Abstract** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §1 | I1 | — |
| 2 | **Problem** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §2 | I1 | — |
| 3 | **Literature Review** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §3 | I1 + All | [`paper_comparison.md`](paper_comparison.md) (19 unique papers + 1 primer; 17 from 2024–2026) |
| 4 | **Research Gap** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §4 | I1 | [`docs/intern11/day4_gate1_gap_and_hypothesis.md`](../intern11/day4_gate1_gap_and_hypothesis.md) §1 |
| 5 | **Hypothesis** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §5 | I1 + I4 | [`docs/intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md) §1 |
| 6 | **Method** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §6 | I1 | [`docs/intern11/day5_weighting_and_combining.md`](../intern11/day5_weighting_and_combining.md) |
| 7 | **Architecture** | [`docs/intern13/day5_architecture_intern13.md`](../intern13/day5_architecture_intern13.md) | I3 | [`docs/intern13/day4_gate1_memory_intern13.md`](../intern13/day4_gate1_memory_intern13.md), [`docs/intern13/day3_daily_report_intern13.md`](../intern13/day3_daily_report_intern13.md) |
| 8 | **Datasets & Licences** | [`docs/intern12/day5_split_and_leakage_plan.md`](../intern12/day5_split_and_leakage_plan.md) | I2 | [`docs/intern12/day3_license_and_case_log.md`](../intern12/day3_license_and_case_log.md), [`data/CITATIONS.md`](../../data/CITATIONS.md) |
| 9 | **Baselines** | [`docs/intern11/day3_baselines.md`](../intern11/day3_baselines.md) | I1 | [`docs/intern11/day5_weighting_and_combining.md`](../intern11/day5_weighting_and_combining.md) §1 |
| 10 | **Metrics** | [`docs/intern14/day6_proposal_eval_risks.md`](../intern14/day6_proposal_eval_risks.md) §1 | I4 | [`docs/intern14/day3_metric_definitions.md`](../intern14/day3_metric_definitions.md), [`run_log_spec.md`](run_log_spec.md) |
| 11 | **Experiment Plan (seeds, ablations, GPU hours)** | [`docs/intern14/day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md) §5 | I4 | [`docs/intern14/day6_proposal_eval_risks.md`](../intern14/day6_proposal_eval_risks.md) §§2–3, [`docs/intern14/day7_gate2_frozen_analysis_plan.md`](../intern14/day7_gate2_frozen_analysis_plan.md) |
| 12 | **Limitations (& Risks)** | [`docs/intern14/day6_proposal_eval_risks.md`](../intern14/day6_proposal_eval_risks.md) §§4–5 | I4 | Open issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) |
| 13 | **References** | [`docs/intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md) §8 | I1 + All | [`data/CITATIONS.md`](../../data/CITATIONS.md), [`paper_comparison.md`](paper_comparison.md) |

---

## Gate 2 Plan-Freeze Checklist (Pending Mentor Sign-Off)

| # | Freeze Item | Recommended Default | Status |
| :-: | :--- | :--- | :--- |
| 1 | Dataset & open-license sites (Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)) | **`zenodo.7013610` (`Inst 2–7`, `6` open `CC BY 4.0` sites, `268` patients)** | Pending Mentor |
| 2 | Patient-level split scheme | **`60/20/20`** (`split_seed = 42`, `min n_test = 4`, `v1-frozen-d08`) | Pending Mentor |
| 3 | `fedavg_lora` base weight | **`uniform` (`1/K`)** | Pending Mentor |
| 4 | `qffl_lora` variant, loss source & `q` | Confirm exact `q-FedAvg` vs. power variant, train vs. val loss, `q = 2.0` | Pending Mentor |
| 5 | `loss_weighted` primary defaults | **`scheme = "power"`, `gamma = 1.0`, `eps = 1e-6`, `w_max = 0.50`, `ema_lambda = 1.0`** | Pending Mentor |
| 6 | Primary `aggregation` mode & `C3` seed budget | `ab` primary; `ffa_lora` (`b_only`) `3` seeds *(fallback: `1` seed if GPU-tight)* | Pending Mentor |
| 7 | Primary Dice unit, margins & secondary metrics | **3D patient volume**, **`m_w = +0.03`**, **`m_a = 0.02`**, include `w2Dice`; `HD95` conditional on verified spacing | Pending Mentor |
| 8 | Training seeds & bootstrap protocol | **`seeds = [42, 101, 202]`**, percentile bootstrap **`B = 5000`**, **`bootstrap_seed = 2026`** | Pending Mentor |
| 9 | LoRA placement, resolution, precision & budget (Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)) | Start from verified `blocks.11.attn.qkv`, `r=4`, `alpha=4`, `fp32`, `batch_size=1`; finalize exact `rounds`/`local_epochs`/`resolution` after Day 8 `E0` | Pending Day 8 `E0` + Mentor |
| 10 | GPU booking request (Days 8–13) | Template in [`docs/intern14/day7_gate2_frozen_analysis_plan.md`](../intern14/day7_gate2_frozen_analysis_plan.md) §3; lock hours after Day 8 `t_step` | Pending Day 8 `E0` |

## Cross-Team Proposal Review Status (Day 6 → Day 7)
- **Status:** Pending link to another team's Proposal Draft v1 (`≥ 5` review comments not yet logged — do not fabricate placeholder comments).
