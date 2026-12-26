# Day 3 Draft — Metric Definitions and Statistical Rules

- **Author:** Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 3 (`2026-12-26`)
- **Status:** Draft v0.1 (pre-Gate 1, **not frozen** until Day 7 Analysis Plan v1)
- **Related specs:** [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md), [`docs/intern14/day2_eval_paper_notes.md`](day2_eval_paper_notes.md) *(open PR #5)*, [`docs/intern11/day3_baselines.md`](../intern11/day3_baselines.md) *(open PR #7)*

> **Pre-Day-7 rule:** This document defines metrics only. I did not touch any test data and did not run any GPU experiment here. All thresholds marked `<TBD>` will be decided with Team 1 and the Mentor at **Day 4 (Gate 1)** and frozen on **Day 7 (Gate 2)**.

---

## 1. What These Metrics Compare

Every method is evaluated on the same patient-level splits, site list, compute budget, and seeds (`>= 3` seeds each):

- **`fedavg_lora`** — plain averaging baseline.
- **`qffl_lora`** — `q-FFL`-style fairness baseline.
- **`loss_weighted`** — our validation-loss-weighted LoRA aggregation method.
- **`ffa_lora` (`B-only` control)** — adapter-aggregation control (`A+B` vs. `B-only`, as clarified in PR #7's [`docs/intern11/day3_baselines.md`](../intern11/day3_baselines.md)).

If time forces a cut, the minimum viable result covers `fedavg_lora`, `qffl_lora`, and `loss_weighted` on **at least 4 of the 6 sites** with **3 seeds each**.

---

## 2. Core Primary Metrics

These three metrics match the fields in [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md) and the fairness metric names used in `FL-MedSegBench` (`arXiv:2603.11659`).

| Metric | Run-Log Field | Formula | Direction | Why We Use It |
| :--- | :--- | :--- | :--- | :--- |
| **Per-site Dice** (`Dice_k`) | `per_site_dice[k]` | Mean of patient-level Dice scores inside site `k` | Higher is better `[0, 1]` | Shows performance at each hospital separately (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK`). |
| **Average Dice** (`aDice`) | `avg_dice` | $\frac{1}{K} \sum_{k=1}^{K} \text{Dice}_k$ | Higher is better `[0, 1]` | Equal-weight mean across sites. Stops larger sites (`RUNMC`, `BMC`: 30 cases each) from hiding failures at smaller sites (`BIDMC`, `HK`: 12 cases each). |
| **Worst-site Dice** (`wDice`) | `worst_site_dice` | $\min_{k \in \{1,\dots,K\}} \text{Dice}_k$ | Higher is better `[0, 1]` | Direct fairness check: asks whether the lowest-performing hospital improves. |

### Exact Dice Formula (Binary Whole-Gland Segmentation)

For a binary predicted mask $P$ and binary ground-truth mask $G$ for one evaluation unit:

$$\text{Dice}(P, G) = \frac{2 \, |P \cap G|}{|P| + |G|}$$

### Empty-Mask Edge-Case Rules (Evaluation Only)

- **Both $P$ and $G$ empty** (`|P| = 0` and `|G| = 0`): set $\text{Dice} = 1.0$.
- **Exactly one of $P$ or $G$ empty** (`|P| + |G| > 0`, `|P \cap G| = 0`): set $\text{Dice} = 0.0$.
- Do **not** add hidden smoothing terms (like `+1e-5`) to evaluation Dice. Count and report any empty ground-truth or empty predicted masks in the run notes.

### Evaluation Unit: 3D Patient Volume vs. 2D Slice

- **Proposed primary unit:** **3D patient volume** (reconstruct all slices of one patient into one 3D mask before computing `Dice`), then average over the $n_k$ test patients in site $k$.
- **Why:** Slices from the same patient are not independent. Using 3D patient Dice avoids inflating our apparent sample size and matches patient-level splitting.
- **Open check before Day 7:** Confirm whether `FL-MedSegBench` (`Fed-Prostate`) evaluates per 2D slice or per 3D volume so we know if we also need 2D slice Dice as an extra comparison column.

---

## 3. Secondary Fairness and Dispersion Metrics

I will log these **separately** from the primary metrics so they inform analysis without adding clutter to the main decision rule:

| Metric | Formula | Purpose |
| :--- | :--- | :--- |
| **Cross-site Std** (`Std`) | Sample SD of $\{\text{Dice}_1, \dots, \text{Dice}_K\}$ | Lower means more uniform performance across sites. |
| **Best–Worst Gap** (`Gap`) | $\max_k \text{Dice}_k - \min_k \text{Dice}_k$ | Simple spread between best and worst hospital. |
| **Worst-2-sites Mean** (`w2Dice`) | Mean of the 2 lowest site Dice scores | Extra tail-risk check. Reduces single-site noise on `wDice` because `BIDMC` and `HK` have only 12 total cases each. |
| **Boundary metric (`HD95`)** *(optional)* | 95th-percentile Hausdorff distance (mm) | Catches local boundary errors that Dice misses (per *Metrics Reloaded*, 2024). Include only if I2 verifies voxel spacing for all 6 sites and time permits. |
| **Per-site sample size** (`n_test`) | Count of test patients at site `k` | **Mandatory** next to every site score in every table. |

---

## 4. Uncertainty and Statistical Rules for Small Test Sets

Our 6 sites have only **12 to 30 total cases each** (**116 total**). After train/val/test splitting, each per-site test set is very small. Point estimates alone are noisy, so every table and plot must follow these rules:

1. **Always resample at the patient level**, never at the slice level or pixel level.
2. **Per-site error bars (within one run/seed):** Compute **95% non-parametric bootstrap confidence intervals** over the $n_k$ test patients (percentile method, or BCa if scores cluster near `1.0`). Fix the bootstrap seed and resample count (proposed: `B = 5000`, to freeze at Day 7). Report wide intervals honestly.
3. **Seed variation (across $S \ge 3$ seeds):** Report **mean ± SD** across seeds **and** list every individual seed score in an appendix or JSON-linked table. Never drop a bad seed.
4. **Comparing two methods — do NOT eyeball CI overlap:** Compute **direct paired patient-level bootstrap 95% CIs** on the differences:
   - $\Delta \text{wDice} = \text{wDice}(A) - \text{wDice}(B)$
   - $\Delta \text{aDice} = \text{aDice}(A) - \text{aDice}(B)$
   - Run this for: `loss_weighted - fedavg_lora`, `loss_weighted - qffl_lora`, and the `A+B` vs. `B-only` control (`ffa_lora`).
5. **Minimum bias warning:** Because $\text{wDice} = \min_k \text{Dice}_k$ takes the minimum over 6 noisy site estimates, the observed worst site can look worse than its true value by pure chance. Note this explicitly in the **Limitations** section.
6. **Multiple testing:** Checking 6 sites across multiple metrics increases false-positive risk. Treat individual per-site p-values or wins as exploratory; base Gate 1 on the pre-specified primary deltas (`Delta wDice`, `Delta aDice`).
7. **Outliers:** Never delete low-Dice outlier patients silently. Keep them in every reported metric and inspect them visually on Day 12 with I2 and I3.

---

## 5. Equal-Budget & Traceability Requirements

Every score used in a table or Gate check must come from a validated file in `experiments/runs/<run_id>.json` passing `python3 scripts/validate_logs.py`:

- Same `sites`, `split_version`, and `budget` (`rounds`, `local_epochs`, `batch_size`, `max_steps`) across compared methods.
- Same set of random `seed` values (`>= 3` seeds for main experiments).
- Record `gpu_name`, `peak_vram_mb` (against the `8192 MB` target), `git_commit`, and `git_dirty: false`.
- Keep all failed runs (`"status": "failed"` with `"error"`).
- Pre-Day-7 runs: `is_test_eval: false` and `duration_sec <= 900`.
- **Hard cutoff:** no new GPU runs after **Day 12, 15:00**.

---

## 6. Placeholder for Day 4 (Gate 1) Decision Criteria

Thresholds are **not set yet**. I will fill this table on **Day 4** with Team 1 and the Mentor:

| Outcome | Proposed Rule Structure (Margins to Confirm at Gate 1) |
| :--- | :--- |
| **Support** | Paired 95% CI lower bound for `Delta wDice` > `+<m_w>` **and** `Delta aDice` lower bound ≥ `-<m_a>` vs. both `fedavg_lora` and `qffl_lora`. |
| **No effect** | Paired 95% CIs for `Delta wDice` and `Delta aDice` both include `0` (or gains are smaller than noise / margins). |
| **Harm** | Paired 95% CI upper bound for `Delta aDice` < `-<m_a>` **or** `Delta wDice` < `-<m_w>`. |

*(Where `<m_w>` is the minimum meaningful worst-site Dice gain and `<m_a>` is the maximum acceptable average Dice drop.)*

---

## 7. Open Decisions to Confirm Before Day 7 Freeze

1. **Primary Dice unit:** Confirm 3D patient volume vs. 2D slice (and whether to add a 2D column for `FL-MedSegBench` comparison).
2. **Optional `HD95`:** Include as a secondary metric only if I2 confirms consistent voxel spacing across all 6 sites.
3. **Tail-risk backup:** Confirm whether to include `w2Dice` (mean of 2 worst sites) next to strict `wDice`.
4. **Bootstrap details:** Confirm percentile vs. BCa and fix resample count `B` (proposed: `5000`).
5. **Gate 1 margins:** Agree on numeric `<m_w>` and `<m_a>` values at Day 4, accounting for wide small-sample error bars.
