# Day 5 — Analysis Plan v1 (Evaluation & Experiments)

- **Author / Role:** Anagha (`@anaghagowri2-dot`) — Intern 14 (Evaluation & Experiments, Team 1; covering I4 following the Day 5 role switch noted in PR #22)
- **Date:** Day 5 (`2026-12-28`, synced `2026-12-29`)
- **Status:** **Draft v1 (pre-freeze)** — **not frozen** until **Day 7 (Gate 2)** after Mentor sign-off
- **Related docs on `main`:**
  - [`day3_metric_definitions.md`](day3_metric_definitions.md)
  - [`day4_gate1_decision_criteria.md`](day4_gate1_decision_criteria.md)
  - [`../intern11/day3_baselines.md`](../intern11/day3_baselines.md)
  - [`../intern13/day3_daily_report_intern13.md`](../intern13/day3_daily_report_intern13.md)
  - [`../shared/run_log_spec.md`](../shared/run_log_spec.md)
- **Related open PRs & Gate 1 issues (pending merge / Mentor sign-off before Day 7 freeze):**
  - Open PR [#21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21) — Day 4 Gate 1 gap & hypothesis (`docs/intern11/day4_gate1_gap_and_hypothesis.md`)
  - Open PR [#22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) — Day 5 weighting formula & LoRA combining note (`gamma`, `w_max`, `ema_lambda`, `ab` / `b_only` / `product`)
  - Open PR [#23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23) — Day 5 proposed open-licensed 6-site switch (`zenodo.7013610`, `Inst 2–7`, `268` patients, `60/20/20` split)
  - [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) — patient-level split scheme & small `n_test` on legacy `UCL` / `BIDMC` / `HK`
  - [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) — `I2CVB` open-data access / license blocker
  - [Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) — multi-step & 2-client VRAM check under `8,192 MB`

> **Pre-Day-7 compliance:** This document is a **pre-registered evaluation plan** written before any real MRI training or test-set evaluation. No GPU run was executed and no test data was touched. Any change after the **Day 7 (Gate 2)** freeze requires Mentor approval via `.github/ISSUE_TEMPLATE/plan_change.md` and must be reported in the final paper.

---

## 1. Objective & Falsifiable Hypothesis

Under identical patient-level splits, equal compute budgets (`rounds`, `local_epochs`, `batch_size`, `max_steps`), the same sites, and matched random seeds (`S >= 3` seeds per method):

> Up-weighting higher validation-loss hospital sites during LoRA aggregation (`loss_weighted`) improves **worst-site Dice (`wDice`)** by at least **`+m_w`** without reducing **equal-weight average Dice (`aDice`)** by more than **`m_a`**, compared to **both** `fedavg_lora` (**C1**) **and** `qffl_lora` (**C2**), and this gain is **not** explained purely by LoRA `B-only` aggregation math (`ffa_lora`, **C3**).

Valid scientific outcomes: **Support**, **No effect / Inconclusive**, or **Harm**. Because per-site test sets are small, `"No effect / Inconclusive"` is a valid, honest result.

---

## 2. Metrics Specification

### 2.1 Primary Metrics *(Determine the Gate 1 / Final Outcome)*

| Metric | Run-Log Field | Formula | Direction | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Per-site Dice** (`Dice_k`) | `per_site_dice[k]` | Mean of patient-level binary Dice across the `n_test,k` test patients at site `k` | Higher `[0, 1]` | Always reported alongside **`n_test,k`**. |
| **Average Dice** (`aDice`) | `avg_dice` | $\frac{1}{K} \sum_{k=1}^{K} \text{Dice}_k$ | Higher `[0, 1]` | Equal-weight mean across sites so larger sites do not mask smaller sites. |
| **Worst-site Dice** (`wDice`) | `worst_site_dice` | $\min_{k \in \{1,\dots,K\}} \text{Dice}_k$ | Higher `[0, 1]` | Primary fairness metric. Flag minimum-bias caveat in Limitations. |

- **Exact Dice formula (no hidden smoothing):** $\text{Dice}(P, G) = \frac{2 |P \cap G|}{|P| + |G|}$.
- **Empty-mask rules:** Both empty → `1.0`; exactly one empty → `0.0`. Log counts of empty GT / predicted masks in `notes`.
- **Primary evaluation unit:** **3D patient volume** (reconstruct all slices per patient before computing Dice) — *pending final Day 7 confirmation vs. adding an extra 2D-slice column for `FL-MedSegBench` comparison.*

### 2.2 Secondary Metrics *(Reported Separately — Do Not Override Primary Decision)*

| Metric | Definition | Purpose |
| :--- | :--- | :--- |
| **`Std`** | Sample SD of `{Dice_1, ..., Dice_K}` | Dispersion across hospitals (lower = more uniform). |
| **`Gap`** | `max_k Dice_k - min_k Dice_k` | Best-to-worst site gap. |
| **`w2Dice`** | Mean of the 2 lowest site Dice scores | Tail-risk check reducing single-site minimum noise. |
| **`HD95` (mm)** *(optional)* | 95th-percentile Hausdorff distance | Boundary error check (*Metrics Reloaded*, 2024). Include **only if** I2 confirms voxel spacing for all included sites. |
| **System metrics** | `peak_vram_mb`, `duration_sec`, `gpu_name` | Verify `8,192 MB` target compliance and runtime cost. |

---

## 3. Seeds, Resampling & Uncertainty Protocol

### 3.1 Random Seeds (`>= 3` Matched Seeds)
- **Proposed fixed training seed set (to freeze on Day 7):** `seeds = [42, 101, 202]` *(all primary methods run the **exact same** 3 seeds; never drop or replace a bad seed).*
- **Across-seed summary:** Report **mean ± SD** across all `S >= 3` seeds **plus** every individual seed score in a CSV/table regenerated from `experiments/runs/*.json`.
- **Split seed:** Patient-level splits are **frozen once on Day 8** (`split_version: "v1-frozen-d08"`), using a separate split seed (`42`) independent of training seeds. Never re-split test data per training seed.

### 3.2 Small-Sample Confidence Intervals & Hypothesis Tests
- **Legacy `main` manifest (`site_manifest.csv`):** `116` total cases (`RUNMC`: 30, `BMC`: 30, `I2CVB`: 19, `UCL`: 13, `BIDMC`: 12, `HK`: 12) — under `70/15/15`, smallest `n_test = 2` (Issue #13).
- **Proposed replacement in open PR #23 (`zenodo.7013610`, `Inst 2–7`):** `268` total cases (`45, 74, 82, 24, 24, 19`, all open `CC BY 4.0`) — under recommended `60/20/20`, `n_test = 9, 15, 16, 5, 5, 4` (`min n_test = 4`).
- In **either** dataset option, per-site test sets are small, so **error bars will be wide**.

1. **Resampling unit:** Always resample at the **patient level** (never slice- or pixel-level).
2. **Per-site CIs:** Non-parametric **95% bootstrap CIs** over the `n_test,k` test patients (percentile method, or BCa if clustered near `1.0`), fixed `B = 5000` resamples and fixed `bootstrap_seed = 2026`.
3. **Method comparisons (do NOT eyeball CI overlap):** Compute **direct paired patient-level bootstrap 95% CIs** for:
   - $\Delta \text{wDice} = \text{wDice}(A) - \text{wDice}(B)$
   - $\Delta \text{aDice} = \text{aDice}(A) - \text{aDice}(B)$
   *(Pair the exact same patient bootstrap indices across both methods for each seed; report both per-seed paired CIs and seed-averaged paired CIs.)*
4. **Multiple testing:** Treat per-site exploratory p-values as descriptive only; base the formal decision strictly on pre-specified primary deltas (`C1`, `C2`, plus `C3` confound check).
5. **Outliers:** Never silently remove low-Dice patients. Keep them in every metric and inspect worst-site failure overlays on Day 12 with I2 and I3.

---

## 4. Practical Margins & Decision Rules

### 4.1 Proposed Margins *(For Day 7 Freeze — Before Viewing Test Data)*

| Margin | Proposed Value | Meaning |
| :--- | :--- | :--- |
| **`m_w`** | **`+0.03`** (+3.0 Dice pts) | Minimum meaningful improvement in `wDice`. |
| **`m_a`** | **`0.02`** (−2.0 Dice pts) | Maximum acceptable drop in `aDice` (non-inferiority guard). |

### 4.2 Primary Comparisons

| ID | Comparison (`A - B`) | Question Answered |
| :--- | :--- | :--- |
| **C1** | `loss_weighted` − `fedavg_lora` | Does validation-loss weighting beat plain averaging? |
| **C2** | `loss_weighted` − `qffl_lora` | Does validation-loss weighting beat `q-FFL`-style fairness weighting? |
| **C3** | `loss_weighted` (`ab`) vs. `ffa_lora` (`b_only`) *(and vs. `fedavg_lora`)* | **Confound control:** Did any gain come from fixing LoRA `A`/`B` averaging math rather than fairness weighting? |

### 4.3 Outcome Table (Using 95% CI `[L_w, U_w]` for `ΔwDice` and `[L_a, U_a]` for `ΔaDice`)

| Outcome | Rule | Required Reporting |
| :--- | :--- | :--- |
| **Support** | For **both C1 and C2**: `L_w > +m_w` AND `L_a >= -m_a`, AND **C3** does **not** explain the gain purely via `B-only` math. | State evidence supports H1 under this budget/split; keep exact `n_test`, all seeds, and minimum-bias caveat. |
| **Harm** | For **C1 or C2**: `U_a < -m_a` OR `U_w < -m_w`. | Report clearly that loss weighting hurt average or worst-site Dice relative to that baseline. |
| **No effect / Inconclusive** | All other cases (CIs cross `0`, `L_w <= +m_w`, or **C1** passes while **C2** does not). | Report honestly as **no reliable effect / inconclusive** (never call a point estimate crossing `0` confirmed support). |
| **C3 Confound Flag** | If `loss_weighted` beats `fedavg_lora` on `wDice`, **and** `loss_weighted - ffa_lora` 95% CI for `ΔwDice` spans `0` inside `±m_w`. | Do **not** attribute the gain to fairness weighting; report that LoRA aggregation math explains the observed change. |

---

## 5. Experiment Table (Week 2 Execution Plan)

All runs log one immutable JSON file in `experiments/runs/<run_id>.json` (or `experiments/smoke_tests/`) and must pass `python3 scripts/validate_logs.py`. Hyperparameter names match PR #22 (`gamma` is the loss-weighting exponent so it does **not** collide with LoRA's scaling parameter `alpha`).

**Shared equal-budget placeholders** *(exact integers finalized on Day 7 after Day 8 peak-VRAM profiling; must match identically across `E3`–`E6`)*:
- **Sites:** Legacy `["RUNMC", "BMC", "I2CVB", "UCL", "BIDMC", "HK"]` OR proposed open PR #23 `["INST2_PROSTATE3T", "INST3_PROSTATEDX", "INST4_PMRIDB", "INST5_PROMISE12", "INST6_PROMISE12", "INST7_PROMISE12"]` *(pending Day 7 Mentor decision; fallback floor: `>= 4/6` sites)*
- **Split:** `"v1-frozen-d08"` (frozen patient-level split, zero overlap)
- **Shared budget:** `rounds = <TBD_D7>`, `local_epochs = <TBD_D7>`, `batch_size = <TBD_D7>`, `max_steps = <TBD_D7>`, `resolution = <TBD_D7>`, `lora_blocks = <TBD_D7>` (Day 3 starting point: `blocks.11.attn.qkv`, `r=4`, LoRA `alpha=4`, `fp32`, `batch_size=1`; Day 3 peak allocated = `3,537.25 MB` vs. `8,192 MB` cap)

| Exp ID | Day | Group | `method` | `aggregation` | Proposed `weighting_params` (PR #22) | Seeds | Purpose | `is_test_eval` | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **E0** | D8 | Memory sweep | `smoke` | `none` | `{}` | `0` | 50-step SAM + LoRA sweep across batch sizes / block ranges; verify `peak_vram_mb <= 8192` & 2-client handoff cleanup (#18) | `false` | Planned |
| **E1** | D9 | Central baseline | `centralized` | `none` | `{}` | `42` *(+ 1 rerun)* | Centralized pooled baseline + exact rerun match check | `true` (frozen split) | Planned |
| **E2** | D10 | Gate 3 smoke | `fedavg_lora` | `ab` | `{"scheme": "uniform"}` | `42` | 3-round FL loop smoke across all available sites + fresh-copy E1 rerun (Gate 3) | `false` / val check | Planned |
| **E3** | D11 | **Primary (C1 base)** | `fedavg_lora` | `ab` | `{"scheme": "uniform"}` | `42, 101, 202` | Plain averaging FL baseline (equal budget) | `true` | Planned |
| **E4** | D11 | **Primary (C2 base)** | `qffl_lora` | `ab` | `{"variant": "<exact\|power>", "loss_src": "<train\|val>", "q": 2.0}` | `42, 101, 202` | `q-FFL`-style fairness baseline | `true` | Planned |
| **E5** | D11 | **Primary (Ours)** | `loss_weighted` | `ab` *(or frozen D7 choice)* | `{"scheme": "power", "gamma": 1.0, "eps": 1e-6, "w_max": 0.5, "ema_lambda": 1.0}` | `42, 101, 202` | Validation-loss-weighted LoRA aggregation (single frozen primary config) | `true` | Planned |
| **E6** | D11 / D12 | **Confound control (C3)** | `ffa_lora` | `b_only` | `{"scheme": "uniform"}` | `42, 101, 202` *(fallback: 1 seed if GPU-tight)* | Freeze-`A`, aggregate-`B` control — checks aggregation math vs. fairness weighting | `true` | Planned |
| **A1** | D12 *(<=15:00)* | Ablation: strength | `loss_weighted` | `ab` | `gamma` ∈ `{0.0, 0.5, 1.0, 2.0}` | `>= 1` *(3 if time)* | Weight-strength sensitivity (`gamma = 0.0` verifies `fedavg_lora` equivalence; strictly ablation) | `true` | Planned |
| **A2** | D12 *(<=15:00)* | Ablation: combining | `fedavg_lora` & `loss_weighted` | `product` *(vs. `ab`, `b_only`)* | Match primary | `>= 1` *(3 if time)* | Compare `ΔW = BA` product combining vs. `ab` and `b_only` | `true` | Planned |
| **V1** | D13 | Gate 4 trace | *(regen only)* | — | — | — | Regenerate every table & figure from saved JSON logs; trace 5 paper numbers to logs with Mentor | — | Planned |

### Minimum Viable Floor (If Time or GPU Forces a Cut)
- **Must complete:** `E3` (`fedavg_lora`) + `E4` (`qffl_lora`) + `E5` (`loss_weighted`), **`>= 4 / 6` sites**, **`3` seeds each**, with `wDice` 95% bootstrap CIs.
- **Not required under a severe cut:** all 6 sites, a second backbone model, or the full ablation grid (`A1`–`A2`).
- **Hard stop:** **No new GPU runs after Day 12, 15:00.**

---

## 6. Reproducibility, Logging & Failure Policy

1. **Immutable logs:** One JSON per run in `experiments/runs/<run_id>.json` following [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md).
2. **Failed runs stay:** Log crashes/OOMs with `"status": "failed"` and `"error"` — never delete or overwrite.
3. **Clean commits for paper numbers:** `git_dirty: false` required for Gate 3, Gate 4, and final paper tables.
4. **Validation gate:** Run `python3 scripts/validate_logs.py` before every PR and before generating tables on Day 13.
5. **No tuning on test data:** Freeze hyperparameters (`gamma`, `w_max`, `ema_lambda`, `q`, `r`, `lr`, `rounds`, `local_epochs`, `batch_size`, `resolution`) on Day 7 using **validation only**.
6. **Table regeneration & 5-number trace (Day 13 Gate 4):** A second teammate regenerates every table and plot directly from saved JSON logs; Mentor traces 5 paper numbers back to exact `run_id` logs.

---

## 7. Open Decisions Required Before Day 7 (Gate 2) Freeze

| # | Decision | Owner(s) | Current Proposed Default |
| :--- | :--- | :--- | :--- |
| 1 | Dataset choice & split scheme (`I2CVB` blocked in #17; PR #23 proposes `zenodo.7013610` `Inst 2–7`) | I2 + Mentor | `zenodo.7013610` (`Inst 2–7`, `268` patients, `60/20/20`) |
| 2 | Primary Dice unit (3D patient volume vs. 2D slice) | I4 + Mentor | **3D patient volume** (+ optional 2D column) |
| 3 | Practical margins `m_w` and `m_a` | I1 + I4 + Mentor | `m_w = +0.03`, `m_a = 0.02` |
| 4 | Include `w2Dice` & optional `HD95` | I2 + I4 | Include `w2Dice`; `HD95` only if voxel spacing verified across all included sites |
| 5 | `qffl_lora` exact variant & loss source (train vs. val loss) | I1 + I3 + I4 + Mentor | Confirm exact `q-FedAvg` vs. normalized power variant & fixed `q = 2.0` |
| 6 | Primary `loss_weighted` defaults & `fedavg_lora` base weight | I1 + I4 + Mentor | `uniform` for `fedavg_lora`; `gamma = 1.0`, `w_max = 0.5`, `ema_lambda = 1.0` |
| 7 | Shared compute budget (`rounds`, `local_epochs`, `batch_size`, `max_steps`, `resolution`, `lora_blocks`) | I3 + Mentor | Set after Day 8 50-step VRAM sweep (#18) |
| 8 | Bootstrap method (`percentile` vs. `BCa`) & `B` | I4 | Percentile, `B = 5000`, `bootstrap_seed = 2026` |
| 9 | Fixed 3+ training seed list | I3 + I4 | `[42, 101, 202]` |
| 10 | `E6` (`ffa_lora`) full 3 seeds vs. 1-seed Day 12 control | I3 + I4 + Mentor | Prefer 3 seeds if runtime fits GPU-hour budget |
