# Day 4 (Gate 1) — Decision Criteria: Support, No Effect, or Harm

- **Author:** Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 4 (Gate 1 draft, prepared `2026-12-26`)
- **Status:** Proposed for **Day 4 Gate 1 Mentor Review** — **not frozen** until **Day 7 (Gate 2)**
- **Related docs:** [`day3_metric_definitions.md`](day3_metric_definitions.md), [`day2_eval_paper_notes.md`](day2_eval_paper_notes.md), [`../intern11/day3_baselines.md`](../intern11/day3_baselines.md), [`../shared/run_log_spec.md`](../shared/run_log_spec.md)

> **Pre-Day-7 rule:** This document defines decision rules **before** seeing any test results. No test data was touched and no GPU run was executed. Any change after the **Day 7 (Gate 2)** freeze requires Mentor approval and must be reported in the paper.

---

## 1. The Falsifiable Hypothesis

Under equal compute budgets (`rounds`, `local_epochs`, `batch_size`, `max_steps`), identical patient-level splits, the same sites, and at least **3 random seeds** per method:

> Up-weighting higher validation-loss hospital sites during LoRA aggregation (`loss_weighted`) improves **worst-site Dice (`wDice`)** by at least `m_w` **without** lowering **equal-weight average Dice (`aDice`)** by more than `m_a`, compared to **both** `fedavg_lora` and `qffl_lora`, and this gain is **not** explained purely by LoRA `B-only` aggregation math (`ffa_lora`).

This hypothesis **can fail** in three clear ways:
1. It fails to beat `fedavg_lora` or `qffl_lora` on `wDice` (or error bars are too wide to separate signal from noise).
2. It lowers `aDice` (or `wDice`) beyond the allowed margin.
3. The `ffa_lora` (`B-only`, no fairness weighting) control gets the same `wDice` gain, showing the cause is aggregation math rather than fairness weighting.

---

## 2. Primary Comparisons & Metrics

All three comparisons run on the same frozen splits, sites (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK`; fallback floor `>= 4/6` sites), and matched seeds (`>= 3` seeds):

| ID | Comparison | Question It Answers |
| :--- | :--- | :--- |
| **C1** | `loss_weighted` − `fedavg_lora` | Does validation-loss weighting beat plain averaging? |
| **C2** | `loss_weighted` − `qffl_lora` | Does validation-loss weighting beat `q-FFL`-style fairness weighting? |
| **C3** | `A+B` vs. `B-only` (`ffa_lora`) | **Confound control:** Did any gain come from fixing LoRA averaging math instead of fairness weighting? |

For each comparison, compute **direct paired patient-level bootstrap 95% confidence intervals** (never compare separate bars by checking CI overlap):

- $\Delta \text{wDice} = \text{wDice}(\text{method}) - \text{wDice}(\text{baseline})$
- $\Delta \text{aDice} = \text{aDice}(\text{method}) - \text{aDice}(\text{baseline})$

*(Secondary metrics — `Std`, `Gap`, `w2Dice`, per-site `Dice_k` with `n_test`, individual seed scores, and `peak_vram_mb` — are always reported alongside, but do **not** override the primary decision.)*

---

## 3. Why Wide Error Bars Are Expected (Small Test Sets)

From `data/metadata/site_manifest.csv`, the 6 sites have **116 total cases**:

| Site | Expected Total Cases |
| :--- | ---: |
| `RUNMC` | 30 |
| `BMC` | 30 |
| `I2CVB` | 19 |
| `UCL` | 13 |
| `BIDMC` | 12 |
| `HK` | 12 |

After train/validation/test splitting, the smallest sites (`BIDMC`, `HK`, `UCL`) will have only a handful of test patients each. Paired 95% bootstrap confidence intervals will be **very wide**.

Because of this, **"no effect / inconclusive"** is a completely valid, honest result — **not** a failed project. We will never hide wide intervals or treat small point-estimate differences as proof.

---

## 4. Proposed Practical Margins *(for Gate 1 Mentor Sign-Off)*

| Margin | Proposed Value | Meaning |
| :--- | :--- | :--- |
| **`m_w`** | **`+0.03`** (+3.0 Dice points) | Minimum meaningful improvement in `wDice`. Small enough to be realistic for prostate MRI, large enough to avoid chasing rounding noise. |
| **`m_a`** | **`0.02`** (−2.0 Dice points) | Maximum acceptable drop in `aDice` (non-inferiority guard so fairness gains do not collapse average quality). |

*(These values are **proposals** for the 45-minute Gate 1 Mentor meeting. Any adjustments must be made before the **Day 7 freeze**, never after viewing test results.)*

---

## 5. Gate 1 Decision Table: Support, No Effect, or Harm

Apply this table using the paired patient-level bootstrap **95% CIs** for $\Delta \text{wDice}$ and $\Delta \text{aDice}$ across **C1** and **C2**, plus the **C3** control check.

Let `[L_w, U_w]` be the 95% CI for `ΔwDice` and `[L_a, U_a]` be the 95% CI for `ΔaDice`.

| Outcome | Exact Rule | What We Will Report |
| :--- | :--- | :--- |
| **Support** | For **both C1 and C2**: `L_w > +m_w` **AND** `L_a >= -m_a`, **AND** **C3** does **not** explain the gain purely via `B-only` aggregation math. | Evidence supports the hypothesis under this budget and split. Still report exact `n_test`, all seeds, and any `wDice` minimum-bias caveat. |
| **Harm** | For **C1 or C2**: `U_a < -m_a` **OR** `U_w < -m_w`. | Evidence shows loss weighting hurts average Dice (beyond `-m_a`) or worst-site Dice (beyond `-m_w`) relative to that baseline. |
| **No effect / Inconclusive** | All other cases — for example: CIs include `0`; point estimate is positive (`>= +m_w`) but `L_w <= +m_w` due to small-sample noise; or **C1** passes while **C2** does not. | Report honestly as **no reliable effect / inconclusive**. If point estimates favor `loss_weighted` while CIs cross `0`, label it *"suggestive trend, inconclusive due to small test sets"* — never call it confirmed support. |

### Confound Rule (**C3** — `A+B` vs. `B-only` / `ffa_lora`)

- If **`loss_weighted` beats `fedavg_lora` (`A+B`)** on `wDice`, **check `ffa_lora` (`B-only`, no fairness weighting)**.
- If `ffa_lora` achieves a comparable `wDice` gain over `fedavg_lora` (i.e., `loss_weighted - ffa_lora` 95% CI for `ΔwDice` spans `0` and falls inside `±m_w`), do **not** claim the gain came from fairness weighting. Report that **LoRA aggregation math explains the observed change**.

---

## 6. Rules That Prevent Cherry-Picking

1. **One primary method config:** Freeze the primary `loss_weighted` strength parameter (and `q` for `qffl_lora`) on **Day 7**. Do **not** pick the best hyperparameter on test data; label any Day 12 weight-strength sweep strictly as an **ablation**.
2. **All seeds included:** Aggregate all `>= 3` seeds (report **mean ± SD** plus every single seed score). Never drop a bad seed.
3. **Failed runs stay logged:** Keep every failed run in `experiments/runs/` with `"status": "failed"` and `"error"`.
4. **Outliers stay included:** Never drop low-Dice patients silently; inspect them visually on Day 12 with I2 and I3.
5. **Equal budgets & hard cutoff:** Same `rounds`, `local_epochs`, `batch_size`, `max_steps`, and `split_version` across C1, C2, and C3. **No new GPU runs after Day 12, 15:00.**
6. **Direct traceability (Gate 4):** Every number in the decision table must trace directly to a validated JSON log in `experiments/runs/`.

---

## 7. Questions to Resolve in the Day 4 Gate 1 Mentor Meeting

1. Are the proposed margins **`m_w = +0.03`** and **`m_a = 0.02`** appropriate, or should they be adjusted before Day 7?
2. Should **primary `Dice`** be **3D patient volume** (recommended so slices are not treated as independent) or **2D slice** (matching `FL-MedSegBench`'s `Fed-Prostate`)?
3. Should **`w2Dice`** (mean of the 2 worst sites) be reported as a required secondary metric to reduce single-site minimum noise on `BIDMC` and `HK`?
4. Under our 8 GB GPU budget, can **C3 (`ffa_lora`)** run on all **3+ seeds** or as a smaller Day 12 control?
5. If **C1** passes (`loss_weighted > fedavg_lora`) but **C2** does not (`loss_weighted ≈ qffl_lora`), confirm that the correct label is **No effect vs. existing fairness baseline** (narrowing any claim to matching `q-FFL` with simpler weighting).
