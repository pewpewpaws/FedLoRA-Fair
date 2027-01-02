# Day 7 (Gate 2) — Peer-Comment Audit & 5-Minute Update (Intern 14)

- **Author / Role:** Anagha (`@anaghagowri2-dot`) — Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 7 deliverable (verified against live repo on `2027-01-02`)
- **Related docs on `main`:** [`day3_metric_definitions.md`](day3_metric_definitions.md), [`day4_gate1_decision_criteria.md`](day4_gate1_decision_criteria.md), [`day5_analysis_plan_v1.md`](day5_analysis_plan_v1.md), [`day6_proposal_eval_risks.md`](day6_proposal_eval_risks.md), [`../shared/run_log_spec.md`](../shared/run_log_spec.md)
- **Related issues & open PRs:** Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18); open PRs [#28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28), [#29](https://github.com/pewpewpaws/FedLoRA-Fair/pull/29), [#30](https://github.com/pewpewpaws/FedLoRA-Fair/pull/30), [#31](https://github.com/pewpewpaws/FedLoRA-Fair/pull/31), [#35](https://github.com/pewpewpaws/FedLoRA-Fair/pull/35), [#36](https://github.com/pewpewpaws/FedLoRA-Fair/pull/36)

> **Honesty note:** No test-set data was evaluated and no new GPU runs were executed here. All hardware figures below cite verified results logged in open PR #35 (`d08-smoke-none-s0-*.json` on `Tesla T4`).

---

## 1. Morning — Peer-Comment Audit & Sync Fixes

### 1.1 Reviews & Comments on My PRs and Doc
- **PR #3 (I1 Day 1):** `APPROVED` by `@pewpewpaws` — **0 requested changes**.
- **PR #7 (I1 Days 2–3):** `APPROVED` by `@pewpewpaws` — **0 requested changes** (confirmed `FFA-LoRA` correction).
- **PR #21 (I1 Day 4 Gate 1):** `APPROVED` by `@pewpewpaws` — **0 requested changes**.
- **PR #24 (I4 Days 5–6):** `APPROVED` by `@pewpewpaws` — **0 requested changes** (13/13 relative links verified; zero fabricated numbers).
- **Google Doc (`Eval & Experiments` tab):** **0 peer comment threads**.

### 1.2 Cross-Team & Mentor Updates Incorporated Into Evaluation Plan
Four real updates landed in Issues and open PRs after Days 5–6 that update our pre-freeze Evaluation plan:

| Source | Peer / Mentor Update | Required Update to Days 5–6 Eval Plan |
| :--- | :--- | :--- |
| **Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) & [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)** (`@pewpewpaws`, Gate 2 approved `2026-12-30`) | Approved switching from legacy `116`-case manifest → open `CC BY 4.0` **`zenodo.7013610` (`Inst 2–7`, `268` patients, `60/20/20` split)**. | Lock `zenodo.7013610` `Inst 2–7` as the active 6-site benchmark (superseding legacy `RUNMC`/`PROMISE12`/`I2CVB`). |
| **Open PR [#36](https://github.com/pewpewpaws/FedLoRA-Fair/pull/36)** (`@sidhardh752-rgb`) | Exact rounding in `scripts/create_splits.py` produces **`INST4_PMRIDB: 49 / 16 / 17`** (totals **`159 / 54 / 55`**, `min_n_test = 4`), superseding earlier hand-rounded planning counts (`50/16/16`, `160/54/54`). | Use exact **`159 / 54 / 55`** (`INST4: 49/16/17`) counts in all future split and `n_test` tables. |
| **Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)** (Mentor feedback via `@Hiidayath`) & **Open PR [#35](https://github.com/pewpewpaws/FedLoRA-Fair/pull/35)** (`E0` benchmark) | Mentor recommended evaluating **8-bit (INT8) quantization** vs. FP32. Real 50-step `Tesla T4` synthetic timings (`blocks.11.attn.qkv`, `1024×1024`): **`bs=1 fp32`: `3,536.54 MiB`, `0.45515 s/step`**; **`bs=1 int8`: `3,367.30 MiB` (`−4.79%`), `0.35860 s/step` (`1.269×`)**; **`bs=2 fp32`: `6,697.11 MiB`, `0.99050 s/step`**; **`bs=2 int8`: `6,599.86 MiB` (`−1.45%`), `0.75915 s/step` (`1.305×`)**; `0.0 MiB` client cleanup delta. | Replace unmeasured `t_step` placeholders with PR #35's synthetic measurements while clearly noting multi-block LoRA, real MRI loading, and `bitsandbytes` FP16-internal accuracy impact remain untested. |
| **PR #24 link sync** | Earlier I4 drafts listed PRs #21–#26 as "open"; all are now **merged** on `main` (PRs #28–#36 are the active open stack). | Noted here as the current status snapshot (without modifying unrelated teammates' files). |

*(Pending manual item: the Day 6 cross-team review of `≥ 5` comments on **another team's** draft still has no draft link provided — left honestly pending.)*

---

## 2. Afternoon — 5-Minute Gate 2 Update Script

### **0:00 – 0:30 | Status & Pre-Freeze Hygiene**
> "All Evaluation & Experiments docs through Day 6 are merged on `main` (PRs #2, #11, #12, and #24), and every peer review on my PRs passed with zero requested changes. Zero test-set data has been touched, and every logged number traces to immutable JSON files passing `scripts/validate_logs.py`."

### **0:30 – 1:30 | Primary Metrics & Fair Comparison Design**
> "We evaluate exact binary whole-gland prostate Dice — `2|P ∩ G| / (|P| + |G|)` — with no hidden smoothing and explicit empty-mask rules (both empty = `1.0`, one empty = `0.0`). Our proposed primary unit is **3D patient volume** so slices from the same patient are never treated as independent samples.
> Primary metrics are **per-site `Dice_k` (always paired with `n_test,k`)**, **equal-weight average `aDice`**, and **worst-site `wDice`**. Secondary metrics (`Std`, `Gap`, `w2Dice`, conditional `HD95` where voxel spacing is verified, and `peak_vram_mb`) are reported separately and cannot override the primary rule."

### **1:30 – 2:30 | Seeds, Uncertainty & Decision Rules**
> "Every primary method runs on **3 matched seeds (`[42, 101, 202]`)** on one frozen patient-level split (`v1-frozen-d08`, `split_seed = 42`). We never drop bad seeds or low-Dice outliers.
> Because per-site test sets are small, we use **direct paired patient-level 95% bootstrap CIs (`B = 5000`, `bootstrap_seed = 2026`)** — never eyeballing overlapping error bars. Proposed margins are **`m_w = +0.03`** (minimum `wDice` gain) and **`m_a = 0.02`** (maximum `aDice` drop).
> To claim **Support**, `loss_weighted` must beat **both** `fedavg_lora` (**C1**) and `qffl_lora` (**C2**) **and** clear the **`ffa_lora` `B-only` confound control (C3)**. Wide CIs and **'No effect / Inconclusive'** are pre-registered as valid, honest outcomes."

### **2:30 – 4:00 | Updates from Gate 2 / Peer Feedback & Hardware Reality**
> "Three concrete updates from Issues #13, #17, #18 and teammate PRs #35–#36 now tighten our plan:
> 1. **Dataset & splits (Issues #13 & #17, PR #36):** Switching to open `CC BY 4.0` **`zenodo.7013610` (`Inst 2–7`, `268` patients, `60/20/20`)** fixes restricted `I2CVB` and `n_test = 2`. Exact script totals in PR #36 are **`159 / 54 / 55`** (`INST4_PMRIDB: 49 / 16 / 17`, `min_n_test = 4`).
> 2. **Memory & INT8 (Issue #18, PR #35):** Following Mentor feedback, I3 benchmarked FP32 vs. INT8 on `blocks.11.attn.qkv` (`Tesla T4`, 50 synthetic steps/arm). At `bs=1`, INT8 lowered peak VRAM from **`3,536.54 MiB` → `3,367.30 MiB` (`−4.79%`)** and sped up median step time from **`0.455 s` → `0.359 s` (`1.27×`)** with `0.0 MiB` client cleanup drift. Multi-block LoRA and INT8 MRI accuracy remain untested, so `blocks.11` stays our safe starting point.
> 3. **Baseline lock:** Confirm exact `qffl_lora` variant/loss source/`q = 2.0`, `fedavg_lora` (`uniform`), and `loss_weighted` (`gamma = 1.0`, `w_max = 0.50`, `ema_lambda = 1.0`) before freezing."

### **4:00 – 5:00 | Schedule, Minimum Floor & Hard Stop**
> "Our Week 2 sequence is: Day 8 memory/split freeze (`E0`), Day 9 central baseline + rerun (`E1`), Day 10 3-round FL smoke + Gate 3 fresh-copy rerun (`E2`), Day 11 main equal-budget runs (`E3`–`E6`, 3 seeds each), Day 12 ablations & failure overlays with a **hard stop at 15:00**, and Day 13 table regeneration + Gate 4 5-number trace (`V1`).
> If GPU time tightens, we cut `A2` → extra `A1` → `E6` (3 → 1 seed) → `6 → ≥ 4` sites, while **never** dropping below 3 seeds on `E3`–`E5`. Any change after Gate 2 requires a `plan_change.md` issue and Mentor approval."
