# Day 7 (Gate 2) — Frozen Analysis Plan Candidate, GPU Request & 5-Min Update (Intern 14)

- **Author / Role:** Anagha (`@anaghagowri2-dot`) — Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 7 (`2026-12-30`)
- **Status:** **Plan-Freeze Candidate for Gate 2** *(becomes immutable once Mentor signs off; any post-freeze change requires `.github/ISSUE_TEMPLATE/plan_change.md` and disclosure in the paper).*
- **Master 13-section index:** [`../shared/proposal_v1_gate2.md`](../shared/proposal_v1_gate2.md)
- **Base drafts (all merged on `main`):** [`day3_metric_definitions.md`](day3_metric_definitions.md), [`day4_gate1_decision_criteria.md`](day4_gate1_decision_criteria.md), [`day5_analysis_plan_v1.md`](day5_analysis_plan_v1.md), [`day6_proposal_eval_risks.md`](day6_proposal_eval_risks.md)

> **Morning Day 7 status check (peer comments):** Checked all comments/reviews on PR #24 (`pewpewpaws` approved with 13/13 relative links verified, zero requested edits). Checked PR #22 and PR #25 (both approved by `@anaghagowri2-dot` and merged on `main` at `d51b65e`). Noted one minor doc-sync cleanup: PRs #22, #23, #24, #25, and #26 are now **merged** on `main` (earlier drafts listed them as open). No test data touched and no new GPU runs executed.

---

## 1. Frozen Evaluation & Statistical Protocol *(Effective Upon Mentor Sign-Off)*

| Parameter | Frozen Proposed Value | Change Policy Post-Gate 2 |
| :--- | :--- | :--- |
| **Primary evaluation unit** | **3D patient volume** (reconstruct all slices per patient before Dice) | Mentor approval via `plan_change.md` |
| **Exact Dice formula** | `Dice(P, G) = 2|P ∩ G| / (|P| + |G|)` — no hidden smoothing | Immutable |
| **Empty-mask rule** | Both empty → `1.0`; exactly one empty → `0.0` (counts logged in `notes`) | Immutable |
| **Primary metrics** | `per_site_dice[k]` (with `n_test,k`), `aDice = (1/K) Σ Dice_k`, `wDice = min_k Dice_k` | Immutable |
| **Secondary metrics** | `Std`, `Gap`, `w2Dice` (mean of 2 lowest sites), optional `HD95` (only if spacing verified for **all** included sites), `peak_vram_mb`, `duration_sec`, `gpu_name` | Reported separately; cannot override primary rule |
| **Training seeds (`S ≥ 3`)** | **`[42, 101, 202]`** (exact same seeds across `E3`–`E5`; never drop bad seeds) | Immutable once started |
| **Split seed & tag** | **`split_seed = 42`**, **`split_version = "v1-frozen-d08"`** (frozen once on Day 8; zero overlap) | Immutable |
| **Bootstrap CI settings** | Patient-level non-parametric percentile 95% CI, **`B = 5000`**, **`bootstrap_seed = 2026`** | Immutable |
| **Method comparisons** | **Direct paired patient-level bootstrap 95% CIs** for `ΔwDice` & `ΔaDice` (never eyeball overlapping CIs) | Immutable |
| **Primary margins** | **`m_w = +0.03`** (min `wDice` gain), **`m_a = 0.02`** (max `aDice` drop) | Freeze at Gate 2 before seeing test data |
| **Decision comparisons** | **C1:** `loss_weighted − fedavg_lora`; **C2:** `loss_weighted − qffl_lora`; **C3:** `loss_weighted` vs. `ffa_lora` (`b_only` confound control) | Immutable |
| **Primary method defaults** | `fedavg_lora`: `{"scheme": "uniform"}`; `qffl_lora`: `q = 2.0` *(lock variant & loss source at Gate 2)*; `loss_weighted`: `{"scheme": "power", "gamma": 1.0, "eps": 1e-6, "w_max": 0.50, "ema_lambda": 1.0}` | Single primary config; sweeps labeled strictly as Day 12 ablations |
| **Minimum viable floor** | `E3` + `E4` + `E5`, **`≥ 4/6` sites**, **`3` seeds each**, with `wDice` 95% CIs | Only if GPU/time forces a cut |
| **Hard stop & logging** | **No new GPU runs after Day 12, 15:00**; every run (incl. failures) logged as JSON passing `scripts/validate_logs.py`; `git_dirty: false` for Gate 3/4 & paper | Immutable |

---

## 2. Gate 2 Outcome Rules (Pre-Registered Summary)

Using 95% paired bootstrap CIs `[L_w, U_w]` (`ΔwDice`) and `[L_a, U_a]` (`ΔaDice`):
- **Support:** For **both C1 and C2**, `L_w > +m_w` **AND** `L_a ≥ −m_a`, **AND** **C3** does **not** explain the gain purely via `B-only` math.
- **Harm:** For **C1 or C2**, `U_a < −m_a` **OR** `U_w < −m_w`.
- **No effect / Inconclusive:** All other cases (including CIs crossing `0`, `L_w ≤ +m_w`, or **C1** passing while **C2** does not).
- **C3 Confound Flag:** If `loss_weighted` beats `fedavg_lora` on `wDice` **and** `loss_weighted − ffa_lora` 95% CI spans `0` inside `±m_w`, report that LoRA aggregation math explains the observed change.

---

## 3. GPU Booking Request — Days 8 to 13 *(Colab T4, 8,192 MB Software Cap)*

> **Honesty notice:** Real steady-state step time (`t_step`) on prostate MRI slices has **not** been measured yet. The Day 1 (`16.304 s`) and Day 3 (`11.916 s`) logs on `Tesla T4` include Python startup and checkpoint loading (not pure step throughput). **Submit final hour counts right after Day 8 `E0` measures `t_step`.**

| Day | Booking Window | Exp ID(s) | Purpose | Requested Session / Hours | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Day 8** | 1 bounded session | `E0` | 50-step VRAM sweep across batch sizes / block ranges + 2-client handoff cleanup (#18); **measures real `t_step`** | **0.50–1.00 GPU-hr** *(hard cap for Day 8 profiling)* | Ready to book |
| **Day 9** | 1–2 sessions | `E1` | Centralized pooled baseline (`seed 42`) + exact deterministic rerun check | `2 × t_central` *(lock after D8 `E0`)* | Pending D8 `t_step` |
| **Day 10** | 1–2 sessions | `E2` | 3-round `fedavg_lora` smoke across all sites + Gate 3 fresh-copy `E1` rerun | `t_3round + t_central` *(lock after D8 `E0`)* | Pending D8 `t_step` |
| **Day 11** | Primary block | `E3`–`E6` | **9 main runs** (`fedavg_lora`, `qffl_lora`, `loss_weighted` × 3 seeds) + `1–3` `ffa_lora` `B-only` runs | `(10..12) × t_FL_run` *(lock after D8 `E0`)* | Pending D8 `t_step` |
| **Day 12** | **Before 15:00 only** | `A1`–`A2` | Weight-strength sweep (`gamma ∈ {0.0, 0.5, 1.0, 2.0}`), `product` combining control, worst-site overlays | Remaining buffer only *(cut first if tight)* | Pending D8 `t_step` |
| **Day 13** | Morning buffer only | *(rerun missing)* | Only missing **planned** runs from frozen plan (no new experiments); midday table regen + Gate 4 trace | **0.0–1.0 GPU-hr contingency** | Contingency |
| **Buffer** | Across D9–D12 | — | Failed runs, OOM retries, Colab disconnects | **+25–30% overhead** | Standard buffer |

**Cut order if Day 8 `E0` projects an overrun:** `A2` (`product` ablation) → extra `A1` points → `E6` (`3 → 1` seed) → `E3`–`E5` (`6 → ≥ 4` sites). **Never** cut below `3` seeds for `E3`–`E5`.

**Hardware requirement:** `Tesla T4` (or equivalent CUDA GPU) running inside the **`8,192 MB` software cap** (`scripts/smoke_test_lora.py` pattern), recording `gpu_name`, `peak_vram_mb`, `git_commit`, `git_dirty: false`, and `duration_sec` on every run.

---

## 4. Afternoon 5-Minute Gate 2 Update — Talking Points (Intern 14)

*(Structured for ~4–5 minutes total during the afternoon Gate 2 meeting.)*

1. **Status (0:30):** All Evaluation & Experiments docs through Day 6 are merged on `main` (PRs #2, #11, #12, #24); zero test data touched and zero premature GPU tuning done. Today adds the 13-section master index and this freeze candidate.
2. **Primary Evaluation Design (1:00):** Exact binary 3D patient-volume Dice (no smoothing, explicit empty-mask rules). Primary metrics: per-site `Dice_k` with `n_test,k`, equal-weight `aDice`, and `wDice`. Secondary: `Std`, `Gap`, `w2Dice`, conditional `HD95`, and peak VRAM.
3. **Statistical Honesty & Decision Rules (1:00):** Matched seeds `[42, 101, 202]`, direct paired patient-level bootstrap 95% CIs (`B = 5000`), margins `m_w = +0.03` and `m_a = 0.02`. We must beat **both** `fedavg_lora` (**C1**) and `qffl_lora` (**C2**) while passing the **`ffa_lora` `B-only` confound control (C3)**. Wide CIs and `"No effect / Inconclusive"` are pre-registered as valid honest outcomes.
4. **Top 3 Blockers Needing Mentor Sign-Off Today (1:30):**
   - **Data & splits (#13, #17, PR #23):** Approve switching to open `CC BY 4.0` **`zenodo.7013610` (`Inst 2–7`, `268` patients, `60/20/20` split, `min n_test = 4`)** so we don't rely on restricted `I2CVB` or `n_test = 2`.
   - **Baseline lock (PR #22):** Confirm `uniform` `fedavg_lora`, exact `qffl_lora` variant/loss source/`q = 2.0`, and `loss_weighted` (`gamma = 1.0`, `w_max = 0.50`, `ema_lambda = 1.0`).
   - **VRAM & GPU-hour gate (#18, PR #19):** Day 3 measured `3,537.25 MB` on `blocks.11.attn.qkv` (1 step, `11.916 s` incl. startup) — approve booking Day 8 `E0` (0.5–1.0 hr) first to measure real `t_step` and finalize Days 9–12 GPU hours.
5. **Next Steps (0:30):** On Day 8, verify frozen split leakage report (`I2`), measure real `t_step` and peak VRAM (`I3`), build/test the 1-command runner and experiment queue (`I4`), and keep strict **Day 12 15:00** cutoff for Gate 4 traceability on Day 13.

---

## 5. Pending Non-Code Item
- **Day 6/7 cross-team review:** Leaving `≥ 5` review comments on another team's proposal draft remains **pending** until that team's draft link is shared (not fabricated).
