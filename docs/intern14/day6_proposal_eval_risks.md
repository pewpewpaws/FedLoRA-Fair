# Day 6 — Proposal Draft v1: Metrics, Experiment Plan, GPU-Hour Estimate, Limitations & Risk List (Intern 14)

- **Author / Role:** Anagha (`@anaghagowri2-dot`) — Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 6 (`2026-12-29`)
- **Status:** **Proposal draft v1 (pre-freeze)** — ready for peer review and **Day 7 (Gate 2)** plan freeze
- **Companion Day 5 plan:** [`day5_analysis_plan_v1.md`](day5_analysis_plan_v1.md)
- **Related docs:** [`day3_metric_definitions.md`](day3_metric_definitions.md), [`day4_gate1_decision_criteria.md`](day4_gate1_decision_criteria.md), [`../intern11/day3_baselines.md`](../intern11/day3_baselines.md), [`../intern13/day3_daily_report_intern13.md`](../intern13/day3_daily_report_intern13.md), [`../shared/run_log_spec.md`](../shared/run_log_spec.md)
- **Related open PRs & issues:** PR [#19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19) (I3 VRAM risk), PR [#20](https://github.com/pewpewpaws/FedLoRA-Fair/pull/20) (I2 split guards), PR [#21](https://github.com/pewpewpaws/FedLoRA-Fair/pull/21) (I1 Gate 1 gap), PR [#22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) (I1 weighting note), PR [#23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23) (I2 `zenodo.7013610` split plan), Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)

> **Honesty & pre-Day-7 notice:** No real MRI training, hyperparameter tuning, or test-set evaluation has been executed. Every hardware figure below cites real smoke-test JSON logs (`d01-smoke-none-s0-20261224-183833.json`, `d03-smoke-none-s0-20261226-162511.json`). **Real step throughput has not been measured yet** — GPU-hour figures in Section 3 are planning formulas to replace with measured Day 8 timings before finalizing GPU bookings.

---

## 1. Metrics Section *(Proposal Draft v1)*

All experiments are evaluated using **binary whole-gland prostate Dice** with no hidden smoothing (`Dice(P, G) = 2|P ∩ G| / (|P| + |G|)`). Empty-mask edge cases: both empty → `1.0`; exactly one empty → `0.0` (counts logged in `notes`).

- **Primary evaluation unit (proposed):** **3D patient volume** (reconstruct all slices per patient before computing Dice) so adjacent slices from one patient are never treated as independent samples. *(Pending Day 7 confirmation vs. adding an auxiliary 2D-slice column for `FL-MedSegBench` comparison.)*
- **Primary metrics (drive the formal decision):**
  - **Per-site Dice (`Dice_k`):** Mean patient-level Dice at hospital `k`, always reported alongside **`n_test,k`**.
  - **Equal-weight average Dice (`aDice`):** `(1/K) Σ Dice_k` so larger sites do not hide poor performance at smaller sites.
  - **Worst-site Dice (`wDice`):** `min_k Dice_k`, targeting worst-hospital fairness directly.
- **Secondary metrics (reported separately, do not override primary rules):** cross-site sample SD (`Std`), best–worst spread (`Gap`), mean of the 2 worst sites (`w2Dice`), optional **`HD95` (mm)** *(included only if voxel spacing is verified for all included sites)*, and hardware metrics (`peak_vram_mb`, `duration_sec`, `gpu_name`).
- **Uncertainty & comparison rules:**
  - `S >= 3` matched training seeds (proposed `[42, 101, 202]`), reporting **mean ± SD** plus every individual seed score.
  - **Patient-level non-parametric 95% bootstrap CIs** (`B = 5000`, `bootstrap_seed = 2026`, percentile or BCa if near `1.0`).
  - **Direct paired bootstrap 95% CIs** for `ΔwDice` and `ΔaDice` (never compare methods by eyeballing overlapping error bars).
  - Pre-specified proposed margins (for Day 7 freeze): **`m_w = +0.03`** (minimum `wDice` gain) and **`m_a = 0.02`** (maximum `aDice` drop), applied across **Support / No effect (Inconclusive) / Harm** plus the **C3** `A+B` vs. `B-only` (`ffa_lora`) confound rule (see [`day5_analysis_plan_v1.md`](day5_analysis_plan_v1.md) §4).

---

## 2. Experiment Plan Section *(Proposal Draft v1)*

All experiments share identical patient-level splits (`split_version: "v1-frozen-d08"`), site sets, seeds, and compute budgets (`rounds`, `local_epochs`, `batch_size`, `max_steps`, `resolution`, `lora_blocks`). Every run (including failures) writes one immutable JSON file in `experiments/runs/<run_id>.json` validated by `python3 scripts/validate_logs.py`.

| Phase | Day | Exp IDs | Summary | Gate / Stop Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Memory & runner prep** | D8 | `E0` | 50-step SAM ViT-B + LoRA sweep across batch sizes / block ranges + 2-client handoff cleanup (#18) | Must stay `< 8,192 MB` peak allocated; replaces unmeasured GPU-hour estimates |
| **Central baseline** | D9 | `E1` | Pooled centralized SAM + LoRA (`seed 42`) + exact rerun match check | Confirms deterministic pipeline |
| **Federated smoke & Gate 3** | D10 | `E2` | 3-round `fedavg_lora` across all included sites + fresh-copy rerun of `E1` | **Gate 3:** fresh-copy reproducibility check |
| **Primary equal-budget runs** | D11 | `E3`–`E6` | `fedavg_lora` (C1), `qffl_lora` (C2), `loss_weighted` (ours), `ffa_lora` (C3 `B-only` control) — **3 matched seeds each** | Single frozen primary config per method (`gamma = 1.0`, `w_max = 0.5`, `ema_lambda = 1.0`, `q = 2.0` proposed in PR #22) |
| **Ablations & error overlays** | D12 | `A1`–`A2` | Weight-strength sweep (`gamma ∈ {0.0, 0.5, 1.0, 2.0}`), combining control (`product` vs. `ab`, `b_only`), worst-site failure overlays | **Hard stop: no new GPU runs after Day 12, 15:00** |
| **Regeneration & trace** | D13 | `V1` | Second teammate regenerates all tables/figures from saved JSON logs; 5-number trace with Mentor | **Gate 4 (14:30–16:00)** |

- **Minimum viable floor (if time or GPU forces a cut):** `E3` (`fedavg_lora`), `E4` (`qffl_lora`), and `E5` (`loss_weighted`) on **`>= 4 / 6` sites**, **`3` seeds each**, with worst-site Dice 95% bootstrap CIs.
- **Zero test leakage before Day 7:** All pre-Day-7 runs enforce `is_test_eval: false` and `duration_sec <= 900` (15 min).

---

## 3. GPU-Hour Estimate *(Formula Only — Unmeasured Until Day 8)*

### 3.1 What We Have Actually Measured So Far
Verified from immutable smoke-test JSON logs on **Colab `Tesla T4`** (`14,912.69 MB` total VRAM, `8,192 MB` software cap):
- **Day 1 (`d01-smoke-none-s0-20261224-183833.json`):** `inference_mode()` only — `2,771.21 MB` allocated (`3,104.0 MB` reserved), `16.304 s` total wall-clock.
- **Day 3 (`d03-smoke-none-s0-20261226-162511.json`):** `blocks.11.attn.qkv` LoRA (`r=4`, `fp32`, `batch_size=1`, `1024×1024`, 1 synthetic step) — **`3,537.25 MB`** allocated (`3,894.0 MB` reserved), **`11.916 s`** total wall-clock *(includes Python startup, checkpoint loading, and 1 step — **NOT** steady-state per-step time!)*.

> **Important honesty caveat:** We do **not** yet have a steady-state step time (`t_step`) on real prostate MRI slices, nor a verified multi-round training time. Any GPU-hour number below is a **parametric formula** to fill in immediately after **Day 8's 50-step sweep (`E0`)**.

### 3.2 Bottom-Up GPU-Hour Formula (To Fill on Day 8)

For one federated run with $S_{\text{train}}$ total training slices across all $K$ sites, batch size $B$, local epochs $E_{\text{local}}$, rounds $T$, and measured steady-state seconds/step $t_{\text{step}}$ (plus validation/eval overhead $t_{\text{eval}}$ per run):

$$\text{GPU-hours per FL run} = \frac{T \cdot E_{\text{local}} \cdot \lceil S_{\text{train}} / B \rceil \cdot t_{\text{step}} + t_{\text{eval}}}{3600}$$

| Run Block | Planned Runs | Measured Basis | Formula / Status |
| :--- | :---: | :--- | :--- |
| `E0` (Day 8 memory & throughput sweep) | 1 session | ≤ 15 min target (Colab T4) | **~0.25–0.50 GPU-hr** *(cap for 50-step batch/block sweep; produces real `t_step`)* |
| `E1` (Day 9 central baseline + 1 rerun) | 2 runs | Pending `E0` | `2 × t_central` *(replace on Day 8)* |
| `E2` (Day 10 3-round FL smoke + Gate 3 rerun) | 2 runs | Pending `E0` | `t_3round + t_central` *(replace on Day 8)* |
| `E3`–`E5` (Day 11 primary: 3 methods × 3 seeds) | **9 runs** | Pending `E0` | `9 × GPU-hr/FL-run` *(replace on Day 8)* |
| `E6` (C3 `ffa_lora` `B-only` control × 1–3 seeds) | **1–3 runs** | Pending `E0` | `(1..3) × GPU-hr/FL-run` *(faster if fewer trainable params; measure in `E0`)* |
| `A1`–`A2` (Day 12 ablations before 15:00) | 4–8 runs | Pending `E0` | Book **only remaining buffer** after `E3`–`E6`; cut `A2` before `E3`–`E5` |
| **Overhead buffer (failed runs, restarts, overlays)** | **+25–30%** | Colab disconnect risk | Add on top of `E0`–`A2` subtotal |
| **Action on Day 8** | — | — | Replace formulas with measured `t_step` and submit exact Days 9–12 GPU booking request |

*(If measured total exceeds available Days 9–12 GPU hours, cut in this order: `A2` → extra `A1` points → `E6` from 3 seeds to 1 seed → `E3`–`E5` from 6 sites to ≥ 4 sites. **Never** drop below `3` seeds or `fedavg_lora` + `qffl_lora` + `loss_weighted`.)*

---

## 4. Limitations Section *(Proposal Draft v1)*

1. **Small per-site test sets & wide CIs:** Under the legacy `main` manifest (`116` cases; `12–30`/site), `70/15/15` yields `n_test = 2` on the smallest sites (Issue #13). Even under the proposed `zenodo.7013610` `Inst 2–7` switch (PR #23, `268` cases, `60/20/20`), the smallest sites still have only `4–5` test patients. Paired 95% bootstrap CIs will be wide, making inconclusive findings likely.
2. **Minimum bias on `wDice`:** Taking `min_k Dice_k` over 6 noisy site estimates is biased downward by chance; we mitigate interpretation risk by reporting `w2Dice` and all per-site `Dice_k` values with `n_test,k`, without dropping strict `wDice` as the primary metric.
3. **Single-block LoRA starting point vs. accuracy:** Our only verified `< 8,192 MB` training step places LoRA solely in `image_encoder.blocks.11.attn.qkv` (`12,288` trainable params, `0.0131%`). Late-only adaptation saves memory but may underfit domain shifts across heterogeneous MRI scanners compared to full-encoder LoRA (`PEFT-SAM` / `Gu et al.`).
4. **Conditional boundary metric (`HD95`):** Voxel spacing is verified for `PROMISE12` (`site_manifest.csv`) and flagged as variable in `zenodo.7013610` (PR #23), while legacy `RUNMC`/`BMC`/`I2CVB` remain unverified. `HD95` will be excluded unless spacing is verified for every included site.
5. **Dataset scope & licensing transition:** `I2CVB` is restricted on Zenodo and raw TCIA `RUNMC`/`BMC` downloads contain no segmentation masks (Issue #17 / PR #23). If we switch to `zenodo.7013610` (`Inst 2–7`, `CC BY 4.0`), results apply strictly to those 6 cohorts and may not match `FL-MedSegBench` / `FLAP-SAM` published splits directly.
6. **Hardware scope & precision:** Smoke tests ran on Colab `Tesla T4` with an `8,192 MB` software cap (not a physical 8 GB consumer GPU). Kernel timing and peak reserved pool behavior may differ on other GPUs.
7. **2D slice training vs. 3D anatomy:** Training SAM ViT-B slice-by-slice omits inter-slice 3D context (unlike 3D `nnU-Net` or `FLAP-SAM`'s `N=5` slices); we partially guard evaluation integrity by aggregating predictions to 3D patient volumes.
8. **Single backbone & equal-budget constraint:** Results test SAM ViT-B + LoRA under one fixed compute budget and one frozen hyperparameter choice (`gamma`, `q`). Generalization to other foundation models, ranks, or full hyperparameter tuning is out of scope.
9. **Colab global `pip check` conflicts:** Four preinstalled-package conflicts (`jedi`, `numba`, `datasets`/`fsspec`, `datasets`/`huggingface-hub`) remain on Colab's global environment (logged in Day 3 report §5).

---

## 5. Risk List & Mitigations

| ID | Risk | Likelihood | Impact | Evidence / Issue | Owner | Mitigation & Fallback |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **R1** | **VRAM OOM (`> 8,192 MB`)** when adding earlier LoRA blocks, larger `batch_size`, or sequential clients | High | High | Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18), PR [#19](https://github.com/pewpewpaws/FedLoRA-Fair/pull/19) | I3 | Start from verified `blocks.11.attn.qkv`, `batch_size=1`; run Day 8 50-step + 2-client handoff sweep before scaling. Fallback: keep late-block LoRA, test AMP / gradient checkpointing / lower resolution under one shared config. |
| **R2** | **Restricted license / missing masks (`I2CVB`, raw TCIA)** blocking 6-site open data | High | High | Issue [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17), PR [#23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23) | I2 + Mentor | Confirm Mentor sign-off on PR #23 (`zenodo.7013610` `Inst 2–7`, `CC BY 4.0`). Fallback: `>= 4/6` verified open sites. |
| **R3** | **Small `n_test` → wide CIs / inconclusive Gate 1 outcome** | High | Medium | Issue [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) | I4 + I2 | Move to `zenodo.7013610` + `60/20/20` (`min n_test = 4`); use paired patient-level bootstrap CIs + `w2Dice`; treat inconclusive result as honest, valid science. |
| **R4** | **Patient-level or cross-site data leakage** (slice splitting or Radboud overlap between `PROMISE12` & `Prostate-3T`) | Medium | High | PR [#20](https://github.com/pewpewpaws/FedLoRA-Fair/pull/20), PR [#23](https://github.com/pewpewpaws/FedLoRA-Fair/pull/23) | I2 | Enforce pre-sliced rejection + all-pairs duplicate scan (hash & mid-slice corr) across all 589 volumes before Day 8 split freeze; split strictly by 3D patient ID before slicing. |
| **R5** | **Aggregation-math confound** (gains from fixing `A`/`B` cross-term rather than loss weighting) | Medium | High | `FedEx-LoRA`, `FFA-LoRA`, PR [#22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) | I1 + I4 | Mandatory `C3` control (`ffa_lora`, `b_only`) and Day 9 unit tests verifying `b_only`, `ab`, `product` math + `gamma = 0.0` equivalence. |
| **R6** | **GPU-hour overrun / Day 12 15:00 cutoff slippage** | Medium | High | Unmeasured `t_step` | I3 + I4 | Measure real `t_step` on Day 8; book GPU immediately; enforce cut order (`A2` → extra `A1` → `E6` 1 seed → `>= 4` sites) keeping 3 seeds for `E3`–`E5`. |
| **R7** | **Colab disconnects / lost logs / dirty commits** | Medium | Medium | Day 1/3 Colab runs | I3 + I4 | Save per-round checkpoints outside Git (Drive), log immutable JSON immediately on finish/failure, keep failed runs, enforce `git_dirty: false` for Gate 3/4. |
| **R8** | **Unfair `qffl_lora` vs. `loss_weighted` comparison** (different loss sources / `n_k` vs. uniform `fedavg_lora`) | Medium | Medium | PR [#22](https://github.com/pewpewpaws/FedLoRA-Fair/pull/22) | I1 + I4 | Lock `fedavg_lora` weighting, `qffl_lora` loss source/variant/`q`, and `loss_weighted` `gamma`/`w_max`/`ema_lambda` before Day 7 freeze; match budgets identically. |
| **R9** | **Colab global `pip check` conflicts** breaking scripts that import `datasets` or `numba` | Low | Low | Day 3 report §5 | I3 | Avoid importing unused `datasets`/`numba`; isolate virtualenv if needed on Day 8. |
| **R10** | **Post-Day-7 scope creep or cherry-picking** | Low | High | Operating rules | All + Mentor | Freeze plan on Day 7 Gate 2; require `.github/ISSUE_TEMPLATE/plan_change.md` + Mentor approval for any change and document in paper. |

---

## 6. Cross-Team Draft Review Log *(Day 6 Requirement: ≥ 5 Comments on Another Team's Draft)*

- **Status:** **Pending** — link to another team's Proposal Draft v1 has not been provided yet.
- Once shared, add `>= 5` substantive, honest review comments below (do **not** fabricate placeholder comments):
  - `Target team / draft link:` `<TBD>`
  - `Comment links (1–5+):` `<TBD>`
