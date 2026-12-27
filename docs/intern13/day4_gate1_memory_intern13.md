# Day 4 · Gate 1 — Can the Planned LoRA Comparison Fit Within 8,192 MB?

- **Author / Role:** Intern 13 (I3) — Model & Federation
- **Date:** Day 4 (`2026-12-27`)
- **Status:** **Proposed scope — Mentor decision pending confirmation** (no Mentor approval or meeting outcome is recorded here)
- **Tracked Flaw Issue:** [Issue #18 — `[FLAW/BUG] Single-block Day 3 LoRA smoke test does not prove full federated training fits in 8192 MB`](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18)
- **Related Issues / Docs:** [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) (split scheme / `n_test = 2`), [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) (`I2CVB` open-data blocker), [`day3_daily_report_intern13.md`](day3_daily_report_intern13.md), [`day2_model_paper_notes.md`](day2_model_paper_notes.md), [`../intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md), [`../intern11/day3_baselines.md`](../intern11/day3_baselines.md), [`../shared/run_log_spec.md`](../shared/run_log_spec.md)

> **Pre-Day-7 compliance:** This Day 4 report is based strictly on existing verified evidence. **No new GPU run, hyperparameter tuning, or test-set evaluation** was executed for this document.

---

## 1. Problem Statement — Flaw in the Proposed Research Plan

We risk treating the passing **Day 3 single-block, single-step LoRA smoke test** as proof that **full federated training** across all planned methods (`fedavg_lora`, `ffa_lora`, `qffl_lora`, `loss_weighted`) will fit within the project's **8,192 MB** GPU memory budget.

That smoke test validates only **one adapter placement** (`image_encoder.blocks.11.attn.qkv`), **one synthetic example** (`batch_size = 1`, `1024 × 1024`), and **one optimizer step** (`rounds = 0`, `local_epochs = 0`). It gives us a verified starting configuration, **not** feasibility proof for multi-block LoRA, consecutive training steps, or sequential multi-client federated rounds.

---

## 2. Supporting Experimental Evidence

Verified directly against [`experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json), [`scripts/smoke_test_lora.py`](../../scripts/smoke_test_lora.py), and [`docs/intern13/day3_daily_report_intern13.md`](day3_daily_report_intern13.md) (with the Day 1 inference-only run [`d01-smoke-none-s0-20261224-183833.json`](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) shown for baseline context):

- **Execution provenance:** Clean checkout of `c15aeff1338c51b8a19728eac0b589d9aa93b9da` (`c15aeff`, `git_dirty: false`), `seed: 0`, `status: "ok"`, `error: null`, `is_test_eval: false`, `sites: ["SYNTHETIC"]`, `split_version: "smoke-only"`.
- **Hardware & cap:** `Tesla T4` (`colab_t4`), `14,912.69 MB` total physical VRAM reported by PyTorch, with an **`8,192 MB` software cap** enforced in `scripts/smoke_test_lora.py` via `torch.cuda.set_per_process_memory_fraction(((LIMIT_MB - 1) * 2**20) / total_bytes)` (run fails if `peak_vram_mb >= 8192` or `duration_sec > 900`).
- **Configuration:** SAM ViT-B (`sam_vit_b_01ec64.pth`, SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`), `1024 × 1024` RGB synthetic input (`[1, 3, 1024, 1024]`), `logits_shape: [1, 1, 256, 256]`, `batch_size: 1`, `fp32`, `AdamW` (`lr = 1e-4`, `weight_decay = 0.0`), 1 step (`max_steps: 1`), rank-4 LoRA (`r = 4`, `lora_alpha = 4`, `lora_dropout = 0.0`) injected **only** into `image_encoder.blocks.11.attn.qkv` (`peft 0.22.0`).

| Observation (Day 3 JSON / Day 1 context) | Verified Value | Interpretation |
| :--- | :--- | :--- |
| Peak allocated VRAM (`peak_vram_mb`) | **`3,537.25 MB`** (`4,654.75 MB` headroom vs. `8,192 MB`) | This single-block, 1-step config stayed well below the target. |
| Peak reserved VRAM (`notes.reserved`) | **`3,894.0 MB`** | Allocator-managed caching pool — **do not add** to allocated VRAM. |
| Day 3 − Day 1 inference-only delta | **`+766.04 MB` allocated / `+790.0 MB` reserved** (vs. `2,771.21 MB` / `3,104.0 MB`) | Reflects backward/optimizer overhead for **only the last ViT-B block**, not full-encoder LoRA. |
| Parameter count (`trainable` / `total`) | **`12,288` / `93,747,760` (`0.0131%`)** | Covers only `lora_A` and `lora_B` in `blocks.11.attn.qkv`. |
| Step-1 gradients & updates | `loss = 0.04692587`, `grad_norm = 0.0146588934` (`lora_A: 0.0`, `lora_B: 0.0146588935`), `frozen_unchanged = true` | Adapter received a finite learning signal; with `B = 0` init and `weight_decay = 0.0`, only `lora_B` updated on step 1. |
| Runtime & federated scope | **`11.916 s`** (`rounds = 0`, `local_epochs = 0`) | Cannot predict wall-clock time for a multi-site federated round; no real MRI, Dice, or fairness scores were measured. |

---

## 3. Technical Explanation

1. **Autograd activation retention scales with the earliest trainable block:** In the Day 3 run, blocks `0–10` of the SAM ViT-B image encoder contain no trainable parameters upstream, so PyTorch autograd did not need to store activations for those 11 blocks (documented in [`day3_daily_report_intern13.md`](day3_daily_report_intern13.md) §6). Injecting LoRA into earlier or all encoder blocks (`0–11`) forces autograd to retain intermediate activations through every block downstream of the earliest adapter, substantially increasing peak VRAM — consistent with published observations cited in [`day2_model_paper_notes.md`](day2_model_paper_notes.md) (PEFT-SAM Table 8 / Appendix A; Gu et al. Table 3).
2. **Step-1 LoRA initialization leaves later-step behavior untested:** Because standard LoRA initializes `B = 0`, `dL/dA = 0` on step 1 (`lora_A` unchanged). Step 2+ (when `lora_A` receives nonzero gradients and updates) and multi-step loops have not been exercised yet.
3. **Client handoffs can accumulate GPU memory across rounds:** In sequential federated simulation on a single GPU, leaving a previous client's optimizer states, gradients, or cached tensors on CUDA can raise the next client's starting memory across handoffs and rounds. Neither failure mode was exercised when `rounds = 0`.
4. **Software cap on a larger GPU is not identical to a physical 8 GB card:** Colab's Tesla T4 has **`14,912.69 MB`** total VRAM. `scripts/smoke_test_lora.py` uses `set_per_process_memory_fraction` to cap per-process allocations near `8,192 MB`, and `reserved` (`3,894.0 MB`) tracks allocator-managed space separately from `peak_vram_mb` (`3,537.25 MB`). Both allocated and reserved VRAM must be logged on every run per [`run_log_spec.md`](../shared/run_log_spec.md).

---

## 4. Impact on Fair Experimental Comparison

Per [`docs/shared/run_log_spec.md`](../shared/run_log_spec.md), [`docs/intern11/day3_baselines.md`](../intern11/day3_baselines.md), and [`docs/intern14/day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md), the three Gate 1 primary comparisons must hold compute budgets (`rounds`, `local_epochs`, `batch_size`, `max_steps`), splits, sites, and seeds (`>= 3`) identical:

| Comparison | Methods Compared | Why Asymmetric Memory Workarounds Break Fairness |
| :--- | :--- | :--- |
| **C1** | `loss_weighted` − `fedavg_lora` | If only one method requires a smaller `batch_size`, fewer steps, AMP, or narrower LoRA placement to avoid OOM, any `ΔwDice` / `ΔaDice` confounds training budget with fairness weighting. |
| **C2** | `loss_weighted` − `qffl_lora` | `qffl_lora` (Li et al., 2020 adaptation) may require extra per-client loss/gradient buffers depending on the implementation chosen (open question in [`day3_baselines.md`](../intern11/day3_baselines.md)). Memory mismatch would invalidate C2. |
| **C3** | `A+B` vs. `B-only` (`ffa_lora`) | `ffa_lora` (Sun et al., ICLR 2024 — **adapter-aggregation control**, *not* a fairness-reweighting objective) freezes `A` and trains/aggregates only `B`, reducing trainable/optimizer tensors vs. `A+B`. Both must fit under the same shared budget or the confound check becomes invalid. |

An out-of-memory failure is a **feasibility result** (logged with `"status": "failed"` and `"error"` per [`run_log_spec.md`](../shared/run_log_spec.md)), **never** a Dice score.

---

## 5. Proposed Mitigation

1. **Start with a single verified shared baseline config:** Keep the Day 3 placement (`image_encoder.blocks.11.attn.qkv`, `r = 4`, `lora_alpha = 4`, `lora_dropout = 0.0`, `fp32`, `batch_size = 1`, `1024 × 1024`) as the initial starting point across `fedavg_lora`, `ffa_lora`, `qffl_lora`, and `loss_weighted`, keeping the `A+B` vs. `B-only` (`ffa_lora`) control explicit.
2. **Run a bounded pre-comparison memory check (in a future booked smoke-test slot):**
   - Execute **consecutive synthetic steps (`>= 2` steps)** so `lora_A` receives nonzero gradients and updates alongside `lora_B`.
   - Simulate a **handoff between two clients**, explicitly releasing client-specific GPU state (optimizer state, gradients, temporary tensors, cache where appropriate) before starting the next client.
   - Log VRAM **before and after handoff**, **peak allocated** (`peak_vram_mb`), **peak reserved**, **runtime** (`duration_sec`), and **any failure** (`status: "failed"`, `error`) as an immutable JSON log in `experiments/smoke_tests/`.
   - Keep every pre-Day-7 run strictly within **`<= 900 s` (15 minutes)**, **`is_test_eval: false`**, **no tuning**, and **no test data** (`docs/shared/run_log_spec.md`).
3. **Require equal-budget clearance before fair comparison:** Every planned method must complete the check below **`8,192 MB` peak allocated** with no persistent memory growth across handoffs. If any method fails, hits the cap, or leaks across handoffs, investigate first and agree with the Mentor on one narrower **shared** configuration (candidate levers to test separately if needed: keeping late-block LoRA, AMP, activation checkpointing, or reduced input resolution — none assumed effective until measured), then re-run the check for all methods under the revised shared config.

> Even a passing multi-step + 2-client synthetic check still leaves **full multi-epoch, multi-site training** to verify on real data after Day 7.

---

## 6. Realistic Experimental Scope

| Scope Dimension | Verified Today (Day 3 Log) | Untested / Pending Verification | Proposed Initial Scope (Pending Mentor) |
| :--- | :--- | :--- | :--- |
| **Adapter placement** | `image_encoder.blocks.11.attn.qkv` only | Earlier encoder blocks (`0–10`), full encoder, decoder LoRA / `UP`+`HYP` | Keep `blocks.11.attn.qkv` first; gate any expansion on a new memory check |
| **LoRA / precision / batch** | `r=4`, `alpha=4`, `dropout=0.0`, `fp32`, `batch_size=1`, `1024×1024` | AMP (`fp16`/`bf16`), gradient checkpointing, reduced input resolution (e.g., `224×224`) | Match Day 3 settings across all methods; confirm target resolution handoff with I2 |
| **Steps & federation** | `1` synthetic step, `0` rounds, `0` epochs (`lora_A` unchanged on step 1) | `>= 2` steps, client handoff cleanup, full federated rounds, `qffl_lora` extra state | Multi-step + 2-client synthetic check before Day 7; full runs only after Day 7 freeze |
| **Methods & controls** | `smoke` only (`aggregation: "none"`) | `fedavg_lora`, `ffa_lora`, `qffl_lora`, `loss_weighted` memory parity | All 4 methods under matched `budget`, `sites`, `split_version`, and `>= 3` seeds (or agreed C3 budget) |
| **Data & governance** | `SYNTHETIC` only (`is_test_eval: false`) | Real MRI Dice, `wDice` / `aDice`, 6th open site (`I2CVB` blocked in [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)), split scheme ([#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13)) | Wait for Mentor decisions on #13 and #17; zero test access before Day 7 |

---

## 7. Decision Required from Mentor *(Pending — Not Yet Confirmed)*

1. **Primary placement decision (core Day 4 I3 question):** Should we keep LoRA in the final encoder block (`image_encoder.blocks.11.attn.qkv`) for the first comparison and require a new logged memory check before expanding to earlier blocks?
2. **Alignment with open Gate 1 dependencies (before Day 7 freeze):**
   - Confirm target **input resolution & normalization** so I2 can proceed with `src/data/` (Day 9 handoff on [`task_board.md`](../shared/task_board.md)).
   - Confirm **C3 (`ffa_lora`)** seed budget (all `>= 3` seeds vs. smaller Day 12 control, matching open question #4 in [`day4_gate1_decision_criteria.md`](../intern14/day4_gate1_decision_criteria.md)).
   - Confirm exact **`fedavg_lora` / `ffa_lora` / `qffl_lora`** formulation details flagged in [`day3_baselines.md`](../intern11/day3_baselines.md).

---

## 8. Handoff & Status Note

- **Done:** Identified and logged the Gate 1 memory-feasibility flaw in [Issue #18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) and verified all claims against the Day 3 JSON log, Day 3 report, `scripts/smoke_test_lora.py`, `day4_gate1_decision_criteria.md`, `day3_baselines.md`, and `run_log_spec.md`.
- **Next step:** Record the Mentor's Gate 1 decision and any revised shared configuration **before the Day 7 freeze** (after Day 7, changes require Mentor approval via `.github/ISSUE_TEMPLATE/plan_change.md`).
- **Not performed:** No new GPU runs, no experiment-log edits, no tuning, no test-set evaluation, no teammates' files modified, and no Day 5 work started.
