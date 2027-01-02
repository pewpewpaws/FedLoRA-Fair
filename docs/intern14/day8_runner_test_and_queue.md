# Day 8 — 1-Command Runner Audit, Experiment Queue & Run-Log Sheet (Intern 14)

- **Author / Role:** Anagha (`@anaghagowri2-dot`) — Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 8 (`2027-01-02`)
- **Runner audited:** `scripts/day8_memory.py` from open **PR #35** (`feat/intern13-day8-memory` @ `e1060fd`)
- **Artifacts prepared:**
  - `experiments/run_log_sheet.csv` — populated **strictly** from the `10` verified immutable smoke-test JSON logs (`2` on `main` + `8` on PR #35; `9 ok`, `1 failed` preserved; `0` main runs in `experiments/runs/` yet).
  - `experiments/experiment_queue.csv` — ordered **23-row Week 2 queue** (`Q01`–`Q23`: `E0`–`E6`, `A1`–`A2`, `V1`) targeting **`zenodo.7013610` `Inst 2–7`** (`v1-frozen-d08`, `159 / 54 / 55` splits per PR #36) with PR #22 parameter names.

> **Honest execution note:** This environment has only the Windows Store `python.exe` stub (no local Python interpreter), so `scripts/day8_memory.py` was **audited statically line-by-line** here — **not** executed locally. Execution evidence cites PR #35's verified Colab/offline checks (`12/12` unit tests OK, `validate_logs.py`: `10` files / `0` warnings, bookings `#32`, `#33`, `#34`).

---

## 1. Line-by-Line Audit of the 1-Command Runner (`scripts/day8_memory.py`, PR #35 @ `e1060fd`)

### Safety & Reproducibility Checks Verified in Code
- **Offline-by-default:** Calling without `--run` prints the planned `(batch, mode, steps)` tuples without touching the GPU or creating any log.
- **Strict slot & cutoff guards (line 67):** Enforces `0 <= elapsed < 900` seconds (15-min booked IST window), `1 <= day <= 12`, and Day 12 cutoff (`slot <= 14:45 IST`, leaving 15 min buffer before the 15:00 hard stop).
- **Clean-checkout & provenance guards (lines 75–81):** Rejects dirty Git trees, writes `booking.txt` (booking ID, IST start, commit SHA), and verifies checkpoint SHA-256 via `hashlib.file_digest`.
- **Per-arm isolation & invariant checks (lines 25–47, 90–111):** Launches `scripts/smoke_test_lora_memcheck.py` in a fresh child process, validates exactly one new JSON log per arm, checks `frozen_unchanged`, `quantized_layers == 48` for `int8`, finite losses, step-1 `lora_B` & step-2 `lora_A+B` updates, identical `initial_adapter_sha256` across arms, `cleanup delta <= 0`, and runs `scripts/validate_logs.py` after **every** arm.
- **Failure preservation:** Keeps failed raw logs and exits immediately before overwriting anything (`d08-smoke-none-s0-20270101-140900.json` verified preserved).

### 4 Real Limitations / Findings to Watch Before Days 9–11
1. **Smoke-only runner (not yet a training runner):** `plan()` hardcodes `blocks=11`, `batch_size ∈ [1, 2]`, `mode ∈ ("fp32", "int8")`, `seed=0`, and `method="smoke"`. A separate training CLI (`scripts/train.py` / `fedavg_lora`, `qffl_lora`, `loss_weighted`, `ffa_lora`) is still needed for `Q02`–`Q22`.
2. **GPU-name lock (`line 33`):** `"T4" in hw["gpu_name"]` fails validation on any non-T4 GPU (e.g., physical 8 GB consumer card, L4, or A100), even if `peak_vram_mb < 8192`.
3. **15-minute window lock (`line 67`):** Appropriate for pre-Day-7 / short smoke slots, but Days 9–11 multi-round runs will exceed 15 minutes and need a dedicated booking-window limit.
4. **Python 3.11+ dependency (`line 79`):** `hashlib.file_digest` works on Colab's Python `3.13.18` but fails on Python `<= 3.10`.

---

## 2. Commands to Run the Offline Check Yourself (Python 3.11+ / Colab)

```bash
# 1. Verify runner offline preview (no GPU, no log written)
python3 scripts/day8_memory.py --suite short
python3 scripts/day8_memory.py --suite e0

# 2. Verify all smoke logs and template pass the validator
python3 scripts/validate_logs.py --check-template
python3 scripts/validate_logs.py --runs-dir experiments/smoke_tests

# 3. Verify main runs folder (currently empty until Day 9 E1)
python3 scripts/validate_logs.py --runs-dir experiments/runs
```

---

## 3. Experiment Queue Summary (`experiments/experiment_queue.csv`)

- **Priority `P0` (14 rows — mandatory core):** `Q01` (`E0`, already logged in PR #35), `Q02`–`Q03` (`E1` central + rerun), `Q04`–`Q05` (`E2` 3-round smoke + Gate 3 fresh-copy rerun), `Q06`–`Q14` (`E3` `fedavg_lora`, `E4` `qffl_lora`, `E5` `loss_weighted` × 3 seeds `[42, 101, 202]`), `Q23` (`V1` Gate 4 regeneration & 5-number trace).
- **Priority `P1` (1 row):** `Q15` (`E6` `ffa_lora` `b_only` confound control, seed `42`).
- **Priority `P2`–`P3` (8 rows — Day 11/12 optional under tight GPU):** `Q16`–`Q17` (`E6` extra seeds), `Q18`–`Q20` (`A1` `gamma ∈ {0.0, 0.5, 2.0}`), `Q21`–`Q22` (`A2` `product` combining).
- **Cut order if GPU time tightens:** `P3` (`Q21`–`Q22`) → `P2` (`Q18`–`Q20`, then `Q16`–`Q17`) → keep `P0` + `Q15` (`E3`–`E5` must stay at `3` seeds each, `≥ 4/6` sites minimum). **Hard stop: Day 12, 15:00.**

---

## 4. Run-Log Sheet Snapshot (`experiments/run_log_sheet.csv`)

- **10 real smoke-test logs recorded** (`d01`, `d03` on `main`; `8` `d08` logs on PR #35 @ `e1060fd`):
  - **9 `ok`**, **1 `failed` preserved** (`d08-smoke-none-s0-20270101-140900`, `bitsandbytes` 4D tensor bug fixed in `a81b64e`).
  - **0 main experiment rows** in `experiments/runs/` yet (begins Day 9 `E1`).
- **Latest `E0` peak VRAM (50 steps, `blocks.11.attn.qkv`, `Tesla T4`):**
  - `bs=1 fp32`: `3,536.54 MiB` (`3,912.0` reserved) · `bs=1 int8`: `3,367.30 MiB` (`3,670.0` reserved)
  - `bs=2 fp32`: `6,697.11 MiB` (`7,376.0` reserved) · `bs=2 int8`: `6,599.86 MiB` (`7,194.0` reserved)
- Every future run appends one row here linked directly to its immutable JSON in `experiments/runs/<run_id>.json`.
