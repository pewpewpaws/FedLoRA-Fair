# Day 8 | Memory check, environment and runner

**Hidayath · I3 (Model & Federation) · Synthetic T4 benchmarks complete (`#32`, `#33`, `#34`); full federated feasibility not yet proven.** Based on [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) at `2fad39b4ddce30055f56085f6bfcec36eef4112e` (still **OPEN** at submission time — see §6). Tested commit provenance preserved: `3b675e87c89868861089862401eb23e84136c12b` (`#32`) and `a81b64e3922e8c5c29482e93e37cef0f3f031720` (`#33`, `#34`). This branch does not merge PR #28, close [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18), or certify a plan change.

## 1. Work completed & provenance

- **One-command runner ([day8_memory.py](../../scripts/day8_memory.py)):** Previews workloads offline by default (`--suite short` / `--suite e0`) with no CUDA calls. In `--run` mode it enforces booking metadata, IST 15-minute slot bounds, Day 12 `14:45 IST` cutoff, clean checkout, new output directory outside Git, SAM ViT-B checkpoint SHA-256 (`ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`), isolated child processes per arm, [validate_logs.py](../../scripts/validate_logs.py) after each arm, stop-on-failure, adapter init fingerprint equality, `lora_B` (step 1) / `lora_A` (step 2) update checks, frozen-weight checks, client-to-client cleanup delta `<= 0`, and peak VRAM `< 8,192 MiB`.
- **Paired SAM decoding & matched init ([smoke_test_lora_memcheck.py](../../scripts/smoke_test_lora_memcheck.py)):** `decode_batch()` keeps the encoder batch intact and calls SAM's mask decoder once per matching image/prompt pair. Both modes reseed `torch.manual_seed(0)` before LoRA injection and hash the initial CPU adapter snapshot (`032f691f20054ae91a859b803521e300d45a662f3ab85d7119d88b8c763354e2` across all 8 runs). Each simulated client uses an isolated `torch.Generator(device="cuda").manual_seed(seed + c_idx)`.
- **Initial INT8 failure (`3b675e8`, `#32`):** Log [d08-smoke-none-s0-20270101-140900.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-140900.json) failed on step 1 forward pass at `blocks.0.attn.qkv(x)` inside `bitsandbytes 0.51.0` (`bitsandbytes/backends/cuda/ops.py:104`) with:
  `ValueError: Only two or three dimensional matrices are supported for argument A`.
  All 48 ViT-B `nn.Linear` layers were quantized and PEFT injected cleanly (`trainable = 12,288`), but SAM passes 4D `(B, H, W, C)` tensors to `qkv`.
- **Shape-safe compatibility fix (`a81b64e`, `#33` & `#34`):** `_make_flattened_linear8bit_class` (cached with `functools.lru_cache`) subclasses `bnb.nn.Linear8bitLt` directly to reshape `x.ndim > 3` inputs to `(-1, x.shape[-1])` before `super().forward(...)` and restore `(*leading_shape, out.shape[-1])` afterward. This preserves PEFT dispatch, parameter names, `quantized_layers == 48`, frozen weights, LoRA gradient flow, and FP32 behavior.
- **CPU regression tests ([test_day8_batch.py](../../tests/test_day8_batch.py) & [test_issues_13_17_18.py](../../tests/test_issues_13_17_18.py)):** Verify paired 2-image decoding, 2D/3D/4D (contiguous & non-contiguous) flattened `Linear8bitLt` parity and gradients at batch sizes `1` and `2`, PEFT LoRA injection parity, 12-block `ImageEncoderViT` 48-layer quantization with 2-step `lora_B`→`lora_A+B` updates, split guards, and failed-log validation.

## 2. Measured Colab T4 Results (All 8 Immutable Logs)

Common config across all 8 runs: Tesla T4 (`colab_t4`, `14,912.69 MiB` physical VRAM, software cap `8,192 MiB`), `blocks = [11]` (`blocks.11.attn.qkv`), `rank = 4`, `alpha = 4`, `lr = 1e-4`, `weight_decay = 0.0`, `1,024 × 1,024 × 3` synthetic inputs, `seed = 0`, `2` sequential clients, `trainable = 12,288 / 93,747,760`, `is_test_eval = false`, `git_dirty = false`. All 8 logs pass `scripts/validate_logs.py` with `0` errors and `0` warnings.

| Booking (IST slot) | Commit | Raw Log | Batch | Mode | Steps (per client × 2) | Peak Alloc MiB | Reserved MiB | Cleanup Delta MiB | Median Step s (post-warmup) | Duration s | Status |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `#32` (`2027-01-01 19:35`) | `3b675e8` | [d08-…-140825.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-140825.json) | 1 | `fp32` | 3 × 2 = 6 | 3536.54 | 3912.0 | 0.0 | 0.5269 | 35.216 | `ok` |
| `#32` (`2027-01-01 19:35`) | `3b675e8` | [d08-…-140900.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-140900.json) | 1 | `int8` | 3 × 2 = 6 (failed step 1) | 214.35 | 262.0 | — | — | 11.965 | `failed` (4D tensor in `bnb 0.51.0`) |
| `#33` (`2027-01-01 23:10`) | `a81b64e` | [d08-…-174143.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-174143.json) | 1 | `fp32` | 3 × 2 = 6 | 3536.54 | 3912.0 | 0.0 | 0.4490 | 27.281 | `ok` |
| `#33` (`2027-01-01 23:10`) | `a81b64e` | [d08-…-174211.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-174211.json) | 1 | `int8` | 3 × 2 = 6 | 3367.30 | 3670.0 | 0.0 | 0.3518 | 14.061 | `ok` |
| `#34` (`2027-01-02 00:10`) | `a81b64e` | [d08-…-184232.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184232.json) | 1 | `fp32` | 25 × 2 = 50 | 3536.54 | 3912.0 | 0.0 | 0.4552 | 49.142 | `ok` |
| `#34` (`2027-01-02 00:10`) | `a81b64e` | [d08-…-184321.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184321.json) | 1 | `int8` | 25 × 2 = 50 | 3367.30 | 3670.0 | 0.0 | 0.3586 | 29.500 | `ok` |
| `#34` (`2027-01-02 00:10`) | `a81b64e` | [d08-…-184351.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184351.json) | 2 | `fp32` | 25 × 2 = 50 | 6697.11 | 7376.0 | 0.0 | 0.9905 | 61.345 | `ok` |
| `#34` (`2027-01-02 00:10`) | `a81b64e` | [d08-…-184452.json](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184452.json) | 2 | `int8` | 25 × 2 = 50 | 6599.86 | 7194.0 | 0.0 | 0.7592 | 50.033 | `ok` |

*Notes:* Full precision medians from the raw logs are `0.45515 s` (`#34` `bs=1` `fp32`), `0.35860 s` (`#34` `bs=1` `int8`), `0.99050 s` (`#34` `bs=2` `fp32`), `0.75915 s` (`#34` `bs=2` `int8`), `0.52690 s` (`#32` `fp32`), and `0.35175 s` (`#33` `int8`). Median excludes each client's first two steps (which include warmup and `before_step` snapshot checks), giving `n = 46` steps per `E0` arm (`n = 2` per short arm). Total `E0` subprocess time across the 4 arms was `190.020 s` (`343.025 s` since slot start including setup/download).

### E0 Comparison (`#34`, 50 optimizer steps per config = 200 total steps)

- **Batch size 1 (`fp32` → `int8`):**
  - Peak allocated: `3536.54 → 3367.30 MiB` (`−169.24 MiB`, `−4.79%`; headroom vs. `8,192 MiB`: `4655.46` / `4824.70 MiB`).
  - Peak reserved: `3912.0 → 3670.0 MiB` (`−242.0 MiB`, `−6.19%`).
  - Resident before client 0: `357.63 → 116.39 MiB` (`−241.24 MiB` weight footprint).
  - Median step (`n = 46`): `0.45515 → 0.35860 s` (`−0.09655 s`, `−21.21%`, `1.269×` speedup; derived `2.197 → 2.789 img/s`).
- **Batch size 2 (`fp32` → `int8`):**
  - Peak allocated: `6697.11 → 6599.86 MiB` (`−97.25 MiB`, `−1.45%`; headroom vs. `8,192 MiB`: `1494.89` / `1592.14 MiB`).
  - Peak reserved: `7376.0 → 7194.0 MiB` (`−182.0 MiB`, `−2.47%`).
  - Median step (`n = 46`): `0.99050 → 0.75915 s` (`−0.23135 s`, `−23.36%`, `1.305×` speedup; derived `2.019 → 2.635 img/s`).
- **Batch scaling (`bs=1 → bs=2`):** `+3160.57 MiB` (`fp32`) and `+3232.56 MiB` (`int8`) peak allocated — confirming activation memory, not weights, dominates peak VRAM on `blocks.11.attn.qkv`.
- **Day 3 baseline parity:** Day 3 ([d03-smoke-none-s0-20261226-162511.json](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json), 1 step `fp32`) measured `3537.25 MiB` allocated / `3894.0 MiB` reserved vs. Day 8 `E0` `bs=1` `fp32` at `3536.54 MiB` / `3912.0 MiB` (`−0.71 MiB` allocated, `+18.0 MiB` reserved).
- **LoRA updates, frozen weights & cleanup (all 7 `ok` runs):** `frozen_unchanged = true`, `initial_adapter_sha256` identical across all 8 logs, step 1 updated `lora_B` only (`lora_A` grad norm `0.0`), step 2 updated both `lora_A` and `lora_B` (nonzero finite grads) for both clients. Client 0 showed a constant one-time `+16.25 MiB` allocation (`357.63 → 373.88 MiB` `fp32`, `116.39 → 132.64 MiB` `int8`), client 1 showed `0.0 MiB` drift, and client-to-client cleanup delta was `0.0 MiB` in all 7 runs.

## 3. Environment & Dependency Conflicts

Identical across all 3 Colab T4 sessions (`#32`, `#33`, `#34`):
- `python 3.13.18`, `CUDA 13.0`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `segment-anything 1.0`, `peft 0.22.0`, `bitsandbytes 0.51.0` (installed with `--no-deps` on top of Colab PyTorch and [requirements-base.txt](../../env/requirements-base.txt)), `accelerate 1.16.0`, `transformers 5.27.1`, `safetensors 0.8.0`, `huggingface_hub 2.8.0`, `numpy 2.5.5`, `pillow 13.0.0`, `PyYAML 6.0.5`, `fsspec 2026.9.0`.
- `pip check` reported the same 4 preinstalled Colab conflicts observed on Days 1 and 3:
  1. `ipython 7.34.0 requires jedi, which is not installed.`
  2. `numba 0.64.0 has requirement numpy<2.5,>=1.22, but you have numpy 2.5.5.`
  3. `datasets 5.0.1 has requirement fsspec[http]<=2026.6.0,>=2023.1.0, but you have fsspec 2026.9.0.`
  4. `datasets 5.0.1 has requirement huggingface-hub<2.0,>=0.25.0, but you have huggingface-hub 2.8.0.`
- Runtime warnings (non-fatal): `peft` disabled `torchao 0.10.0` (requires `> 0.16.0`), and `bitsandbytes` emitted `MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization`.

## 4. Reproduction

Offline preview (no GPU, no log written):

```sh
python scripts/day8_memory.py --suite short
python scripts/day8_memory.py --suite e0
```

Booked T4 session CLI (new output directory outside Git, valid booking metadata):

```sh
python scripts/day8_memory.py --run --suite e0 --day DAY --booking "BOOKING_REF" --start "YYYY-MM-DD HH:MM" --checkpoint /content/sam_vit_b_01ec64.pth --output /content/e0-results
```

Detailed report & SHA-256 table: [day8_daily_report_intern13.md](day8_daily_report_intern13.md).

## 5. Limitations (Do Not Overclaim)

- **Not proof of full federated training feasibility:** Only encoder block `11` (`blocks.11.attn.qkv`) was trainable, with synthetic `1,024²` inputs, `rounds = 0`, `local_epochs = 0`, `seed = 0`, and no real MRI loader, validation pass, Dice evaluation, or server aggregation.
- **Multi-block LoRA untested:** Enabling LoRA on earlier blocks (`0–10`) will retain backward activations across those blocks and could push `batch_size = 2` (currently `1494.89–1592.14 MiB` below `8,192 MiB`) or even `batch_size = 1` over budget.
- **Segmentation accuracy under INT8 untested:** `bitsandbytes` casts FP32 inputs to FP16 internally for `MatMul8bitLt`; synthetic losses are not a substitute for prostate MRI Dice or fairness evaluation.
- **Step time vs. wall time:** Reported medians cover forward/backward/`AdamW.step()` only (excluding synthetic generation, checkpoint load, validation, and FL handoff). Use end-to-end timings when requesting training hours.
- **Unpinned `bitsandbytes`:** Colab installed `bitsandbytes 0.51.0` via `--no-deps`; record/pin it explicitly if INT8 is selected for Week 2 training.

## 6. Secretary Handover Draft & PR #28 Dependency

- **PR #28 dependency:** [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) (`fix/issues-13-17-18-prep`, `2fad39b`, authored by `pewpewpaws`) is still **OPEN / BLOCKED** with 0 reviews at the time of this report. This branch extends `2fad39b` (specifically `scripts/smoke_test_lora_memcheck.py` and `tests/test_issues_13_17_18.py`). Do **not** submit PR #28's files as I3's own changes against `main`; wait for PR #28 to merge (or confirm a stacked base with the team) before publishing.
- **Week 2 secretary handover (unconfirmed draft):** [task_board.md](../shared/task_board.md) notes I2 (Week 1 Secretary) hands over to I3 in Week 2. No edits were made to `docs/shared/task_board.md` and no meeting decisions or handover confirmation are assumed. Pending confirmation with I2: current task owners/statuses, open PR order (`#28`, `#29`, `#30`, `#31`), Day 8 `Inst 2–7` 589-volume audit status, and final resolution/normalization handoff for `src/data/`.
