# Day 8 Daily Report — Intern 13 (Model & Federation)

- **Date:** Day 8 (2027-01-01 to 2027-01-02 IST)
- **Author / Role:** Intern 13 (I3) — Model & Federation
- **Repository:** `pewpewpaws/FedLoRA-Fair`
- **Branch:** `feat/intern13-day8-memory` (branched from unmerged PR #28 `fix/issues-13-17-18-prep` at `2fad39b4ddce30055f56085f6bfcec36eef4112e`)
- **Tested Implementation Commits (provenance preserved):**
  - `3b675e87c89868861089862401eb23e84136c12b` (`3b675e8`) — tested in GPU booking **#32**
  - `a81b64e3922e8c5c29482e93e37cef0f3f031720` (`a81b64e`) — tested in GPU bookings **#33** and **#34**
- **Related Issues & PRs:**
  - Issue [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) — OPEN (memory feasibility risk; not closed by this report)
  - GPU bookings: [#32](https://github.com/pewpewpaws/FedLoRA-Fair/issues/32), [#33](https://github.com/pewpewpaws/FedLoRA-Fair/issues/33), [#34](https://github.com/pewpewpaws/FedLoRA-Fair/issues/34) — all OPEN
  - Upstream dependency: PR [#28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) — **OPEN / BLOCKED** (`main` remains at `d51b65e`)
  - Other open I3 PRs (left untouched): PR [#30](https://github.com/pewpewpaws/FedLoRA-Fair/pull/30) (Day 6), PR [#31](https://github.com/pewpewpaws/FedLoRA-Fair/pull/31) (Day 7)
- **Scope:** Synthetic SAM ViT-B + LoRA (`blocks.11.attn.qkv`) FP32 vs. INT8 memory, cleanup, gradient, and step-timing diagnostics on Google Colab Tesla T4 under an `8,192 MiB` software cap. **No real MRI data, no test-set evaluation, no hyperparameter tuning, no full federated training claim, and no Day 9 work.**

---

## 1. Deliverables & Immutable Run-Log Inventory

| Artifact | Path | Status |
| :--- | :--- | :--- |
| One-command runner | [`scripts/day8_memory.py`](../../scripts/day8_memory.py) | Committed (`3b675e8`) |
| Memcheck + INT8 4D fix | [`scripts/smoke_test_lora_memcheck.py`](../../scripts/smoke_test_lora_memcheck.py) | Committed (`3b675e8`, fixed `a81b64e`) |
| CPU regression tests | [`tests/test_day8_batch.py`](../../tests/test_day8_batch.py) | Committed (`3b675e8`, expanded `a81b64e`) |
| Day 8 technical note | [`docs/intern13/day8_memory_intern13.md`](day8_memory_intern13.md) | Updated with all 8 measured logs |
| Day 8 daily report | [`docs/intern13/day8_daily_report_intern13.md`](day8_daily_report_intern13.md) | This document |
| Day 1 & Day 3 logs | [`d01-…-183833.json`](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json), [`d03-…-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json) | Preserved untouched |
| Day 8 genuine logs (8 files) | [`experiments/smoke_tests/`](../../experiments/smoke_tests/) | Copied byte-for-byte from evidence ZIPs |

### Immutable Log SHA-256 Verification

Source archives (kept outside Git): `short-evidence.zip` (`#32`, SHA-256 `39be607383eb1d0debf074ea62c020d774502960d9a71c7da6ebe667d250b6b4`), `short-evidence (1).zip` (`#33`, SHA-256 `87e994499ea5cfa2f2d573d5b82a984b105b242eb4b5479843a86d51ff828bc0`), `e0-evidence.zip` (`#34`, SHA-256 `e676534ebb85df85357da44cf100b6e6e9e5977e415e0baa3e5cfb90dc908c02`).

| Booking | File | Status | SHA-256 |
| --- | --- | --- | --- |
| `#32` | [`d08-smoke-none-s0-20270101-140825.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-140825.json) | `ok` | `69853a631f1d28d1d2ec613f5156353e3e92e83345a52645786e671623509e2d` |
| `#32` | [`d08-smoke-none-s0-20270101-140900.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-140900.json) | `failed` | `728c9fb33bbb67d3061f651b5b22895f7cbf2bfd0fa1e5ebbd9a2ef130d79abf` |
| `#33` | [`d08-smoke-none-s0-20270101-174143.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-174143.json) | `ok` | `df883fb827d957034e759932dde1f2a62c195887dd1b24e323ab52439601f29b` |
| `#33` | [`d08-smoke-none-s0-20270101-174211.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-174211.json) | `ok` | `6f5d21f41477258a5d7e7cdcf85e20dc3e5ea82652ff3442f0aa7c55b1663400` |
| `#34` | [`d08-smoke-none-s0-20270101-184232.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184232.json) | `ok` | `32a9c6134fe194eaec0ddaf3c3522d16e3a19cf89b27686d92d6e5fb4ee8275f` |
| `#34` | [`d08-smoke-none-s0-20270101-184321.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184321.json) | `ok` | `bfa4918c86cc37c9efc23bd5b417cca98a373f81ee9beac411eea2960c6184c6` |
| `#34` | [`d08-smoke-none-s0-20270101-184351.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184351.json) | `ok` | `754b0acd662f72448c176a246eff0e1dd845a7931488974508548877e7899d97` |
| `#34` | [`d08-smoke-none-s0-20270101-184452.json`](../../experiments/smoke_tests/d08-smoke-none-s0-20270101-184452.json) | `ok` | `ac72789bfa2d5ed2a3222669a1f5b7c36013205803f213ca0c881dafcfedd118` |

---

## 2. Initial INT8 Failure & Compatibility Fix

- **Failure (`#32`, commit `3b675e8`):** The FP32 arm passed (`3536.54 MiB` peak allocated, `3912.0 MiB` reserved, `0.0 MiB` client cleanup delta). The INT8 arm quantized all `48` `nn.Linear` layers in `image_encoder` and injected LoRA (`12,288` trainable parameters, matching `initial_adapter_sha256`), then crashed on step 1 forward pass inside `blocks.0.attn.qkv(x)` (`segment_anything/modeling/image_encoder.py:227`) → `bitsandbytes/nn/modules.py:1189` → `bitsandbytes/backends/cuda/ops.py:104`:
  `RuntimeError: ValueError: Only two or three dimensional matrices are supported for argument A`
  (`peak_vram_mb = 214.35`, `reserved = 262.0`, `duration_sec = 11.965`).
- **Fix (`a81b64e`, retested in `#33` and `#34`):** Added `_make_flattened_linear8bit_class(base_cls)` (cached with `@functools.lru_cache(maxsize=None)`) in `scripts/smoke_test_lora_memcheck.py` and instantiated it inside `_quantize_linear_layers_int8`. Subclassing `bnb.nn.Linear8bitLt` directly preserves PEFT dispatch, parameter names, `state`/`index` attributes, `quantized_layers == 48`, frozen weights, LoRA gradient flow, and FP32 behavior. When `x.ndim > 3` (SAM's 4D `(B, H, W, C)` tensors), `forward` reshapes to `(-1, x.shape[-1])`, calls `super().forward(...)`, and restores `(*leading_shape, out.shape[-1])`.
- **Verification:** CPU regression tests (`Int8FlattenTest` in `tests/test_day8_batch.py`) passed on clean commit `a81b64e` (2D/3D/4D contiguous & non-contiguous, batch sizes `1` and `2`, PEFT parity, 12-block ViT-B 48-layer quantization, 2-step `lora_B`→`lora_A+B` updates). Live T4 verification passed in `#33` (`short`) and `#34` (`e0`).

---

## 3. Measured GPU Results (`#32`, `#33`, `#34`)

All runs: Google Colab `Tesla T4` (`colab_t4`, `14,912.69 MiB` physical VRAM, `8,192 MiB` software cap), `blocks = [11]`, `r = 4`, `alpha = 4`, `dropout = 0.0`, `lr = 1e-4`, `weight_decay = 0.0`, `1,024 × 1,024 × 3` synthetic images, `seed = 0`, `2` sequential clients, `trainable = 12,288 / 93,747,760`, `checkpoint_sha256 = ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`, `initial_adapter_sha256 = 032f691f20054ae91a859b803521e300d45a662f3ab85d7119d88b8c763354e2`, `git_dirty = false`, `is_test_eval = false`.

### Short Suites (`#32` @ `3b675e8` & `#33` @ `a81b64e`, 3 steps/client × 2 = 6 steps/mode)

| Booking | Slot (IST) | Session s | Mode | `q_layers` | Peak Alloc MiB | Reserved MiB | Client 0 Drift MiB | Client 1 Drift MiB | Cleanup Delta MiB | Median Step s | Step Range s | Duration s | Status |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `#32` | `2027-01-01 19:35` | `252.639` | `fp32` | 0 | 3536.54 | 3912.0 | 16.25 | 0.0 | 0.0 | 0.52690 | `0.5267–0.5271` | 35.216 | `ok` |
| `#32` | `2027-01-01 19:35` | `252.639` | `int8` | 48 | 214.35 | 262.0 | — | — | — | — | — | 11.965 | `failed` |
| `#33` | `2027-01-01 23:10` | `145.537` | `fp32` | 0 | 3536.54 | 3912.0 | 16.25 | 0.0 | 0.0 | 0.44900 | `0.4465–0.4515` | 27.281 | `ok` |
| `#33` | `2027-01-01 23:10` | `145.537` | `int8` | 48 | 3367.30 | 3670.0 | 16.25 | 0.0 | 0.0 | 0.35175 | `0.3492–0.3543` | 14.061 | `ok` |

### E0 Benchmark (`#34` @ `a81b64e`, `2027-01-02 00:10 IST`, `343.025 s` total session / `190.020 s` subprocesses)

25 steps per client × 2 clients = **50 optimizer steps per configuration** (4 configurations, **200 optimizer steps total**). Medians computed over `n = 46` post-warmup steps (steps 3–25 of each client).

| Batch | Mode | `q_layers` | Resident Before c0 MiB | Peak Alloc MiB | Headroom vs. 8,192 MiB | Reserved MiB | Client 0 / 1 Drift MiB | Cleanup Delta MiB | Median Step s | Step Range s | Derived img/s | Loss (c0 start→end; c1 start→end) | Duration s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | --- | ---: |
| 1 | `fp32` | 0 | 357.63 | 3536.54 | 4655.46 | 3912.0 | 16.25 / 0.0 | 0.0 | 0.45515 | `0.4461–0.4658` | 2.197 | `0.01693→0.01492`; `0.02133→0.01657` | 49.142 |
| 1 | `int8` | 48 | 116.39 | 3367.30 | 4824.70 | 3670.0 | 16.25 / 0.0 | 0.0 | 0.35860 | `0.3539–0.3704` | 2.789 | `0.01476→0.01381`; `0.01473→0.01498` | 29.500 |
| 2 | `fp32` | 0 | 357.63 | 6697.11 | 1494.89 | 7376.0 | 16.25 / 0.0 | 0.0 | 0.99050 | `0.9535–1.0380` | 2.019 | `0.01863→0.01558`; `0.01819→0.02011` | 61.345 |
| 2 | `int8` | 48 | 116.39 | 6599.86 | 1592.14 | 7194.0 | 16.25 / 0.0 | 0.0 | 0.75915 | `0.7427–0.7847` | 2.635 | `0.01543→0.01401`; `0.01431→0.01590` | 50.033 |

### Key Comparisons
- **INT8 vs. FP32 (`bs=1`):** peak allocated `−169.24 MiB` (`−4.79%`), reserved `−242.0 MiB` (`−6.19%`), resident model before client 0 `−241.24 MiB`, median step `−21.21%` (`1.269×` speedup).
- **INT8 vs. FP32 (`bs=2`):** peak allocated `−97.25 MiB` (`−1.45%`), reserved `−182.0 MiB` (`−2.47%`), resident model before client 0 `−241.24 MiB`, median step `−23.36%` (`1.305×` speedup).
- **Batch scaling (`bs=1 → bs=2`):** `+3160.57 MiB` (`fp32`) and `+3232.56 MiB` (`int8`) peak allocated — activations dominate peak VRAM as batch size grows.
- **Day 3 FP32 comparison:** Day 3 (`d03-…-162511.json`, 1 step) `3537.25 MiB` allocated / `3894.0 MiB` reserved vs. Day 8 `E0` `bs=1` `fp32` `3536.54 MiB` / `3912.0 MiB` (`−0.71 MiB` allocated, `+18.0 MiB` reserved).
- **LoRA & frozen-weight checks (all 7 `ok` runs):** `frozen_unchanged = true`; step 1 updated `lora_B` only (`lora_A` grad norm `0.0`); step 2 updated both `lora_A` and `lora_B` with finite nonzero gradients on both clients. All losses were finite.
- **Cleanup checks (all 7 `ok` runs):** Client 0 had a constant one-time `+16.25 MiB` allocation (`357.63→373.88 MiB` `fp32`, `116.39→132.64 MiB` `int8`). Client 1 drift was `0.0 MiB`, and client 1 − client 0 cleanup delta was `0.0 MiB` in every successful run.

---

## 4. Environment Versions & Dependency Conflicts

`environment.txt` and `pip-check.txt` were **byte-identical** across all 3 Colab sessions (`#32`, `#33`, `#34`):

| Package | Colab Version |
| --- | --- |
| `python` | `3.13.18` |
| `CUDA` | `13.0` |
| `torch` / `torchvision` | `2.14.1+cu130` / `0.29.1+cu130` |
| `segment_anything` | `1.0` |
| `peft` | `0.22.0` |
| `bitsandbytes` | `0.51.0` (`--no-deps`) |
| `accelerate` / `transformers` | `1.16.0` / `5.27.1` |
| `safetensors` / `huggingface_hub` | `0.8.0` / `2.8.0` |
| `numpy` / `pillow` / `PyYAML` | `2.5.5` / `13.0.0` / `6.0.5` |
| `fsspec` / `torchao` | `2026.9.0` / `0.10.0` |

**`pip check` conflicts (4 preinstalled Colab mismatches, identical to Days 1 and 3):**
```text
ipython 7.34.0 requires jedi, which is not installed.
numba 0.64.0 has requirement numpy<2.5,>=1.22, but you have numpy 2.5.5.
datasets 5.0.1 has requirement fsspec[http]<=2026.6.0,>=2023.1.0, but you have fsspec 2026.9.0.
datasets 5.0.1 has requirement huggingface-hub<2.0,>=0.25.0, but you have huggingface-hub 2.8.0.
```

**Runtime warnings (non-fatal):**
- `peft/import_utils.py:195`: `torchao 0.10.0` disabled (requires `> 0.16.0`).
- `bitsandbytes`: `MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization`.

---

## 5. Offline Verification Summary

Run in the isolated working copy using the project CPU venv (`Python 3.13.14`, `torch 2.16.0+cpu`, `peft 0.22.0`, `segment-anything 1.0`):
- `scripts/day8_memory.py --suite short` & `--suite e0` (offline plan previews): pass (exit `0`).
- `python -m unittest discover -s tests -v`: pass (`12/12` OK).
- `python scripts/validate_logs.py --runs-dir experiments/smoke_tests`: pass (`10` files: Day 1, Day 3, and all 8 Day 8 logs; `0` errors, `0` warnings).
- `python scripts/validate_logs.py --check-template`: pass (`1` file, `0` errors, `0` warnings).
- Markdown relative links and `git diff --check 2fad39b..HEAD`: see PR/report verification output.

---

## 6. Limitations, PR #28 Blocker & Week 2 Secretary Handover

### Limitations (no unproven claims)
1. **Does not prove full federated training feasibility:** Synthetic inputs only, single late block (`blocks.11.attn.qkv`), `rounds = 0`, `local_epochs = 0`, single seed (`0`), no real MRI data loader, no validation/test Dice evaluation, and no server aggregation.
2. **Multi-block LoRA remains untested:** Opening earlier ViT-B blocks (`0–10`) retains backward activations through those blocks and will raise VRAM significantly; `batch_size = 2` only has `1494.89 MiB` (`fp32`) / `1592.14 MiB` (`int8`) headroom under `8,192 MiB`.
3. **Timing excludes end-to-end overhead:** Step medians exclude image generation, checkpoint loading, validation, and FL communication/aggregation.
4. **Unpinned `bitsandbytes`:** `0.51.0` was installed via `--no-deps` and should be pinned if INT8 is carried forward.
5. **FP32→FP16 casting under INT8:** Speedup and slight loss differences vs. FP32 reflect `bitsandbytes`' internal FP16 cast; real segmentation quality must be evaluated on validation MRI before choosing precision.

### PR #28 Publishing Dependency
- [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) (`fix/issues-13-17-18-prep`, `2fad39b`, authored by `pewpewpaws`) is still **OPEN / BLOCKED** with 0 reviews while `main` remains at `d51b65e`.
- Because `feat/intern13-day8-memory` (`3b675e8` → `a81b64e`) directly depends on PR #28's `scripts/smoke_test_lora_memcheck.py` and `tests/test_issues_13_17_18.py`, opening a PR directly against `main` right now would include PR #28's 7 files (`data/README.md`, `data/metadata/site_manifest*.csv`, `docs/shared/task_board.md`, `scripts/create_splits.py`, `scripts/smoke_test_lora_memcheck.py`, `tests/test_issues_13_17_18.py`).
- **Action held pending team/PR #28 resolution:** Local commits and evidence are complete and verified. Publish once PR #28 merges (rebased/carried cleanly with provenance preserved), or if the team explicitly requests a stacked PR targeting `fix/issues-13-17-18-prep`.

### Week 2 Secretary Handover (Draft — Unconfirmed)
Per [`docs/shared/task_board.md`](../shared/task_board.md), Intern 12 (Week 1 Secretary) hands over to Intern 13 in Week 2. **No meeting decisions, approvals, or handover confirmation are assumed here.** Confirm with I2 before updating `docs/shared/task_board.md`:
- Live status and merge order of open PRs (`#28`, `#29`, `#30`, `#31`) and open issues (`#18`, `#32`, `#33`, `#34`).
- Completion status of Day 8 `Inst 2–7` 589-volume duplicate/header audit and frozen split tag (`v1-frozen-d08`).
- Agreed resolution/normalization handoff to I2 for `src/data/` and whether Day 8 synthetic `E0` satisfies the next gate or requires a multi-block follow-up.
- No Day 9 tasks started.
