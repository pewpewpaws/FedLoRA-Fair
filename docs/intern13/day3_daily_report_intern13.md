# Day 3 Daily Report — Intern 13 (Model & Federation)

- **Date:** Day 3 (2026-12-26)
- **Author / Role:** Intern 13 — Model & Federation
- **Repository:** `pewpewpaws/FedLoRA-Fair`
- **Branch:** `feat/intern13-day3-lora-smoke` (branched from `origin/main` at `1bc31cb`)
- **Tested Implementation Commit:** `c15aeff1338c51b8a19728eac0b589d9aa93b9da` (`c15aeff`, `git_dirty: false`)
- **Related PRs:**
  - Day 1 PR [#4](https://github.com/pewpewpaws/FedLoRA-Fair/pull/4) — `MERGED` (`1bc31cb`)
  - Day 2 PR [#6](https://github.com/pewpewpaws/FedLoRA-Fair/pull/6) — `OPEN` (left untouched)
- **Scope:** Single synthetic SAM ViT-B + LoRA training step on Google Colab Tesla T4 GPU under an `8,192 MB` memory cap and `900 s` (15-minute) runtime limit. **No hyperparameter tuning, no real or test dataset access, no model exports, and no Day 4 work.**

---

## 1. Deliverables & Evidence References

| Artifact | Path | Status |
| :--- | :--- | :--- |
| LoRA smoke-test script | [`scripts/smoke_test_lora.py`](../../scripts/smoke_test_lora.py) | Committed (`c15aeff`) |
| Google Colab Day 3 notebook | [`notebooks/colab_day3_lora.ipynb`](../../notebooks/colab_day3_lora.ipynb) | Committed (`c15aeff`) |
| Genuine Colab T4 run log (immutable) | [`experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json) | Verified & committed unchanged |
| Day 3 daily report | [`docs/intern13/day3_daily_report_intern13.md`](day3_daily_report_intern13.md) | This document |
| Day 1 baseline log (unmodified) | [`experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json`](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) | Preserved untouched |
| Colab `pip check` output | `experiments/smoke_tests/day3-pip-check.txt` | Kept **untracked** locally (conflicts transcribed verbatim in §5) |

---

## 2. SAM & LoRA/PEFT Version Verification

Recorded directly from `d03-smoke-none-s0-20261226-162511.json` (`notes.versions` & `notes.cuda`):

| Component | Verified Colab Version | Matches `env/README.md` / Day 1? |
| :--- | :--- | :--- |
| `python` | `3.13.18` | Yes |
| `CUDA` | `13.0` (driver `580.82.07`) | Yes |
| `torch` | `2.14.1+cu130` | Yes |
| `torchvision` | `0.29.1+cu130` | Yes |
| `segment-anything` | `1.0` (`@dca509fe793f601edb92606367a655c15ac00fdf`) | Yes |
| `peft` | `0.22.0` | Yes |
| `transformers` | `5.27.1` | Yes |
| `accelerate` | `1.16.0` | Yes |
| `safetensors` | `0.8.0` | Yes |
| `huggingface-hub` | `2.8.0` | Yes |
| `numpy` | `2.5.5` | Yes |
| `Pillow` | `13.0.0` | Yes |
| `PyYAML` | `6.0.5` | Yes |

Checkpoint verified outside Git (`/content/weights/sam_vit_b_01ec64.pth`):
- SHA-256: `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912` (matches Day 1).
- Loaded safely with `torch.load(..., map_location="cpu", weights_only=True)`.

---

## 3. Implementation Details

- **Source:** Reviewed and integrated `scripts/smoke_test_lora.py` and `notebooks/colab_day3_lora.ipynb` from `FedLoRA-Day3.zip` (bundle workflow matching Day 1, cloned from `D:\Downloads\fedlora-day3.bundle` at clean commit `c15aeff`).
- **Key script compatibility fixes:**
  - Standardized `hardware.gpu_name` default (`"UNKNOWN"`), `platform` auto-detection (`colab_t4`), safe `importlib.metadata` lookups (including pre-worker failures), `total_vram_mb` / `logits_shape` / per-parameter `grad_norms` / `unchanged` logging, `.tmp` progress cleanup, unique immutable log filenames, and `SMOKE_TIMEOUT` clamping.
  - Enforced clean Git checkout (`git_dirty: false`), CUDA requirement, `8,192 MB` per-process allocator cap (`set_per_process_memory_fraction`), and `<= 900 s` pre-Day-7 duration limit.
- **LoRA configuration (single fixed smoke-test config, no tuning):**
  - Method: `peft.inject_adapter_in_model` on `model.image_encoder`
  - Target module: `blocks.11.attn.qkv` (last ViT-B encoder block only)
  - `r = 4`, `lora_alpha = 4`, `lora_dropout = 0.0`, `bias = "none"`
  - Optimizer: `AdamW(lr=1e-4, weight_decay=0.0)`
  - Precision: `fp32`
  - Synthetic input: `[1, 3, 1024, 1024]` RGB tensor with centered bright square (`320:704`), 1 foreground point `[512, 512]`, synthetic binary target mask `[1, 1, 256, 256]` (`80:176`)
  - Loss: `binary_cross_entropy_with_logits`
  - Direct submodule forward pass (`image_encoder` → `prompt_encoder` → `mask_decoder`) because `SamPredictor` disables gradients.

---

## 4. Genuine Colab GPU Execution Results

Source of truth: [`experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json`](../../experiments/smoke_tests/d03-smoke-none-s0-20261226-162511.json)

- **Command:** `/usr/bin/python3 scripts/smoke_test_lora.py --checkpoint /content/weights/sam_vit_b_01ec64.pth`
- **Status / Error:** `status = "ok"`, `error = null`
- **Git / Reproducibility:** `git_commit = "c15aeff1338c51b8a19728eac0b589d9aa93b9da"`, `git_dirty = false`, `seed = 0`, `is_test_eval = false`, `sites = ["SYNTHETIC"]`, `split_version = "smoke-only"`
- **Hardware:** `Tesla T4` (`colab_t4`), `14,912.69 MB` total VRAM reported by PyTorch (`15,360 MiB` in `nvidia-smi`), `vram_limit_mb = 8192`
- **Duration:** `11.916 s` (limit: `900 s`)
- **Log validation:** `scripts/validate_logs.py --runs-dir experiments/smoke_tests` → `OK: validated 2 file(s) with 0 warning(s).`

### LoRA Parameter, Gradient & Update Verification

| Check | Logged Value | Result |
| :--- | :--- | :--- |
| Trainable parameters | `12,288` (`0.0131%` of `93,747,760` total) | Pass |
| Trainable tensor names | `image_encoder.blocks.11.attn.qkv.lora_A.default.weight`, `image_encoder.blocks.11.attn.qkv.lora_B.default.weight` | Pass |
| Output `logits` shape | `[1, 1, 256, 256]` | Pass |
| Synthetic loss (BCE-with-logits) | `0.04692587` (finite) | Pass |
| Total gradient norm | `0.0146588934` (finite, nonzero) | Pass |
| Per-parameter gradient norm (`lora_A`) | `0.0` | Expected on step 1 (`B = 0` init) |
| Per-parameter gradient norm (`lora_B`) | `0.0146588935` | Pass (nonzero) |
| Updated tensors after `AdamW.step()` | `["image_encoder.blocks.11.attn.qkv.lora_B.default.weight"]` | Pass |
| Unchanged trainable tensors | `["image_encoder.blocks.11.attn.qkv.lora_A.default.weight"]` | Expected on step 1 (`grad = 0`, `weight_decay = 0.0`) |
| Frozen base weights (`requires_grad=False`) | `frozen_unchanged = true` (all `grad is None` and `_version` unchanged) | Pass |

*Minor numerical note:* `grad_norm` (`0.0146588934`) and `grad_norms.lora_B` (`0.0146588935`) differ by `1e-10` due to FP32 reduction order (`sqrt(sum(g^2))` vs. `.norm()`).

*Why `lora_A` is unchanged on step 1:* Standard LoRA initializes `B = 0` and `A` randomly, so on the first optimizer step `dL/dA = B^T · dL/dy · x^T = 0` while `dL/dB != 0`. With `weight_decay = 0.0`, only `lora_B` updates on step 1; `lora_A` would begin updating on step 2+.

### GPU Memory Usage (Comparison with Day 1)

| Run | Mode | Peak Allocated VRAM | Peak Reserved VRAM | Target Limit | Headroom vs. 8,192 MB | Duration |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Day 1 (`d01-smoke-none-s0-20261224-183833`) | `inference_mode()` only (no LoRA, no backward) | `2,771.21 MB` | `3,104.0 MB` | `8,192 MB` | `5,420.79 MB` | `16.304 s` |
| Day 3 (`d03-smoke-none-s0-20261226-162511`) | `blocks.11.attn.qkv` LoRA, 1 synthetic `fp32` AdamW step | `3,537.25 MB` | `3,894.0 MB` | `8,192 MB` | `4,654.75 MB` | `11.916 s` |
| **Delta (Day 3 − Day 1)** | | **`+766.04 MB`** | **`+790.0 MB`** | | | **`−4.388 s`** |

`below_limit = true` (`3,537.25 MB < 8,192 MB`).

---

## 5. Dependency Conflicts (`day3-pip-check.txt`)

Colab's global `pip check` reported the same 4 preinstalled-package conflicts observed on Day 1 (file kept untracked locally; SHA-256 `366427A2BAA021CD2B73B12A536B8E1679365391E39317F6C4248B15E9B234AD`):

```text
ipython 7.34.0 requires jedi, which is not installed.
numba 0.64.0 has requirement numpy<2.5,>=1.22, but you have numpy 2.5.5.
datasets 5.0.1 has requirement fsspec[http]<=2026.6.0,>=2023.1.0, but you have fsspec 2026.9.0.
datasets 5.0.1 has requirement huggingface-hub<2.0,>=0.25.0, but you have huggingface-hub 2.8.0.
```

These did not affect this smoke test because `smoke_test_lora.py` does not import `jedi`, `numba`, or `datasets`, but they remain an open environment issue before any task using `datasets` or `numba`.

---

## 6. Limitations & Outstanding Issues

1. **Single synthetic step only:** This run verifies one synthetic forward/backward/AdamW step at `batch_size = 1` with **no real MRI data, no validation/test evaluation, no Dice metrics, and no federated loop**. Full multi-epoch training, convergence, and 6-site prostate MRI segmentation performance remain completely untested.
2. **Single late-block adapter only:** LoRA was injected exclusively into the final ViT-B block (`blocks.11.attn.qkv`, `12,288` trainable parameters). Because blocks `0–10` have no trainable parameters upstream, autograd did not store activations for those 11 blocks. Injecting LoRA into earlier or all encoder blocks (`0–11`), increasing `batch_size`, or using gradient-heavy losses will substantially raise peak VRAM and may exceed `8,192 MB` without activation checkpointing or AMP.
3. **Only step 1 observed:** Because `B` starts at `0`, only `lora_B` received a nonzero gradient and updated; step-2 updates to `lora_A` were not exercised in this 1-step smoke test.
4. **Colab global environment conflicts:** The 4 `pip check` conflicts listed in §5 remain unresolved on Colab's global Python environment.
5. **Local untracked files preserved:** `experiments/smoke_tests/FedLoRA-Fair-Day-2-Reading-Notes.md` and `experiments/smoke_tests/day3-pip-check.txt` are kept untracked and excluded from Git commits; `experiments/smoke_tests/FedLoRA-Day3.zip` is gitignored.

---

## 7. Next Steps (Handoff — Day 4 Not Started)

- Team review of this Day 3 PR and coordination with open Day 2 PR [#6](https://github.com/pewpewpaws/FedLoRA-Fair/pull/6).
- Decide target LoRA block range, precision (`fp32` vs. AMP), and activation checkpointing strategy before Day 4+ training/memory profiling.
- Consider an isolated virtual environment (or relaxed `datasets`/`numba`-compatible pins) on Colab if upcoming scripts import `datasets` or `numba`.
