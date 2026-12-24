# Environment Setup (Intern 13)

FedLoRA-Fair separates **local CPU** and **Google Colab GPU** environments so PyTorch wheel variants (`+cpu` vs `+cu130`) are explicit and reproducible.

## Files

| File | Purpose | Verification Status |
| :--- | :--- | :--- |
| `requirements-base.txt` | Shared pinned dependencies (`segment_anything` pinned commit, `peft`, `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `numpy`, `pillow`, `PyYAML`, etc.) | Verified locally (`Python 3.13.14`, `pip check` passed) and used on Colab T4 (`Python 3.13.18`, see known Colab `pip check` conflicts below) |
| `requirements-local-cpu.txt` | Local laptop CPU environment (`torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`) | Verified locally (`Python 3.13.14`, Intel HD Graphics 520, no NVIDIA GPU; `pip check` passed) |
| `requirements-colab-gpu.txt` | Google Colab / Linux CUDA GPU environment (`torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`) | Reconciled with genuine Day 1 Colab Tesla T4 smoke test (`Python 3.13.18`, `CUDA 13.0`, run log `experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json`); **see known Colab dependency conflicts below** |

## Pinned Key Versions

| Package | Local CPU (verified) | Colab GPU T4 (verified run) |
| :--- | :--- | :--- |
| `python` | `3.13.14` | `3.13.18` |
| `CUDA` | none (CPU only) | `13.0` |
| `torch` | `2.16.0+cpu` | `2.14.1+cu130` |
| `torchvision` | `0.29.2+cpu` | `0.29.1+cu130` |
| `segment_anything` | `1.0` (`@dca509fe793f601edb92606367a655c15ac00fdf`) | `1.0` (`@dca509fe793f601edb92606367a655c15ac00fdf`) |
| `peft` | `0.22.0` | `0.22.0` |
| `transformers` | `5.27.1` | `5.27.1` |
| `accelerate` | `1.16.0` | `1.16.0` |
| `safetensors` | `0.8.0` | `0.8.0` |
| `huggingface_hub` | `2.8.0` | `2.8.0` |
| `numpy` | `2.5.5` | `2.5.5` |
| `Pillow` | `13.0.0` | `13.0.0` |
| `PyYAML` | `6.0.5` | `6.0.5` |

## Known Limitations / Colab Dependency Conflicts

- On Day 1 Google Colab (`Tesla T4`, `Python 3.13.18`, `CUDA 13.0`), Colab kept its preinstalled CUDA-compatible PyTorch (`torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`) instead of the originally drafted `cu132` (`2.16.0`) pins. `env/requirements-colab-gpu.txt` has been updated to match the actual `cu130` run.
- **`pip check` did NOT pass cleanly on Colab.** Cell 3 reported dependency conflicts involving preinstalled Colab packages: `numba`, `datasets`, `numpy`, `fsspec`, `huggingface-hub`, and missing `jedi`. The SAM ViT-B smoke test itself ran and exited `0` (`status: "ok"`) because it does not depend on those conflicting packages. Before Day 2+ experiments that use `datasets` or `numba`, consider running inside an isolated virtual environment or relaxing the conflicting transitive pins.

## Installation

### Local CPU (Windows / laptop)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r env/requirements-local-cpu.txt
```

### Google Colab GPU
Run `notebooks/colab_day1_smoke_test.ipynb` in Colab with a GPU runtime (**Runtime → Change runtime type → T4 GPU**). The notebook checks `nvidia-smi` first, installs `env/requirements-colab-gpu.txt` when the driver supports CUDA ≥ 13.0 (otherwise falls back to keeping Colab's CUDA-compatible `torch`/`torchvision` and installing `env/requirements-base.txt`), downloads official Meta SAM ViT-B weights **outside Git** (`/content/weights/sam_vit_b_01ec64.pth`), runs the smoke test, and downloads the generated JSON log.

## Checkpoints (Never Commit)

Official Meta SAM ViT-B checkpoint:
- Filename: `sam_vit_b_01ec64.pth`
- URL: `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`
- Verified SHA-256 (from Colab download): `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`
- Default local cache path: `~/.cache/fedlora_fair/sam_vit_b_01ec64.pth`
- Recommended Colab path: `/content/weights/sam_vit_b_01ec64.pth`
