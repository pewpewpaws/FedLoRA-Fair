# Environment Setup (Intern 13)

FedLoRA-Fair separates **local CPU** and **Google Colab GPU** environments so PyTorch wheel variants (`+cpu` vs `+cu132`) are explicit and reproducible.

## Files

| File | Purpose | Verification Status |
| :--- | :--- | :--- |
| `requirements-base.txt` | Shared pinned dependencies (`segment_anything` pinned commit, `peft`, `transformers`, `accelerate`, `safetensors`, `numpy`, `pillow`, etc.) | Verified locally (`Python 3.13.14`, `pip check` passed) |
| `requirements-local-cpu.txt` | Local laptop CPU environment (`torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`) | Verified locally (`Python 3.13.14`, Intel HD Graphics 520, no NVIDIA GPU) |
| `requirements-colab-gpu.txt` | Google Colab / Linux CUDA GPU environment (`torch==2.16.0+cu132`, `torchvision==0.29.2+cu132`) | **Pending live Colab GPU run** (will be reconciled with actual Colab versions if needed) |

## Pinned Key Versions

- `torch`: `2.16.0` (`+cpu` locally; `+cu132` target for Linux CUDA)
- `torchvision`: `0.29.2` (`+cpu` locally; `+cu132` target for Linux CUDA)
- `segment_anything`: `git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf`
- `peft`: `0.22.0`
- `transformers`: `5.27.1`
- `accelerate`: `1.16.0`
- `safetensors`: `0.8.0`
- `numpy`: `2.5.5`
- `pillow`: `13.0.0`

## Installation

### Local CPU (Windows / laptop)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r env/requirements-local-cpu.txt
```

### Google Colab GPU
Run `notebooks/colab_day1_smoke_test.ipynb` in Colab with a GPU runtime (**Runtime → Change runtime type → T4 GPU**). The notebook checks `nvidia-smi` first, installs `env/requirements-colab-gpu.txt` (or reports clearly if the VM driver requires a different CUDA build), downloads official Meta SAM ViT-B weights **outside Git** (`/content/weights/sam_vit_b_01ec64.pth`), runs the smoke test, and downloads the generated JSON log.

## Checkpoints (Never Commit)

Official Meta SAM ViT-B checkpoint:
- Filename: `sam_vit_b_01ec64.pth`
- URL: `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`
- Default local cache path: `~/.cache/fedlora_fair/sam_vit_b_01ec64.pth`
- Recommended Colab path: `/content/weights/sam_vit_b_01ec64.pth`
