# FedLoRA-Fair

Fair and parameter-efficient federated fine-tuning of **SAM (ViT-B)** with **LoRA** adapters for multi-site **prostate MRI segmentation**.

This repository hosts the collaborative implementation, dataset organization, federation pipelines, evaluation logs, and literature notes for **FedLoRA-Fair** (referencing foundational work including **FedSCA**, **FedEx-LoRA**, and **q-FFL**).

---

## Repository Layout

```text
FedLoRA-Fair/
├── configs/                # Experiment, dataset, and federation configs
├── data/
│   ├── README.md           # 6-site prostate MRI dataset catalog & access notes
│   ├── metadata/
│   │   └── site_manifest.csv  # Machine-readable metadata & download status
│   ├── raw/                # Original downloaded volumes per site (git-ignored)
│   │   ├── RUNMC/
│   │   ├── BMC/
│   │   ├── I2CVB/
│   │   ├── UCL/
│   │   ├── BIDMC/
│   │   └── HK/
│   ├── processed/          # Harmonized / resized volumes per site (git-ignored)
│   │   ├── RUNMC/
│   │   ├── BMC/
│   │   ├── I2CVB/
│   │   ├── UCL/
│   │   ├── BIDMC/
│   │   └── HK/
│   └── splits/             # Reproducible per-site train/val/test split manifests
├── docs/
│   ├── README.md           # Documentation folder layout & rules
│   ├── shared/             # Team-wide specs & trackers
│   │   ├── paper_comparison.md # Shared paper comparison table
│   │   ├── run_log_spec.md     # Standardized JSON run-log format (Intern 14)
│   │   └── task_board.md       # Task board snapshot & GitHub Projects setup (Intern 12)
│   ├── intern11/           # Intern 11 — Research & Methods
│   ├── intern12/           # Intern 12 — Data & Splits
│   ├── intern13/           # Intern 13 — Model & Federation
│   └── intern14/           # Intern 14 — Evaluation & Experiments
├── env/                    # Pinned environment files (Intern 13)
├── experiments/
│   ├── smoke_tests/        # Short smoke-test logs & GPU memory checks (Intern 13)
│   └── runs/               # Standardized experiment run logs (Intern 14)
├── scripts/                # Data prep, verification, and utility scripts
├── src/
│   ├── data/               # Dataset loaders & transforms (Intern 12)
│   ├── models/             # SAM ViT-B + LoRA modules (Intern 13)
│   ├── federation/         # Federated aggregation & client loops (Intern 13)
│   └── evaluation/         # Metrics, fairness analysis & logging (Intern 14)
└── tests/                  # Unit & sanity tests
```

> **Note on tracked files:** Raw/processed MRI files and model checkpoints are ignored by `.gitignore`. Only directory structure (`.gitkeep`), documentation, metadata CSVs, and deterministic split lists belong in Git.

---

## Team Roles (Day 1 — Set Up)

Stand-up lead: **Intern 11**

| Role | Focus | Day 1 Deliverables |
| :--- | :--- | :--- |
| **Intern 11** | Research & Methods | Read FedSCA, FedEx-LoRA, and q-FFL; start shared paper comparison table (first 3 rows). |
| **Intern 12** | Data & Splits | Create repository layout & data folders, write initial `README.md`, open task board, start locating the 6 prostate MRI site datasets. |
| **Intern 13** | Model & Federation | Install PyTorch, pin environment dependencies, load SAM ViT-B, run smoke test (<= 15 min) logging initial GPU memory. |
| **Intern 14** | Evaluation & Experiments | Define standardized run-log format (settings, seed, code version, peak memory) and add GitHub issue/PR templates (`.github/`). |

### Day 1 Hand-in Checklist
- [x] Initial repository layout & `data/` folders (Intern 12)
- [x] Initial `README.md` (Intern 12)
- [x] Draft task board & GitHub Projects guide in `docs/shared/task_board.md` (Intern 12 — *live GitHub board still needs to be created on GitHub*)
- [x] Initial dataset catalog & metadata manifest for the 6 prostate MRI sites in `data/README.md` & `data/metadata/site_manifest.csv` (Intern 12 — *downloads pending*)
- [x] First 3 paper comparison table rows in `docs/shared/paper_comparison.md` & notes in `docs/intern11/day1_paper_notes.md` (Intern 11)
- [ ] Pinned environment dependencies in `env/` (Intern 13)
- [ ] SAM ViT-B smoke-test log with initial GPU memory in `experiments/smoke_tests/` (Intern 13)
- [ ] Standardized run-log format & `.github/` issue/PR templates (Intern 14)

---

## Datasets

We target the standard **6-site prostate T2-weighted MRI segmentation benchmark** (116 cases total): **RUNMC, BMC, I2CVB, UCL, BIDMC, HK**, derived from **NCI-ISBI 2013**, **I2CVB**, and **PROMISE12**.

See [`data/README.md`](data/README.md) for source links, scanner characteristics, case counts, and directory conventions.

---

## Getting Started (Data & Splits)

1. Install Git (if not already installed) and initialize/push this repository to `https://github.com/pewpewpaws/FedLoRA-Fair.git`.
2. Review [`data/README.md`](data/README.md) and download the 6 prostate MRI site datasets into `data/raw/<SITE>/`.
3. Update the `status` and `local_path` columns in [`data/metadata/site_manifest.csv`](data/metadata/site_manifest.csv) as each site is verified locally.
4. Wait for Intern 13's pinned environment file in `env/` before running training or smoke-test scripts.
