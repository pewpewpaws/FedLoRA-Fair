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

### Day 1 Hand-in Checklist (Updated by Week 1 Secretary — Day 4)
- [x] Initial repository layout & `data/` folders (Intern 12 — PR #1 merged)
- [x] Initial `README.md` (Intern 12 — PR #1 merged)
- [x] Draft task board & GitHub Projects guide in `docs/shared/task_board.md` (Intern 12 — PR #1 merged; *live GitHub Projects board still needs to be created on GitHub*)
- [x] Initial dataset catalog, verified citations & metadata manifest in `data/README.md`, `data/CITATIONS.md`, `data/metadata/site_manifest.csv` (Intern 12 — PR #1 merged; *downloads & audit in progress — see `docs/intern12/`*)
- [x] First 3 paper comparison table rows in `docs/shared/paper_comparison.md` & notes in `docs/intern11/day1_paper_notes.md` (Intern 11 — PR #3 merged; Days 2–3 PR #7 merged)
- [x] Pinned environment dependencies in `env/` (Intern 13 — PR #4 merged)
- [x] SAM ViT-B smoke-test log with initial GPU memory in `experiments/smoke_tests/` (Intern 13 — Day 1 PR #4 & Day 3 LoRA PR #8 merged)
- [x] Standardized run-log format (`docs/shared/run_log_spec.md`, `scripts/validate_logs.py`) & `.github/` issue/PR templates (Intern 14 — PR #2 merged; Days 2–3 PR #11 merged)

### Current Open Items (Updated 2026-12-28 — Gate 1)
- **Merged on `main` (`383ce94`):** PRs `#1–#4`, `#7–#8`, `#10–#12`, `#14`, and `#16` (`18 / 12` unique papers + `1` primer in `docs/shared/paper_comparison.md`).
- **I1 (Research & Methods):** Add `FedSA-LoRA` comparison details and draft 1-page Gate 1 gap statement + falsifiable hypothesis.
- **I2 (Data & Splits / Wk 1 Sec):** Review I3's open **PR #19** (Review Ring `I2 → I3`); resolve `PROMISE12` site-ID mapping & Radboud dedup; download/audit `RUNMC`, `BMC`, and approved open 6th site (**Issue #17** — candidate: Krakow `zenodo.7676958`, `CC BY 4.0`). Open **Issue #13** tracks `n_test = 2` under `70/15/15`.
- **I3 (Model & Federation):** Open **PR #19** (Day 4 Gate 1 memory risk) awaiting **I2** review; open **Issue #18** (single-block smoke test vs. full FL `8,192 MB` memory feasibility).
- **I4 (Evaluation & Experiments):** **PR #12** merged; open **Issue #17** tracking the **6 open-licensed sites** requirement (no `I2CVB` / no `SAML` GDrive bundle).

---

## Datasets

We target the standard **6-site prostate T2-weighted MRI segmentation benchmark** (116 cases total): **RUNMC, BMC, I2CVB, UCL, BIDMC, HK**, derived from **NCI-ISBI 2013**, **I2CVB**, and **PROMISE12**.

See [`data/README.md`](data/README.md) for source links, scanner characteristics, case counts, and directory conventions.

---

## Getting Started (Data & Splits)

1. Clone `https://github.com/pewpewpaws/FedLoRA-Fair.git` (repo is live; branch off `main` and open a PR — do not push directly to `main`).
2. Review [`data/README.md`](data/README.md), [`data/CITATIONS.md`](data/CITATIONS.md), and [`docs/intern12/day3_license_and_case_log.md`](docs/intern12/day3_license_and_case_log.md) before downloading data into `data/raw/<SITE>/` (or an external drive with sufficient free space).
3. Update `verified_cases` and `status` in [`data/metadata/site_manifest.csv`](data/metadata/site_manifest.csv) as each site is verified locally with `scripts/verify_dataset.py`.
4. See [`env/README.md`](env/README.md) for Intern 13's pinned Colab GPU and local CPU environments.
