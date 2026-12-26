# FedLoRA-Fair — Task Board (Day 1 Set Up)

> **GitHub Sync Note:** This markdown board is prepared locally because the GitHub repository (`pewpewpaws/FedLoRA-Fair`) is currently empty and no GitHub CLI/token is configured here. After pushing this repo, create a **GitHub Project (Board view)** with columns `Backlog`, `Ready`, `In Progress`, `In Review`, `Done` and add each row below as an issue.

---

## Board Snapshot

### Done (Local — pending push to GitHub)
| ID | Owner | Task | Artifact |
| :--- | :--- | :--- | :--- |
| D1-I11-01 | Intern 11 | Read FedSCA, FedEx-LoRA, and q-FFL | `docs/intern11/day1_paper_notes.md` |
| D1-I11-02 | Intern 11 | Start shared paper comparison table with first 3 rows | `docs/shared/paper_comparison.md` |
| D1-I12-01 | Intern 12 | Create repository layout and `data/` folders for all 6 sites | `configs/`, `data/`, `docs/`, `env/`, `experiments/`, `scripts/`, `src/`, `tests/` |
| D1-I12-02 | Intern 12 | Write initial project `README.md` and `.gitignore` | `README.md`, `.gitignore` |
| D1-I12-03 | Intern 12 | Draft Day 1 task board & GitHub Projects setup guide | `docs/shared/task_board.md` |
| D1-I12-04 | Intern 12 | Locate sources & record metadata for the 6 prostate MRI sites | `data/README.md`, `data/metadata/site_manifest.csv` |
| D1-I12-07 | Intern 12 | Add & test dataset verification and deterministic split scripts | `scripts/verify_dataset.py`, `scripts/create_splits.py` |
| D1-I12-08 | Intern 12 | Verify DOIs, licenses, access status & write BibTeX citations | `data/CITATIONS.md` |

### In Progress / Ready (Day 1 Remaining)
| ID | Owner | Task | Target Location |
| :--- | :--- | :--- | :--- |
| D1-I12-05 | Intern 12 | Push initial scaffold to `pewpewpaws/FedLoRA-Fair` & open live GitHub Projects board | GitHub (`main` + Projects) |
| D1-I12-06 | Intern 12 | Download & verify the 6 prostate MRI site datasets (116 cases total) | `data/raw/<SITE>/` |
| D1-I13-01 | Intern 13 | Install PyTorch and pin environment dependencies | `env/` |
| D1-I13-02 | Intern 13 | Load SAM ViT-B and run smoke test (<= 15 min) logging initial GPU memory | `experiments/smoke_tests/` |
| D1-I14-01 | Intern 14 | Define standardized run-log format (settings, seed, code version, peak memory) | `experiments/runs/` or `src/evaluation/` |
| D1-I14-02 | Intern 14 | Add GitHub issue and PR templates | `.github/ISSUE_TEMPLATE/`, `.github/pull_request_template.md` |

### Backlog (Day 2+)
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D2-I12-01 | Intern 12 | Inspect image/mask pairing, spacing, orientation, and label values for all 6 sites | Check whole-gland vs zone labels |
| D2-I12-02 | Intern 12 | Build deterministic site-level train/val/test split script & commit manifests | Store in `data/splits/` |
| D2-I12-03 | Intern 12 | Implement dataset loader & preprocessing agreed with Intern 13 | `src/data/` |

---

## Quick Setup: Creating the Live GitHub Task Board

1. Open https://github.com/pewpewpaws/FedLoRA-Fair/projects → **Link a project** → **New project** → choose **Board** layout.
2. Name it `FedLoRA-Fair — Tasks`.
3. Configure columns: `Backlog` · `Ready` · `In Progress` · `In Review` · `Done`.
4. Add custom fields: `Owner` (Intern 11 / 12 / 13 / 14), `Day` (Day 1, Day 2, ...), `Area` (Research, Data, Model/FL, Eval/Ops).
5. Create issues from the tables above and link them to the board (tag Day 1 deliverables with milestone `Day 1 — Set Up`).
