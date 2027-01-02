# Day 8 — Frozen Site Splits & Leakage Report (Intern 12 / I2)

- **Author / Role:** Sidhardh (`@sidhardh752-rgb`) — **Intern 12 / I2 (Data & Splits)**
- **Date:** `2027-01-02` *(Day 8 deliverable; Week 2 Secretary transitioned to **Intern 13**)*
- **Dataset:** `zenodo.7013610` (*Cross-institution Male Pelvic Structures*, `Inst 2–7` = **6 open `CC BY 4.0` sites, `268` patients**) — Mentor-approved at Gate 2 (`2026-12-30`) on [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17).
- **Source metadata verified locally (`D:\FedLoRA-Fair-Data\raw\UCL_7013610\`):**
  - `institution.txt` — `589` lines, MD5 **`c7f8bfb17336bbc7e880b4620ce58559`** (verified OK against Zenodo API)
  - `trial.txt` — `589` lines, MD5 **`a0aa2cfc609b24ed138a9dd17c8f1c9a`** (verified OK against Zenodo API)

---

## 1. Frozen Split Artifacts (`split_version: "v1-frozen-d08"`, `--seed 42`)

| File | Format | Contents |
| :--- | :--- | :--- |
| [`data/splits/in_domain_seed42.json`](../../data/splits/in_domain_seed42.json) | JSON | Per-site `train/val/test` manifests, `trial_id`, `min_n_test = 4`, `small_test_sites = {}` |
| [`data/splits/site_splits_inst2_to_7_seed42.csv`](../../data/splits/site_splits_inst2_to_7_seed42.csv) | CSV | `268` rows (`site, split, case_id, image, mask, seed, train_ratio, val_ratio, test_ratio`) |
| [`data/splits/loso_folds.json`](../../data/splits/loso_folds.json) | JSON | `6` leave-one-site-out folds (optional secondary check) |

### Exact Per-Site Counts (`scripts/create_splits.py` `0.60 / 0.20 / 0.20`)

| Site Key (`institution.txt`) | Inst ID | Total | Train | Val | Test (`n_test`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `INST2_PROSTATE3T` | 2 | 45 | 27 | 9 | **9** |
| `INST3_PROSTATEDX` | 3 | 74 | 44 | 15 | **15** |
| `INST4_PMRIDB` | 4 | 82 | 49 | 16 | **17** |
| `INST5_PROMISE12` | 5 | 24 | 14 | 5 | **5** |
| `INST6_PROMISE12` | 6 | 24 | 14 | 5 | **5** |
| `INST7_PROMISE12` | 7 | 19 | 11 | 4 | **4** |
| **Total (`Inst 2–7`)** | — | **268** | **159** | **54** | **55** |

> **Exact rounding note:** Earlier Gate 1/2 planning tables hand-rounded `INST4_PMRIDB` (`n = 82`) to `50 / 16 / 16` (`160 / 54 / 54`). Actual Python rounding inside `scripts/create_splits.py` (`round(82*0.60)=49`, `round(82*0.20)=16`, remainder `17`) yields **`49 / 16 / 17`** and total **`159 / 54 / 55`**. Always cite the actual frozen JSON/CSV counts **`159 / 54 / 55`** (`min_n_test = 4`).

*(Note: `INST1` has `321` patients in `institution.txt` — excluded from the primary 6-site benchmark as approved at Gate 2; `321 + 268 = 589` total.)*

---

## 2. Leakage-Check Verification Results

| Check | Result | Verification Method |
| :--- | :---: | :--- |
| **Intra-site disjointness** (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`) | **PASS (`0` overlaps)** | `scripts/export_split_csvs.py` & `tests/test_day8_day9_splits.py` |
| **Cross-site patient-ID overlap** (all 6 sites) | **PASS (`0` overlaps across `268` unique IDs)** | `scripts/export_split_csvs.py` & `scripts/verify_frozen_splits.py` |
| **`institution.txt` & `trial.txt` 1:1 parity** | **PASS (`268 / 268` exact match)** | `scripts/verify_frozen_splits.py` against MD5-verified metadata |
| **JSON ↔ CSV 1:1 parity** | **PASS (`268 / 268` exact match)** | `scripts/verify_frozen_splits.py` & unit tests |
| **Pre-sliced 2D filename guard** | **PASS (`0` hits)** | `create_splits.find_presliced_ids()` |
| **Small-test-set check (`n_test >= 4`)** | **PASS (`min_n_test = 4`, `small_test_sites = {}`)** | `scripts/create_splits.py` / `tests/test_day8_day9_splits.py` |
| **Previously verified pixel duplicates** (`Inst 2` vs. `Inst 5/6/7`, `corr >= 0.85`) | **PASS (`0` duplicates)** | From verified Day 5 audit bundle (`zenodo_7013610_verification.json`) |
| **Legacy archive check** (raw `PROMISE12` vs. `RUNMC`) | **12 exact dupes found (`corr = 1.0`) — SUPERSEDED** | Legacy archives excluded at Gate 2 |
| **Full `589`-volume in-zip audit** (all-pairs hash/corr, empty `4 ∪ 5` mask, min/max spacing) | **PENDING (run on Drive/Colab)** | Local Zenodo download of `data.zip` (`3,135.18 MB`) dropped at `239.5 MB` (`curl exit 56`). Run command below directly against Google Drive copy. |

### Pending Full In-Zip Audit Command (Run on Colab with Drive Copy)
```bash
python3 scripts/audit_zenodo7013610.py \
  --zip /content/drive/MyDrive/FedLoRA-Fair-Data/raw/UCL_7013610/data.zip \
  --institution /content/drive/MyDrive/FedLoRA-Fair-Data/raw/UCL_7013610/institution.txt \
  --trial /content/drive/MyDrive/FedLoRA-Fair-Data/raw/UCL_7013610/trial.txt \
  --out /content/drive/MyDrive/FedLoRA-Fair-Data/audits/zenodo7013610_full_audit.json
```
*(No raw scans, masks, or audit payloads containing patient data are committed to Git.)*
