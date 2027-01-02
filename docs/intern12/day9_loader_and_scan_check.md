# Day 9 — Dataset Path / Loader Check & Sample Scan Spot-Check (Intern 12 / I2)

- **Author / Role:** Sidhardh (`@sidhardh752-rgb`) — **Intern 12 / I2 (Data & Splits)**
- **Date:** `2027-01-02` *(Day 9 deliverable)*
- **Related artifacts:** [`day8_leakage_report.md`](day8_leakage_report.md) · [`../../data/splits/site_splits_inst2_to_7_seed42.csv`](../../data/splits/site_splits_inst2_to_7_seed42.csv) · [`../../scripts/verify_frozen_splits.py`](../../scripts/verify_frozen_splits.py) · [`../../tests/test_day8_day9_splits.py`](../../tests/test_day8_day9_splits.py)

---

## 1. Frozen Split ↔ Loader Readiness Status

- **`src/data/` loader status on current branch:** `src/data/` contains only `.gitkeep` (no loader module committed yet on `main`, PR #28, or PR #35).
- **Verified metadata & path consistency (`scripts/verify_frozen_splits.py`):**
  - `data/splits/in_domain_seed42.json` and `data/splits/site_splits_inst2_to_7_seed42.csv` match **1:1** across all **`268` unique patients (`159 / 54 / 55`)** and **`6` sites** (`INST2_PROSTATE3T` .. `INST7_PROMISE12`).
  - Every `case_id` and `trial_id` matches the MD5-verified `institution.txt` (`c7f8bfb17336bbc7e880b4620ce58559`) and `trial.txt` (`a0aa2cfc609b24ed138a9dd17c8f1c9a`).
  - **Important filename caveat (unverified locally):** Placeholder paths inside the frozen CSV/JSON currently read `data/<case_id>_img.nii` and `data/<case_id>_mask.nii` because the `3,135.18 MB` `data.zip` download from Zenodo dropped at `239.5 MB` (`curl exit 56`). **Before training E1 on Day 9**, run the Colab/Drive verification command in §3 to confirm exact in-zip member filenames (and update `image`/`mask` columns if the suffix differs, e.g., `_label.nii` vs. `_mask.nii`, while keeping the **exact same `case_id` assignments**!).

---

## 2. Spot-Check of Sample Scans Across Sites (Verified from Audit Bundle)

Values below come verbatim from the verified Day 5 handoff audit (`zenodo_7013610_verification.json`):

| Site | Sample Case ID | Trial | Shape `(X, Y, Z)` | Spacing (mm) | Mask Labels | Loader Note (per I3 Day 7 §2) |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `INST2_PROSTATE3T` | `004000` | 4 | `(199, 199, 41)` | `[1.0, 1.0, 2.0]` | `[0..8]` | Whole gland = `(mask == 4) \| (mask == 5)` |
| `INST3_PROSTATEDX` | `006000` | 6 | `(160, 160, 47)` | `[1.0, 1.0, 2.0]` | `[0..8]` | Whole gland = `(mask == 4) \| (mask == 5)` |
| `INST4_PMRIDB` | `007006` | 7 | `(120, 120, 39)` | `[1.0, 1.0, 2.0]` | `[0..8]` | Whole gland = `(mask == 4) \| (mask == 5)` |
| `INST5_PROMISE12` | `005000` | 5 | `(199, 199, 41)` | `[1.0, 1.0, 2.0]` | `[0..8]` | Whole gland = `(mask == 4) \| (mask == 5)` |
| `INST6_PROMISE12` | `005025` | 5 | `(199, 199, 34)` | `[1.0, 1.0, 2.0]` | `[0..8]` | Whole gland = `(mask == 4) \| (mask == 5)` |
| `INST7_PROMISE12` | `005050` | 5 | `(512, 512, 50)` | **`[0.273, 0.273, 2.2]`** | `[0..8]` | **Different native spacing/FOV — resample/invert explicitly!** |
| *(Optional `Inst 1`)* | `001000` | 1 | `(180, 180, 36)` | `[1.0, 1.0, 2.0]` | `[0..8]` | Visually verified slice 23: `4` = PZ (`14,251` vox), `5` = CG/TZ (`9,779` vox), `~48.06 mL` |

---

## 3. Colab / Drive Verification Command (Run Before Central Baseline `E1`)

```bash
python3 scripts/verify_frozen_splits.py \
  --split-json data/splits/in_domain_seed42.json \
  --split-csv data/splits/site_splits_inst2_to_7_seed42.csv \
  --institution /content/drive/MyDrive/FedLoRA-Fair-Data/raw/UCL_7013610/institution.txt \
  --trial /content/drive/MyDrive/FedLoRA-Fair-Data/raw/UCL_7013610/trial.txt \
  --zip /content/drive/MyDrive/FedLoRA-Fair-Data/raw/UCL_7013610/data.zip \
  --out /content/drive/MyDrive/FedLoRA-Fair-Data/audits/day9_split_zip_check.json
```

### Acceptance Checklist for `src/data/` Loader (Matches I3 Day 7 §2)
- Filter out `__MACOSX/` and `._*` when reading `data.zip`.
- Clip each 3D volume to its own `[p01, p99]` intensity range, reject collapsed-range volumes (`p99 - p01 <= 1e-6`), scale to `[0, 255]`, and replicate axial slices to 3 channels.
- Resize longest side to `1024` (or final frozen resolution from E0), apply SAM normalization & bottom/right padding once, align binary `4 ∪ 5` masks with nearest-neighbor interpolation, and return `valid_mask` excluding padded pixels.
- Retain `{site_id, patient_id, slice_index, orig_shape, spacing_mm, inverse_transform}` locally for 3D patient reconstruction (never sent to server).
