# Prostate MRI Multi-Site Dataset Guide

FedLoRA-Fair uses the standard **6-site T2-weighted prostate MRI segmentation benchmark** (116 patient cases total), originally curated from three public challenges/collections and harmonized for multi-site domain generalization and federated learning (Liu et al., SAML, MICCAI 2020; FedDG, CVPR 2021).

> **Important:**
> - Do **not** commit MRI volumes, masks, or archives to Git. Store raw downloads under `data/raw/<SITE>/` and harmonized outputs under `data/processed/<SITE>/`. Both paths are excluded via `.gitignore`.
> - Review verified DOIs, licenses, access restrictions, and mandatory BibTeX citations in [`CITATIONS.md`](CITATIONS.md) **before** downloading data.

---

## The 6 Prostate MRI Sites

| Site Code | Domain | Institution | Source Benchmark | Cases | Field Strength | Scanner Vendor | Status |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **RUNMC** | A | Radboud University Nijmegen Medical Centre | NCI-ISBI 2013 / `Prostate-3T` | 30 | 3.0 T | Siemens | Open (`CC BY 3.0`) — verified via NBIA API (`64` patients), not downloaded |
| **BMC** | B | Boston Medical Center | NCI-ISBI 2013 / `PROSTATE-DIAGNOSIS` | 30 | 1.5 T | Philips | Open (`CC BY 3.0`) — verified via NBIA API (`92` patients), not downloaded |
| **I2CVB** | C | Initiative for Collaborative Computer Vision Benchmarking (HCRUDB) | I2CVB | 19 | 3.0 T | Siemens | **Blocked / restricted** (Issue #17 — Zenodo `files=0`, `tar.gz` `404`; replacement candidate: Krakow `zenodo.7676958`) |
| **UCL** | D | University College London | PROMISE12 | 13 | 1.5 T & 3.0 T | Siemens | `PROMISE12` downloaded on `D:\` (`50/50` paired, MD5 OK; no site-ID CSV in zip) |
| **BIDMC** | E | Beth Israel Deaconess Medical Center | PROMISE12 | 12 | 3.0 T | GE | `PROMISE12` downloaded on `D:\` (`50/50` paired, MD5 OK; no site-ID CSV in zip) |
| **HK** | F | Haukeland University Hospital | PROMISE12 | 12 | 1.5 T | Siemens | `PROMISE12` downloaded on `D:\` (`50/50` paired, MD5 OK; no site-ID CSV in zip) |
| **Total** | — | — | — | **116** | — | — | See [`../docs/intern12/day3_license_and_case_log.md`](../docs/intern12/day3_license_and_case_log.md) & Issue #17 |

> **Open-data rule (Issue #17):** Do **not** use `I2CVB` from the unstated-license `SAML` Google Drive bundle. We require **6 open-licensed sites** — Mentor decision pending on replacing `I2CVB` with **Krakow / Jagiellonian (`zenodo.7676958`, `CC BY 4.0`, open)**.

Machine-readable tracking is stored in [`metadata/site_manifest.csv`](metadata/site_manifest.csv).

---

## Download Sources

### Option A — Pre-processed Multi-Site NIfTI Bundle (Fastest Starting Point)
The authors of **SAML (MICCAI 2020)** and **FedDG (CVPR 2021)** host a unified multi-site NIfTI release (`Processed_data_nii`, commonly resized to 384×384 per slice):
- Project & dataset landing page: https://liuquande.github.io/SAML/
- Direct Google Drive link (`[Processed_data_nii]`): https://drive.google.com/file/d/1TtrjnlnJ1yqr5m4LUGMelKTQXtvZaru-/view?usp=sharing
- SAML repository: https://github.com/liuquande/SAML
- FedDG-ELCFS repository: https://github.com/liuquande/FedDG-ELCFS

> Before using any pre-processed bundle, verify license terms, file orientation, mask label values (prostate whole-gland binary vs. zone labels), and confirm whether slice intensity normalization/resizing matches our SAM ViT-B pipeline.

### Option B — Original Public Sources (Primary Archives)
1. **NCI-ISBI 2013 (RUNMC, BMC)**
   - TCIA analysis page: https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/
   - Underlying TCIA collections:
     - `PROSTATE-DIAGNOSIS` (1.5 T): https://www.cancerimagingarchive.net/collection/prostate-diagnosis/
     - `PROSTATE-3T` (3.0 T): https://www.cancerimagingarchive.net/collection/prostate-3t/
2. **I2CVB (I2CVB / HCRUDB)**
   - Official project page (access instructions & Zenodo link): https://i2cvb.github.io/
3. **PROMISE12 (UCL, BIDMC, HK)**
   - Official Zenodo archive: https://zenodo.org/records/8026660 (`training_data.zip` 308.7 MB, `test_data.zip` 185.6 MB, `livechallenge_test_data.zip` 114.1 MB, `LICENSE.TXT`)
   - Challenge page: https://promise12.grand-challenge.org/

---

## Expected Folder Convention

```text
data/
├── raw/
│   ├── RUNMC/     # Raw downloaded files for Site A
│   ├── BMC/       # Raw downloaded files for Site B
│   ├── I2CVB/     # Raw downloaded files for Site C
│   ├── UCL/       # Raw downloaded files for Site D
│   ├── BIDMC/     # Raw downloaded files for Site E
│   └── HK/        # Raw downloaded files for Site F
├── processed/
│   └── <SITE>/    # Harmonized NIfTI / tensor outputs (matching site names)
├── splits/        # Fixed deterministic train/val/test JSON or CSV splits (Day 2+)
└── metadata/
    └── site_manifest.csv
```

## Verification & Split Scripts

Once files are downloaded locally, run:

```bash
# Check case counts & image/mask pairing against site_manifest.csv
python scripts/verify_dataset.py --data-dir data/raw --strict

# Generate deterministic in-domain splits + leave-one-site-out (LOSO) folds
python scripts/create_splits.py --data-dir data/processed --seed 42
```

## Day 1 → Day 2 Verification Checklist (Intern 12)
- [x] Create `data/raw/<SITE>/`, `data/processed/<SITE>/`, `data/splits/`, and `data/metadata/`.
- [x] Catalog official sources and metadata for all 6 sites.
- [ ] Download all 6 sites (verify archive integrity and check access approval for I2CVB if gated).
- [ ] Confirm file counts match expected cases (`30, 30, 19, 13, 12, 12` = `116` total).
- [ ] Check image/mask pairing, voxel spacing, orientation, and binary vs. multi-class mask labels per site.
- [ ] Agree with Intern 13 on preprocessing/resolution expected by SAM ViT-B (e.g., 2D slice extraction, intensity normalization, mask encoding).
- [ ] Generate deterministic site-level train/val/test splits in `data/splits/` and record random seed.
