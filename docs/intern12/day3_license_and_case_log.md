# Day 3 — Intern 12: License Log, Case-Count Table & Audit Readiness

- **Author / Role:** Sidhardh — Intern 12 (Data & Splits, Week 1 Secretary, Team 1)
- **Date:** Day 3 (synced & updated `2026-12-27` from [Google Doc diary](https://docs.google.com/document/d/1O3f-zOtphZTduN8kPuZCDponlVIrKgpBAnE5oAQ_J8Y/edit?tab=t.29ckmqw1bool) and live API verification)
- **Storage note:** `C:\` currently has only **`2.37 GB` free**; **`D:\` has `292.14 GB` free** and **`E:\` has `102.12 GB` free**. Open-archive downloads are staged on `D:\FedLoRA-Fair-Data\` (never inside Git; `.gitignore` also blocks raw/processed MRI files inside `data/raw/` and `data/processed/`).

---

## 1. License & Access Log (All 6 Sites + Repackaged Bundle)

| Site Code | Domain | Primary Source & DOI | Exact URL(s) | Access Status | License Terms / Unstated Gaps | Download Feasibility |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **RUNMC** | A | NCI-ISBI 2013 (`10.7937/K9/TCIA.2015.zF0vlOPv`) & `Prostate-3T` (`10.7937/K9/TCIA.2015.QJTV5IL5`) | https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/ · https://www.cancerimagingarchive.net/collection/prostate-3t/ | Open | **CC BY 3.0** (`cc-by-3.0`); attribution required. | Open via TCIA NBIA API (`64` axial T2w series, `283.9 MB`). |
| **BMC** | B | NCI-ISBI 2013 (`10.7937/K9/TCIA.2015.zF0vlOPv`) & `PROSTATE-DIAGNOSIS` (`10.7937/K9/TCIA.2015.FOQEUJVT`) | https://www.cancerimagingarchive.net/analysis-result/isbi-mr-prostate-2013/ · https://www.cancerimagingarchive.net/collection/prostate-diagnosis/ | Open | **CC BY 3.0** (`cc-by-3.0`); attribution required. | Open via TCIA NBIA API (`368` total series / `5,702.5 MB`; `93` axial T2w candidates across `91` patients / `971.4 MB`). |
| **I2CVB** | C | Zenodo `162228` (`10.5281/zenodo.162228`) & `162231` (`10.5281/zenodo.162231`); paper `10.1016/j.compbiomed.2015.02.009` | https://i2cvb.github.io/ · https://doi.org/10.5281/zenodo.162228 · https://doi.org/10.5281/zenodo.162231 | **Restricted** | **CC BY 4.0** listed on Zenodo, **but `access_conditions` is blank/unstated** on API and `files=0` publicly visible. Direct `prostate-benchmark.tar.gz` returns **`404`**. | **Blocked** without approved Zenodo access request. **Pending Mentor approval.** |
| **UCL** | D | PROMISE12 (`10.5281/zenodo.8026660`) | https://zenodo.org/records/8026660 · https://promise12.grand-challenge.org/ | Open | **`other-at`** (`LICENSE.TXT`); no SPDX license named; **mandatory citation** of `10.1016/j.media.2013.12.002`. | Open direct download (`training_data.zip`, `308.7 MB`). |
| **BIDMC** | E | PROMISE12 (`10.5281/zenodo.8026660`) | https://zenodo.org/records/8026660 | Open | **`other-at`** (`LICENSE.TXT`); **mandatory citation** of `10.1016/j.media.2013.12.002`. | Same archive (`training_data.zip`, `308.7 MB`). |
| **HK** | F | PROMISE12 (`10.5281/zenodo.8026660`) | https://zenodo.org/records/8026660 | Open | **`other-at`** (`LICENSE.TXT`); **mandatory citation** of `10.1016/j.media.2013.12.002`. | Same archive (`training_data.zip`, `308.7 MB`). |
| **SAML Bundle** *(all 6)* | A–F | Repackaged `Processed_data_nii.zip` via SAML / FedDG page | https://liuquande.github.io/SAML/ · https://drive.google.com/file/d/1TtrjnlnJ1yqr5m4LUGMelKTQXtvZaru-/view?usp=sharing | Public GDrive link | **No standalone license stated** on `liuquande.github.io/SAML/` or `github.com/liuquande/SAML`. Do **not** redistribute; **pending Mentor approval** (especially because I2CVB is restricted upstream). | **`1.5 GB`** zip (`200 text/html` confirmation page). **NOT downloaded.** |

### Exact `PROMISE12` `LICENSE.TXT` Text (Verified via Zenodo API)
> `You can use this data for your research. If you do that it is mandatory to cite https://doi.org/10.1016/j.media.2013.12.002.`

### Verified Zenodo Archive Checksums (`8026660`)
| Archive | Size | Verified Checksum |
| :--- | :---: | :--- |
| `training_data.zip` | `308.7 MB` | `md5:f6d23994117c989daf07e5291edd0aea` |
| `test_data.zip` | `185.6 MB` | `md5:823ef560f4a54083348e58d67403e4bb` |
| `livechallenge_test_data.zip` | `114.1 MB` | `md5:08f69b5586b9cf516a7102839f05c7f3` |
| `LICENSE.TXT` | `< 1 KB` | `md5:00af51aaefe8f00d0230f6d559f6a386` |

*(Warning: Do **not** cite `10.5281/zenodo.22195` or `10.5281/zenodo.34277` — those links on `i2cvb.github.io` are retinopathy datasets.)*

---

## 2. Expected Case-Count Table (6-Site = 116; 5 Open Sites = 97)

| Site Code | Domain | Institution | Field / Vendor | Upstream API Patients | Expected Benchmark Cases | Locally Verified Cases | Voxel Spacing | Mask Encoding |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RUNMC** | A | Radboud Univ. Nijmegen Medical Centre | 3.0 T / Siemens | **64** (`Prostate-3T`) | **30** | `0` *(pending download)* | `<TBD>` | `<TBD>` |
| **BMC** | B | Boston Medical Center | 1.5 T / Philips | **92** (`PROSTATE-DIAGNOSIS`) | **30** | `0` *(pending download)* | `<TBD>` | `<TBD>` |
| **I2CVB** | C | HCRUDB / I2CVB | 3.0 T / Siemens | Restricted (`files=0`) | **19** | `0` *(blocked / pending Mentor)* | `<TBD>` | `<TBD>` |
| **UCL** | D | University College London | 1.5 & 3.0 T / Siemens | In PROMISE12 zip (50 total paired) | **13** | `0` *(flat `Case00..Case49`, no site CSV)* | Verified present (`0.273–0.75 × 0.273–0.75 × 2.20–4.00 mm` across zip) | Verified binary `[0, 1]` |
| **BIDMC** | E | Beth Israel Deaconess Medical Center | 3.0 T / GE | In PROMISE12 zip (50 total paired) | **12** | `0` *(flat `Case00..Case49`, no site CSV)* | Verified present (see above) | Verified binary `[0, 1]` |
| **HK** | F | Haukeland University Hospital | 1.5 T / Siemens | In PROMISE12 zip (50 total paired) | **12** | `0` *(flat `Case00..Case49`, no site CSV)* | Verified present (see above) | Verified binary `[0, 1]` |
| **Total (6 sites)** | — | — | — | — | **116** | `0` | — | — |
| **Total (5 open sites, excl. I2CVB)** | — | — | — | — | **97** | `0` | — | — |

---

## 3. Patient-Overlap & Leakage Risk (`RUNMC` vs. `PROMISE12`)

### Verified Local `PROMISE12` Audit (`D:\FedLoRA-Fair-Data\raw\PROMISE12`, `2026-12-27`)
- **Archive integrity:** `training_data.zip` (`308.67 MB`), **MD5 verified OK** (`f6d23994117c989daf07e5291edd0aea`).
- **Counts & pairing:** **50 paired 3D volumes** (`100 .mhd` + `100 .raw`; `Case00..Case49`; `0` unpaired images/masks).
- **No site-label CSV inside zip:** `training_data.zip` contains **only** `.mhd`/`.raw` files — no file mapping `Case00..Case49` to `RUNMC` / `BIDMC` / `HK` / `UCL`. Per-site `verified_cases` remains `0` until an authoritative site-ID mapping is verified (do **not** guess).
- **Voxel spacing (`ElementSpacing`):** Present in **50 / 50 cases** (`0` missing): `x = [0.273438, 0.75] mm`, `y = [0.273435, 0.75] mm`, `z = [2.19994, 4.00001] mm` → **`HD95` is physically feasible** for PROMISE12 cases (still `<TBD>` for `RUNMC`, `BMC`, `I2CVB`).
- **Geometry & orientation:** `19` unique `DimSize` tuples and `28` unique `TransformMatrix` orientations (oblique scans exist — handle orientation explicitly before slicing).
- **Mask label encoding:** **Strictly binary `["0", "1"]`** (whole-gland prostate) across **50 / 50 masks** (`0` non-binary masks).
- **Deduplication readiness:** Per-case raw-image SHA-256 hashes saved locally outside Git at `D:\FedLoRA-Fair-Data\audits\promise12_audit.json`.

- **High-priority risk:** Both **`RUNMC`** (`Prostate-3T`, NCI-ISBI 2013) and **`PROMISE12`** include T2-weighted prostate MRI scans originally acquired at **Radboud University Nijmegen Medical Centre** (Netherlands).
- **Why this matters:** Combining `RUNMC` and `PROMISE12` without deduplicating patients can leak the same patient across sites or across `train` and `test` — inflating evaluation scores and invalidating cross-site fairness claims.
- **Required audit before Day 8 split freeze:** Once `RUNMC` and `PROMISE12` files are extracted locally, check DICOM/MHD metadata, acquisition geometry (dimensions, spacing), and image/slice hashes across both archives to verify zero duplicate patients.

---

## 4. `scripts/create_splits.py` Leakage Safety Review (Pre-Freeze)

`create_splits.py` was **not** run to generate final splits (held until Mentor locks dataset scope and split scheme at Gate 1 / Day 7). Code review findings:

- **Safe today:** `split_cases()` partitions strictly by volume-level `case_id` (`normalize_case_id()` from `scripts/verify_dataset.py`), deterministically shuffled per site (`seed + idx * 101`), so whole volumes stay together when fed 3D files.
- **Two edge cases to harden before Day 8:**
  1. **Pre-sliced inputs:** If someone points `create_splits.py` at already-sliced 2D files named `Case00_slice01.nii.gz`, `normalize_case_id()` treats each slice as an independent `case_id`, which **would leak slices from the same patient across train/val/test**. Add an explicit guard/regex rejecting slice filenames or grouping by patient ID CSV.
  2. **Cross-site deduplication:** `scan_site_dir()` checks uniqueness *within* each site folder only — it will **not** catch duplicate Radboud patients present in both `RUNMC` and `PROMISE12`. Cross-archive deduplication must run separately before splitting.
- **Statistical flaw flagged as Gate 1 issue:** Under the default `70/15/15` split, `UCL`, `BIDMC`, and `HK` have **`n_test = 2`** (only 3 unique patient-level bootstrap means). Filed as **GitHub Issue #13** (`https://github.com/pewpewpaws/FedLoRA-Fair/issues/13`).

---

## 5. Pending Mentor Decisions & Open Gate 1 Issues
1. **Issue #17 — 6 Open-Licensed Sites Requirement (no `SAML` bundle for `I2CVB`):**
   - Team requires **6 open-licensed sites** (do **not** drop to 5 or pull `I2CVB` from the unstated-license `SAML` Google Drive bundle).
   - **Recommended candidate (verified via Zenodo API `2026-12-28`):** **Krakow / Jagiellonian — Ultragen** (`https://doi.org/10.5281/zenodo.7676958`): `access=open`, `license=cc-by-4.0`, `prostate_dataset.zip` (**`476.78 MiB`**, `md5:c2816970799e118ae245f0cf8ea5a708`), distinct institution (no Radboud overlap).
   - **Backup candidate (verified via Zenodo API `2026-12-28`):** **UDE-prostate** (`https://doi.org/10.5281/zenodo.12817071`): `access=open`, `license=other-open`, `40` files.
2. **Issue #13 — Split scheme:** **5-fold patient-level CV** (recommended to fix `n_test = 2` on `UCL`/`BIDMC`/`HK`) vs. `70/15/15` vs. Leave-One-Site-Out (`LOSO`).
3. **Issue #18 & PR #19 — Target image resolution, memory feasibility & preprocessing:** Needed from **I3** before implementing `src/data/` and confirming whether `HD95` is feasible across all 6 final sites.
