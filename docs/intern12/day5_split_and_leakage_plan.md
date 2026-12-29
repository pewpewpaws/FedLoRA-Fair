# Day 5 — Patient-Level Split & Leakage-Check Plan (Intern 12)

- **Author / Role:** Sidhardh — Intern 12 (Data & Splits, Week 1 Secretary, Team 1)
- **Date:** Day 5 (`2026-12-29`)
- **Status:** **Proposed for Day 7 (Gate 2) freeze** — pending Mentor sign-off (no final splits generated, no held-out test split accessed).
- **Stacked on:** PR [#20](https://github.com/pewpewpaws/FedLoRA-Fair/pull/20) (`0dd0058`, pre-sliced 2D guard + cross-site duplicate warning in `scripts/create_splits.py`).
- **Resolves (once Mentor approves):** [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) (`n_test = 2` & Radboud overlap) and [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) (`I2CVB` restricted — require 6 open-licensed sites).
- **Proposed manifest:** [`data/metadata/site_manifest_zenodo7013610_proposed.csv`](../../data/metadata/site_manifest_zenodo7013610_proposed.csv) *(existing `site_manifest.csv` kept intact until Mentor approves the switch)*.

---

## 1. Proposed Dataset Scope (Open-Licensed, 6 Balanced Sites)

### Primary Recommendation: `zenodo.7013610` (`Inst 2–7` = 6 Sites, `268` Patients)
- **Dataset:** *Cross-institution Male Pelvic Structures* ([DOI: `10.5281/zenodo.7013610`](https://doi.org/10.5281/zenodo.7013610), `open`, **`CC BY 4.0`**; Li et al., 2022, [`arXiv:2209.05160`](https://arxiv.org/abs/2209.05160)).
- **Archive integrity (outside Git on Drive):** `data.zip` (`3.29 GB`) + `institution.txt` + `trial.txt` → **`589 / 589` clean paired volumes** (excluding `__MACOSX/data/._*`).
- **Balanced 6-site selection (`Inst 2–7`):** `45, 74, 82, 24, 24, 19` (`268` patients total) — avoids `Inst 1`’s `321`-case skew (`INDEX` 7 + `SmartTarget` 86 + `PICTURE` 203 + `PROMISE12` subset 25). Explicit `institution.txt` gives exact site provenance (no guessing).
- **Internal duplicate check:** `0` duplicates found between `Inst 2` (`Prostate-3T`) and `Inst 5/6/7` (`PROMISE12`) at normalized mid-slice Pearson `corr >= 0.85`.
- **Optional additions (if Mentor requests):**
  - `Inst 1` as a capped 7th site (321 available).
  - **Krakow / Ultragen** ([`zenodo.7676958`](https://doi.org/10.5281/zenodo.7676958), `open`, **`CC BY 4.0`**, `114` `.tiff` pairs, zero Radboud overlap) as an optional external test site. *(Note: official Zenodo description cites *J. Clin. Med.* 2023 `10.3390/jcm12082836` and *Appl. Sci.* 2023 `10.3390/app13179871` — not *Cancers* 2023.)*
  - **BWH** (`QIN-PROSTATE-Repeatability`, TCIA, [`10.7937/K9/TCIA.2018.MR1CKGND`](https://doi.org/10.7937/K9/TCIA.2018.MR1CKGND), `CC BY 4.0`, `15` patients / `90` DICOM SEG) audited on Drive as a secondary backup.

### Why Raw `PROMISE12` + `RUNMC` + `BMC` + `I2CVB` + `SAML` Were Superseded
1. **No masks in raw TCIA downloads:** Audited raw `RUNMC` (`1,258` files) and `BMC` (`24,649` files) folders both have **`0` segmentation masks**.
2. **12 exact pixel-for-pixel Radboud duplicates:** Normalized mid-slice Pearson correlation across `50` raw `PROMISE12` cases vs. `64` raw `RUNMC` (`Prostate-3T`) series found **12 exact duplicates (`mid_slice_corr = 1.0`)**: `Case13–25` (excl. `Case16`) matched `Prostate3T-01-0001..0019` (`Case16` also sits inside the Radboud block with `[320, 320, 20]` / `[0.625, 0.625, 3.6] mm`).
3. **No site-ID CSV inside `PROMISE12` `training_data.zip`** (`Case00..Case49` cannot be mapped to `UCL`/`BIDMC`/`HK` without external guesswork).

### Explicitly Excluded Candidates (Do Not Use)
| Dataset | Reason Excluded |
| :--- | :--- |
| **`I2CVB`** (`zenodo.162228` / `162231`) | `restricted`, `files=0`, blank `access_conditions`, `.tar.gz` returns `404`. |
| **`SAML` Google Drive bundle** (`Processed_data_nii.zip`) | No standalone license stated on project page or README; contains restricted `I2CVB`. |
| **`Prostate158`** (`zenodo.6481141`) | Open download, **but `license: None`** (no license stated via Zenodo API). |
| **`MSD Task05_Prostate`** & **`PROSTATEx` / `ProstateZones`** | Radboud origin — same overlap risk as `RUNMC` / `PROMISE12`. |
| **`UDE-prostate`** (`zenodo.12817071`) | `other-open`, `9.95 GB` across 40 zips — heavier/less standard than `zenodo.7013610`. |

---

## 2. Exact Per-Site Split Comparison (`Inst 2–7`, `268` Patients)

Split seed (`--seed 42`) is kept strictly separate from model training seeds (`>= 3`).

| Site (`institution.txt`) | Source Study | Total | `70/15/15` (Train/Val/Test) | `60/20/20` *(Recommended)* |
| :--- | :--- | ---: | :---: | :---: |
| **`INST2_PROSTATE3T`** (`Inst 2`) | TCIA `Prostate-3T` (`RUNMC`, trial 4) | 45 | `31 / 7 / 7` | **`27 / 9 / 9`** |
| **`INST3_PROSTATEDX`** (`Inst 3`) | TCIA `PROSTATE-DIAGNOSIS` (`BMC`, trial 6) | 74 | `52 / 11 / 11` | **`44 / 15 / 15`** |
| **`INST4_PMRIDB`** (`Inst 4`) | Prostate MR Image Database (trial 7) | 82 | `58 / 12 / 12` | **`50 / 16 / 16`** |
| **`INST5_PROMISE12`** (`Inst 5`) | `PROMISE12` site (trial 5) | 24 | `17 / 4 / 3` | **`14 / 5 / 5`** |
| **`INST6_PROMISE12`** (`Inst 6`) | `PROMISE12` site (trial 5) | 24 | `17 / 4 / 3` | **`14 / 5 / 5`** |
| **`INST7_PROMISE12`** (`Inst 7`) | `PROMISE12` site (trial 5) | 19 | `13 / 3 / 3` | **`11 / 4 / 4`** |
| **Total (`Inst 2–7`)** | **6 open `CC BY 4.0` sites** | **268** | `188 / 41 / 39` *(min `n_test = 3`)* | **`160 / 54 / 54`** *(min `n_test = 4`)* |

- **`60/20/20` *(recommended if single fixed split)*:** Eliminates `n_test = 2` (raising smallest `n_test` from `2` to `4`) and strengthens validation loss stability for `loss_weighted` without requiring `5×` GPU runs.
- **`5-fold patient-level CV`:** Use only if Day 6 GPU profiling shows `5×` compute budget fits comfortably within Days 8–12.

---

## 3. Whole-Gland Mask & Preprocessing Rules

- **Whole-gland binary target (`zenodo.7013610`):** **`((mask == 4) | (mask == 5)).astype(np.uint8)`**.
- **Verified visual label swap (checked on `001000`, slice 23; overlay kept outside Git):**
  - **Class `4` (outer crescent):** **Peripheral Zone (PZ)**, wrapping posteriorly/laterally anterior to the rectum. *(The Zenodo text description swaps class `4` as "transition zone" — document the actual visual anatomy!)*
  - **Class `5` (inner round core):** **Central Gland / Transition Zone (CG/TZ)**, nested inside Class `4`.
  - Voxel counts (`001000`): slice 23 → `class 4 = 760`, `class 5 = 744`; full 3D → `class 4 = 14,251`, `class 5 = 9,779` (`ratio 5/4 = 0.69`), total **`24,030` voxels** (`~48.06 mL` at `1×1×2 mm³`, zero bleed into rectum/bladder/bone).
- **macOS archive filtering:** When reading `data.zip`, always filter to `m.startswith("data/") and m.endswith(".nii") and "/._" not in m` (skips `__MACOSX/data/._*` metadata files).
- **Explicit per-volume spacing handling:** `Inst 7` sample `005050` is `(512, 512, 50)` at **`[0.273, 0.273, 2.2] mm`**, whereas `Inst 1–6` samples are `120–199` at `[1.0, 1.0, 2.0] mm`. Inspect **every** volume header and resample explicitly in `src/data/`.
- **Strict patient-level ordering:** Split **by 3D patient/volume ID strictly BEFORE** 2D slice extraction, z-axis clipping, cropping, intensity normalization, or augmentation ([Yagis et al., 2021](https://doi.org/10.1038/s41598-021-01681-w); [REFORMS, 2024](https://doi.org/10.1126/sciadv.adk3452)). Fit any dataset-level stats strictly inside `train`.

---

## 4. 6-Point Leakage-Check Protocol (Run Before Day 8 Split Freeze)

1. **Pre-sliced filename rejection:** Enforced in `scripts/create_splits.py` (PR #20, exit code `2` on `_slice\d+`, `_slc\d+`, `_z\d+`).
2. **Disjoint patient IDs:** Assert `train ∩ val ∩ test = ∅` inside every site **and** zero identical `case_id` across sites (supported via `--institution-map` in `scripts/create_splits.py`).
3. **Full all-pairs duplicate scan:** Extend our `0`-hit check (`Inst 2` vs. `Inst 5/6/7`, `corr >= 0.85`) to **all 589 volumes** in `data.zip` (hash + normalized mid-slice correlation).
4. **Full header & mask audit:** Check readability, non-empty `4 ∪ 5` target masks, min/max voxel spacing, and dimensions across all `589` volumes (raw JSON audit outside Git; summary table in repo).
5. **Institution provenance documentation:** Confirm whether `Inst 5/6/7` hospital identities can be verified from upstream records; if not, report them transparently as anonymized `PROMISE12` sites (`Site D/E/F`).
6. **Test-set lock:** Keep `test` splits sealed until after the Day 7 (Gate 2) freeze.

---

## 5. `src/data/` Loader Interface Contract (for I3 & I4 on Day 8/9)

- Yields **2D axial slices** resized/normalized to **I3's chosen Day 6 VRAM-safe resolution & normalization**, carrying explicit `patient_id` and `site_id` metadata on every sample.
- Provides deterministic grouping/reconstruction from 2D slice predictions back to **3D patient volumes** for I4's primary **3D patient Dice** and optional **`HD95`** (per [`docs/intern14/day3_metric_definitions.md`](../intern14/day3_metric_definitions.md)).
- **Krakow `.tiff` warning:** Header reports `spacing = (0.625, 0.625, 1.0)` — `z = 1.0` looks like a TIFF default. Do **not** compute 3D `HD95` in mm on Krakow until slice thickness is verified from the original publications (`10.3390/jcm12082836` / `10.3390/app13179871`).

---

## 6. Optional `LOSO` Generalization Check

`scripts/create_splits.py` already emits `loso_folds.json` (6 leave-one-site-out folds). Treat `LOSO` strictly as a **secondary** cross-site generalization check only if GPU budget remains after primary in-domain comparisons (`fedavg_lora`, `qffl_lora`, `loss_weighted`, `ffa_lora`).

---

## 7. Open Items for Day 7 (Gate 2) Freeze

1. **`Inst 2–7` (6 sites, `268` patients)** vs. `Inst 1–7` (7 sites, with `Inst 1` capped/uncapped) — and whether **Krakow** is added as an external test site.
2. **Split scheme:** **`60/20/20`** (recommended fixed split) vs. `70/15/15` vs. `5-fold patient-level CV`.
3. **I3 handoff:** Final target input resolution, normalization, prompt format, and LoRA block placement (tracked in **Issue #18** / **PR #19**).
