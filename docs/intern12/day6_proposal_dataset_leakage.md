# Day 6 — Proposal Draft v1: Dataset & Leakage Plan (Intern 12 / I2)

- **Author / Role:** Sidhardh (`@sidhardh752-rgb`) — **Intern 12 / I2 (Data & Splits, Week 1 Secretary, Team 1)**
- **Date:** Day 6 (`2026-12-30`)
- **Status:** **Proposal Draft v1 (pre-freeze)** — pending team cross-review and **Day 7 (Gate 2)** plan freeze.
- **Companion Day 5 spec:** [`day5_split_and_leakage_plan.md`](day5_split_and_leakage_plan.md) · [`day3_license_and_case_log.md`](day3_license_and_case_log.md) · [`day2_data_paper_notes.md`](day2_data_paper_notes.md)
- **Companion Proposal Draft v1 sections (merged on `main`):**
  - **I1 (Abstract, Problem, Literature, Gap, Hypothesis & Method):** [`../intern11/day6_proposal_research_methods.md`](../intern11/day6_proposal_research_methods.md)
  - **I3 (SAM-LoRA Architecture & Federated Data Flow):** [`../intern13/day5_architecture_intern13.md`](../intern13/day5_architecture_intern13.md) · [`../intern13/day4_gate1_memory_intern13.md`](../intern13/day4_gate1_memory_intern13.md)
  - **I4 (Metrics, Experiment Plan, GPU-Hour Formula, Limitations & Risks):** [`../intern14/day6_proposal_eval_risks.md`](../intern14/day6_proposal_eval_risks.md) · [`../intern14/day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md)
- **Related data & metadata files:** [`../../data/CITATIONS.md`](../../data/CITATIONS.md) · [`../../data/metadata/site_manifest_zenodo7013610_proposed.csv`](../../data/metadata/site_manifest_zenodo7013610_proposed.csv) · [`../../scripts/create_splits.py`](../../scripts/create_splits.py)
- **Open Gate 1–2 blocker issues:** [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) (small `n_test` & Radboud overlap), [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17) (`I2CVB` restricted / 6 open-licensed sites), [#18](https://github.com/pewpewpaws/FedLoRA-Fair/issues/18) (`8,192 MB` peak training VRAM proof)

> **Pre-Day-7 & honesty notice:** This section is a **proposal draft** prepared before the Day 7 (Gate 2) freeze. **No final splits have been generated, no real MRI training has run, and no held-out test split has been accessed.** All dataset choices, split ratios, and preprocessing settings below are **proposed candidates** pending Mentor sign-off. Raw MRI scans, masks, zips, and patient PNG overlays are strictly excluded from Git (`.gitignore`).

---

## 1. Dataset Selection & Provenance *(Proposal Draft v1)*

### 1.1 Proposed Primary Cohort: `zenodo.7013610` (`Inst 2–7` = 6 Balanced Open Sites)

To satisfy both hard project constraints (**open-licensed data only** and **6 clinical sites**, [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)) while eliminating severe sample-size noise and cross-archive duplication ([Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13)), we propose **replacing** the legacy 6-site setup (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK`) with ***Cross-institution Male Pelvic Structures*** ([`DOI: 10.5281/zenodo.7013610`](https://doi.org/10.5281/zenodo.7013610), `open`, **`CC BY 4.0`**; Li et al., 2022, [`arXiv:2209.05160`](https://arxiv.org/abs/2209.05160)).

The archive (`data.zip`, `3.29 GB` outside Git) provides **`589 / 589` clean paired 3D T2-weighted MRI volumes and multi-structure NIfTI masks** (after excluding macOS `__MACOSX/data/._*` metadata files), accompanied by explicit `institution.txt` and `trial.txt` provenance files. Selecting **`Inst 2–7`** yields **6 balanced, open-licensed sites (`268` patients total)** while omitting `Inst 1`'s `321`-case skew (`INDEX` 7, `SmartTarget` 86, `PICTURE` 203, `PROMISE12` subset 25):

| Site Key (`institution.txt`) | Domain | Source Study (per Zenodo desc.) | Total Patients | Sample Shape / Spacing (mm) | Access / License |
| :--- | :---: | :--- | ---: | :--- | :--- |
| **`INST2_PROSTATE3T`** (`Inst 2`) | A | TCIA `Prostate-3T` (`RUNMC`, trial 4) | **45** | `(199, 199, 41)` / `[1.0, 1.0, 2.0]` | Open, `CC BY 4.0` |
| **`INST3_PROSTATEDX`** (`Inst 3`) | B | TCIA `PROSTATE-DIAGNOSIS` (`BMC`, trial 6) | **74** | `(160, 160, 47)` / `[1.0, 1.0, 2.0]` | Open, `CC BY 4.0` |
| **`INST4_PMRIDB`** (`Inst 4`) | C | Prostate MR Image Database (trial 7) | **82** | `(120, 120, 39)` / `[1.0, 1.0, 2.0]` | Open, `CC BY 4.0` |
| **`INST5_PROMISE12`** (`Inst 5`) | D | `PROMISE12` site (trial 5, anonymized) | **24** | `(199, 199, 41)` / `[1.0, 1.0, 2.0]` | Open, `CC BY 4.0` |
| **`INST6_PROMISE12`** (`Inst 6`) | E | `PROMISE12` site (trial 5, anonymized) | **24** | `(199, 199, 34)` / `[1.0, 1.0, 2.0]` | Open, `CC BY 4.0` |
| **`INST7_PROMISE12`** (`Inst 7`) | F | `PROMISE12` site (trial 5, anonymized) | **19** | `(512, 512, 50)` / **`[0.273, 0.273, 2.2]`** | Open, `CC BY 4.0` |
| **Total (`Inst 2–7`)** | **6 sites** | **All open-licensed** | **268** | Full 589-vol header audit pending (pre-Day 8) | **`CC BY 4.0`** |

- **Optional external / backup sites (both `CC BY 4.0`, zero Radboud overlap):**
  - **Krakow / Ultragen** ([`zenodo.7676958`](https://doi.org/10.5281/zenodo.7676958), `114` `.tiff` pairs; cite *J. Clin. Med.* 2023 [`10.3390/jcm12082836`](https://doi.org/10.3390/jcm12082836) and *Appl. Sci.* 2023 [`10.3390/app13179871`](https://doi.org/10.3390/app13179871)). `.tiff` headers report `z = 1.0`, likely a default — **do not compute 3D `HD95` in mm** on Krakow until true slice thickness is verified.
  - **BWH `QIN-PROSTATE-Repeatability`** (TCIA, [`10.7937/K9/TCIA.2018.MR1CKGND`](https://doi.org/10.7937/K9/TCIA.2018.MR1CKGND), `15` patients / `90` `DICOM SEG`; Fedorov et al., *Sci. Data* 2018 [`10.1038/sdata.2018.281`](https://doi.org/10.1038/sdata.2018.281)).

### 1.2 Why Legacy / Alternate Datasets Were Superseded or Excluded

Direct verification across live APIs and local downloads eliminated every candidate that violated open-licensing, completeness, or zero-overlap requirements:

| Dataset | Verified Issue | Decision |
| :--- | :--- | :--- |
| **`I2CVB`** (`zenodo.162228` / `162231`) | `access_right: restricted`, `files = 0`, blank `access_conditions`; direct `.tar.gz` returns `404`. | **Excluded** ([Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)) |
| **`SAML` Google Drive bundle** (`Processed_data_nii.zip`, `1.5 GB`) | **No standalone redistribution license** stated on project page or GitHub README; redistributes restricted `I2CVB`. | **Excluded** |
| **Raw `RUNMC` + `BMC` (TCIA)** | Audited local folders contain `0` segmentation masks (`1,258` and `24,649` files respectively). | **Superseded** by `zenodo.7013610` |
| **Raw `PROMISE12` (`zenodo.8026660`)** | `50/50` paired binary `.mhd/.raw` volumes, **but** no site-ID CSV (`Case00..Case49`) and **12 exact pixel-for-pixel Radboud duplicates (`mid_slice_corr = 1.0`)** vs. `RUNMC` (`Case13–25` excl. `Case16`; `Case16` shares Radboud `[320, 320, 20]` / `[0.625, 0.625, 3.6] mm`). | **Superseded** by `zenodo.7013610` |
| **`Prostate158`** (`zenodo.6481141`) | Open download, **but `license: None`** via Zenodo API. | **Excluded** |
| **`MSD Task05` / `PROSTATEx`** | Radboud origin — same overlap risk with `RUNMC` / `PROMISE12`. | **Excluded** |
| **`UDE-prostate`** (`zenodo.12817071`) | `other-open`, `9.95 GB` across `40` DICOM+MITK zips — heavier and less standard than `zenodo.7013610`. | **Not used** |

---

## 2. Target Mask Definition & Preprocessing Rules

- **Binary whole-gland prostate target (`zenodo.7013610`):**
  $$M_{\text{wg}} = \mathbf{1}\bigl[(M = 4) \lor (M = 5)\bigr] \in \{0, 1\}$$
  - **Verified visual label-swap note (`001000`, slice 23; overlay kept outside Git):** Class `4` (red outer crescent) is the **Peripheral Zone (PZ)** anterior to the rectum, and Class `5` (cyan inner core) is the **Central Gland / Transition Zone (CG/TZ)**. The Zenodo text description swaps Class `4` as "transition zone" — always report actual visual anatomy. Full 3D count on `001000`: `class 4 = 14,251`, `class 5 = 9,779`, union = `24,030` voxels (`~48.06 mL` at `1×1×2 mm³`, zero bleed into rectum/bladder/bone).
- **Archive & geometry safeguards:**
  - Skip `__MACOSX/` and `._*` files when reading `data.zip` (enforced in `scripts/create_splits.py --institution-map`).
  - Resample every volume explicitly using its own NIfTI header — **`Inst 7` sample `005050` is `(512, 512, 50)` at `[0.273, 0.273, 2.2] mm`**, not `[1.0, 1.0, 2.0] mm`.
  - Keep **nearest-neighbor** interpolation for binary masks and **exclude padded pixels** from segmentation loss (matching I3's [`day5_architecture_intern13.md`](../intern13/day5_architecture_intern13.md) §1.2).
- **Preprocessing isolation (`REFORMS`, 2024):** Any dataset-level normalization or clipping statistics (if not fixed per-slice to SAM's `[0, 255]` range) must be computed **strictly on the `train` split**, never across `train + val + test`.

---

## 3. Patient-Level Split Strategy *(Proposed for Day 7 Freeze)*

All splits are generated deterministically by **3D patient/volume ID** *within each site* using `scripts/create_splits.py --institution-map institution.txt --include-institutions 2,3,4,5,6,7 --seed 42` (split seed kept separate from model training seeds `>= 3`). No clinical or imaging stratification is currently applied because `zenodo.7013610` provides only `institution.txt` and `trial.txt`; a post-split balance check on prostate volume (`4 ∪ 5`), slice count, and voxel spacing will be logged on Day 8.

| Site | Total | `70/15/15` (Train/Val/Test) | **`60/20/20` *(Recommended Fixed Split)*** |
| :--- | ---: | :---: | :---: |
| `INST2_PROSTATE3T` | 45 | `31 / 7 / 7` | **`27 / 9 / 9`** |
| `INST3_PROSTATEDX` | 74 | `52 / 11 / 11` | **`44 / 15 / 15`** |
| `INST4_PMRIDB` | 82 | `58 / 12 / 12` | **`50 / 16 / 16`** |
| `INST5_PROMISE12` | 24 | `17 / 4 / 3` | **`14 / 5 / 5`** |
| `INST6_PROMISE12` | 24 | `17 / 4 / 3` | **`14 / 5 / 5`** |
| `INST7_PROMISE12` | 19 | `13 / 3 / 3` | **`11 / 4 / 4`** |
| **Total (`Inst 2–7`)** | **268** | `188 / 41 / 39` (`min n_test = 3`) | **`160 / 54 / 54`** (**`min n_test = 4`**) |

- **Why `60/20/20` is recommended over `70/15/15`:** Eliminates the legacy `n_test = 2` failure mode ([Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13)) and gives `4–5` validation patients on the smallest sites to stabilize `loss_weighted`'s per-round validation loss — without requiring the `5×` GPU budget of `5-fold CV`. *(If Day 8 throughput `t_step` permits `5×` compute, `5-fold patient-level CV` remains the stronger statistical option.)*
- **Secondary check:** `scripts/create_splits.py` also outputs `loso_folds.json` (6 leave-one-site-out folds), reserved strictly as an optional secondary generalization check.
- **Implication for Gate 1/2 honesty:** Even with `n_test = 4–16` per site, patient-level bootstrap 95% CIs will still be wide (El Jurdi et al., 2025; `day6_proposal_eval_risks.md` §4); `n_test,k` must appear beside every reported score.

---

## 4. Leakage-Check Protocol & Automated Guards

Because `SAM ViT-B` operates on **2D axial slices**, adjacent slices from the same patient share near-identical anatomy; splitting after slicing causes severe leakage and inflated Dice ([Yagis et al., 2021](https://doi.org/10.1038/s41598-021-01681-w); [REFORMS, 2024](https://doi.org/10.1126/sciadv.adk3452)). Our pipeline enforces **six mandatory checks** before freezing `split_version: "v1-frozen-d08"` on Day 8:

| # | Leakage / Integrity Check | Status Today | Execution Gate |
| :-: | :--- | :--- | :--- |
| 1 | **Pre-sliced 2D filename guard** (rejects `_slice\d+`, `_slc\d+`, `_z\d+`, exit code `2`) | **Implemented & tested** (`scripts/create_splits.py`) | Automated on every split run |
| 2 | **Zero patient-ID overlap** within any site (`train ∩ val ∩ test = ∅`) and across all sites | **Implemented** (`create_splits.py` cross-site duplicate warning) | Automated + Day 8 leakage report |
| 3 | **All-pairs cross-site duplicate scan** (file hash + normalized mid-slice Pearson `corr >= 0.85`) | Partial: **`0` dups** on `Inst 2` vs. `Inst 5/6/7` | Extend to **all 589 volumes** before Day 8 freeze |
| 4 | **Full header & mask audit** (readability, non-empty `4 ∪ 5` target masks, min/max voxel spacing & dimensions, zero corrupted files) | Sampled 1 case/inst + `001000` visual check | Complete all **589 volumes** before Day 8; gates `HD95` |
| 5 | **Site provenance & anonymization** | `Inst 2–4` documented; `Inst 5–7` anonymized `PROMISE12` | Confirm or report as `Site D/E/F` in final paper |
| 6 | **Strict test-set sealing** (`is_test_eval: false` for all `day < 7` runs; test split never touches weighting, early stopping, or tuning) | **Enforced** by `scripts/validate_logs.py` | Continuous through Gate 2 & training |

---

## 5. `src/data/` Interface Contract & Cross-Role Dependencies

Aligned with I3 ([`day5_architecture_intern13.md`](../intern13/day5_architecture_intern13.md) §1.2) and I4 ([`day5_analysis_plan_v1.md`](../intern14/day5_analysis_plan_v1.md)):

- **Inputs (Day 8–9):** Frozen manifest (`data/splits/in_domain_seed42.json`, `split_version: "v1-frozen-d08"`), `data.zip` outside Git (Drive/local `D:\`), and I3's frozen target resolution, intensity clipping/mapping, and prompt policy.
- **Per-sample outputs (local to site — never sent to server):** `image` (`[3, H, W]`, fixed mapping), `mask` (`[1, H, W]` or `[H, W]`, binary `4 ∪ 5`, nearest-neighbor aligned), `valid_mask` (excludes border padding from loss), and metadata `{site_id, patient_id, slice_index, orig_shape, spacing_mm, inverse_transform}`.
- **3D reconstruction for evaluation (I4):** Deterministic stacking of slice predictions by `(site_id, patient_id, slice_index)` back into original 3D volume geometry before thresholding and computing **3D patient Dice** (no smoothing) and conditional **`HD95` (mm)**.

---

## 6. Dataset-Specific Risks & Open Items for Day 7 (Gate 2) Freeze

*(Cross-referenced to I4's risk table [`day6_proposal_eval_risks.md`](../intern14/day6_proposal_eval_risks.md) §5: `R2`, `R3`, `R4`.)*

1. **Mentor sign-off on primary dataset (`R2`, Issue #17):** Lock **`zenodo.7013610` `Inst 2–7` (`CC BY 4.0`, 6 sites, `268` patients)** vs. `Inst 1–7` (7 sites, `Inst 1` capped/uncapped) and whether **Krakow** is included as an external test site.
2. **Mentor sign-off on split scheme (`R3`, Issue #13):** Lock **`60/20/20`** *(recommended fixed split)* vs. `70/15/15` vs. `5-fold patient-level CV` (contingent on Day 8 `t_step`).
3. **Full 589-volume pre-freeze audit (`R4`):** Execute all-pairs duplicate correlation/hash check, empty-mask check, and per-site min/max spacing table (determines whether `HD95` is included for all 6 sites).
4. **I3 handoff (Issue #18):** Confirm final input resolution, intensity normalization, padding convention, and prompt policy before building `src/data/` on Day 8/9.
5. **Cross-team draft review (Day 6 requirement: ≥ 5 comments on another team's draft):** *Pending link to another team's Proposal Draft v1.*
