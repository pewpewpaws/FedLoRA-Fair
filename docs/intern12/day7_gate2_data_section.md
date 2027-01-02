# Day 7 · Gate 2 — Finalized Data Section & Week 1 Secretary Handover (Intern 12 / I2)

- **Author / Role:** Sidhardh (`@sidhardh752-rgb`) — **Intern 12 / I2 (Data & Splits, Week 1 Secretary, Team 1)**
- **Date:** Day 7 (Gate 2 finalized `2027-01-02`, incorporating Mentor approval recorded **`2026-12-30`** on [Issue #13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [Issue #17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17))
- **Status:** **Finalized Section 8 (Datasets & Licences) for the 13-section frozen proposal** (supersedes draft wording in `day6_proposal_dataset_leakage.md` where Mentor decisions were still pending).
- **Stacked on:** [PR #28](https://github.com/pewpewpaws/FedLoRA-Fair/pull/28) (`fix/issues-13-17-18-prep`), which activates `zenodo.7013610` `Inst 2–7` in `data/metadata/site_manifest.csv`, `data/README.md`, and `scripts/create_splits.py` (`0.60 / 0.20` defaults).

---

## 1. Finalized Proposal Section 8 — Datasets, Licences & Leakage Controls

### Approved Primary Cohort (`zenodo.7013610`, `Inst 2–7` = 6 Balanced Open Sites, `268` Patients)

On `2026-12-30` (Gate 2), the Mentor approved replacing the legacy multi-archive setup (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK`) with ***Cross-institution Male Pelvic Structures*** ([`DOI: 10.5281/zenodo.7013610`](https://doi.org/10.5281/zenodo.7013610), `open`, **`CC BY 4.0`**; Li et al., 2022, [`arXiv:2209.05160`](https://arxiv.org/abs/2209.05160)), selecting **`Inst 2–7`** (`268` patients, explicit `institution.txt` and `trial.txt` provenance) with deterministic **`60/20/20` patient-level splits (`160 / 54 / 54`, `min n_test = 4`, `--seed 42`)**.

| Site Key (`institution.txt`) | Domain | Source Study (per Zenodo desc.) | Total | Train (`60%`) | Val (`20%`) | Test (`20%`) | License |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `INST2_PROSTATE3T` (`Inst 2`) | A | TCIA `Prostate-3T` (`RUNMC`, trial 4) | **45** | 27 | 9 | 9 | `CC BY 4.0` |
| `INST3_PROSTATEDX` (`Inst 3`) | B | TCIA `PROSTATE-DIAGNOSIS` (`BMC`, trial 6) | **74** | 44 | 15 | 15 | `CC BY 4.0` |
| `INST4_PMRIDB` (`Inst 4`) | C | Prostate MR Image Database (trial 7) | **82** | 50 | 16 | 16 | `CC BY 4.0` |
| `INST5_PROMISE12` (`Inst 5`) | D | `PROMISE12` site (trial 5, anonymized) | **24** | 14 | 5 | 5 | `CC BY 4.0` |
| `INST6_PROMISE12` (`Inst 6`) | E | `PROMISE12` site (trial 5, anonymized) | **24** | 14 | 5 | 5 | `CC BY 4.0` |
| `INST7_PROMISE12` (`Inst 7`) | F | `PROMISE12` site (trial 5, anonymized) | **19** | 11 | 4 | 4 | `CC BY 4.0` |
| **Total (`Inst 2–7`)** | **6 sites** | **All open-licensed** | **268** | **160** | **54** | **54** | **`CC BY 4.0`** |

- **Optional / external sites (not in primary training loop):** `INST1_UCL_OPT` (`321` cases, `CC BY 4.0`, omitted to avoid size skew), **Krakow / Ultragen** ([`zenodo.7676958`](https://doi.org/10.5281/zenodo.7676958), `114` `.tiff` pairs, `CC BY 4.0`; cite *J. Clin. Med.* 2023 `10.3390/jcm12082836` & *Appl. Sci.* 2023 `10.3390/app13179871`; verify slice thickness before any `HD95`), and **BWH `QIN-PROSTATE-Repeatability`** (`10.7937/K9/TCIA.2018.MR1CKGND`, `CC BY 4.0`, `15` patients).
- **Excluded / superseded (never used in experiments):** `I2CVB` (`restricted`, `files = 0`, `.tar.gz` `404`), `SAML` Google Drive bundle (unstated redistribution license), raw `RUNMC`/`BMC` (`0` masks), raw `PROMISE12` (no site CSV + `12` exact pixel-for-pixel Radboud duplicates vs. `RUNMC`), `Prostate158` (`license: None`), `MSD Task05`/`PROSTATEx` (Radboud overlap), and `UDE-prostate` (`9.95 GB`, `other-open`).

### Whole-Gland Mask & Data-Integrity Rules
- **Binary whole-gland mask:** `((mask == 4) | (mask == 5)).astype(np.uint8)` — visually verified on `001000` slice 23 (Class `4` = outer Peripheral Zone crescent, Class `5` = inner Central Gland/Transition Zone core; Zenodo text swaps Class `4`'s label name).
- **Archive filtering:** Always skip `__MACOSX/` and `._*` metadata entries when reading `data.zip`.
- **Per-volume geometry:** Use each volume's own NIfTI header (e.g., `Inst 7` sample `005050` is `[0.273, 0.273, 2.2] mm`, not `[1.0, 1.0, 2.0] mm`). Use nearest-neighbor interpolation for masks and exclude padded pixels from loss.
- **No patient leakage:** Split strictly by 3D patient/volume ID *before* 2D slicing, cropping, normalization, or augmentation (`Yagis et al., 2021`; `REFORMS, 2024`). Pre-Day-7 runs enforced `is_test_eval: false`; test splits remain sealed until post-Day-7 evaluation.

---

## 2. Gate 2 (Afternoon) 5-Minute Update — Talking Points
1. **Issues #13 & #17 resolved (Mentor approved `2026-12-30`):** Primary cohort is locked to `zenodo.7013610` `Inst 2–7` (`268` patients, `CC BY 4.0`, `60/20/20`, `min n_test = 4`). Zero restricted or unlicensed archives used.
2. **Legacy audit confirmed why switching was essential:** Raw `RUNMC`/`BMC` had `0` masks; raw `PROMISE12` had no site CSV and `12` exact Radboud pixel duplicates (`corr = 1.0`).
3. **Day 8 execution ready:** Downloading `zenodo.7013610` (`data.zip`, `3.14 GiB`, MD5-verified) to `D:\FedLoRA-Fair-Data\raw\UCL_7013610\` to run the full 589-volume audit, freeze `data/splits/` (JSON + CSV), and publish the Day 8 zero-overlap leakage report.

---

## 3. Week 1 → Week 2 Secretary Handover (`I2 → I3`, Effective Day 8)

Per the 14-day plan, **Intern 13 (Hidayath)** takes over the **task board (`docs/shared/task_board.md`)** and daily team summary in Week 2.

| Handover Item | Status / Link |
| :--- | :--- |
| **Merged foundation on `main` (`d51b65e`)** | PRs `#1–#4`, `#7–#8`, `#10–#12`, `#14`, `#16`, `#19–#26` |
| **Open PRs to reconcile / merge** | PR `#28` (Gate 2 defaults + memcheck), PR `#29` (I2 Day 6 draft), PR `#30` (I3 Day 6), PR `#31` (I3 Day 7), PR `#35` (I3 Day 8 memory benchmark), plus this Day 7–9 PR |
| **Open Issues** | `#13` & `#17` (Mentor approved `2026-12-30`; auto-close when PR `#28` merges), `#18` (open pending Day 8 E0 GPU logs), `#32–#34` (Day 8 GPU booking issues) |
| **Dataset storage (outside Git)** | `D:\FedLoRA-Fair-Data\raw\UCL_7013610\` (`institution.txt`, `trial.txt`, `data.zip` — zero raw data in Git) |
| **Remaining I2 Day 8–9 deliverables** | Full 589-volume audit, frozen `data/splits/*.csv` + `*.json`, `day8_leakage_report.md`, `day9_loader_and_scan_check.md` |
| **Unresolved Day 6 cross-team review** | `>= 5` comments on another team's Proposal Draft v1 (pending link from course organizers) |
