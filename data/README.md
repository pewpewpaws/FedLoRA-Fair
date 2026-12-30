# Prostate MRI Multi-Site Dataset Guide

FedLoRA-Fair uses **6 open-licensed (`CC BY 4.0`) T2-weighted prostate MRI sites** from **`zenodo.7013610` (*Cross-institution Male Pelvic Structures*, `Inst 2–7`, `268` patients total)** with **`60/20/20` patient-level splits** (`160 / 54 / 54`, `min n_test = 4`, split seed `42`).

> **Gate 2 Mentor Approval (`2026-12-30`):** Approved resolution for **Issues [#13](https://github.com/pewpewpaws/FedLoRA-Fair/issues/13) and [#17](https://github.com/pewpewpaws/FedLoRA-Fair/issues/17)**.
> - Legacy 6-site bundle (`RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, `HK` = `116` cases) and the unstated-license `SAML` Google Drive zip are **superseded / excluded** (restricted `I2CVB`, `0` masks in raw TCIA downloads, `12` exact pixel-identical Radboud duplicates between raw `PROMISE12` & `RUNMC`, and `n_test = 2` under `70/15/15`).
> - Do **not** commit MRI volumes, masks, or archives to Git. Keep raw downloads outside Git (both `data/raw/` and `data/processed/` are ignored by `.gitignore`).
> - Review verified DOIs, licenses, and BibTeX citations in [`CITATIONS.md`](CITATIONS.md).

---

## Active 6 Open-Licensed Sites (`zenodo.7013610`, `Inst 2–7`)

| Site Code | Domain | Institution / Source | Trial | Patients | `60/20/20` Split (Train / Val / Test) | License | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`INST2_PROSTATE3T`** | A | Institution 2 (TCIA `Prostate-3T` / `RUNMC`) | 4 | 45 | `27 / 9 / 9` | `CC BY 4.0` | Approved (`2026-12-30`) — Day 8 full header audit pending |
| **`INST3_PROSTATEDX`** | B | Institution 3 (TCIA `PROSTATE-DIAGNOSIS` / `BMC`) | 6 | 74 | `44 / 15 / 15` | `CC BY 4.0` | Approved (`2026-12-30`) — Day 8 full header audit pending |
| **`INST4_PMRIDB`** | C | Institution 4 (Prostate MR Image Database) | 7 | 82 | `50 / 16 / 16` | `CC BY 4.0` | Approved (`2026-12-30`) — Day 8 full header audit pending |
| **`INST5_PROMISE12`** | D | Institution 5 (`PROMISE12` subset) | 5 | 24 | `14 / 5 / 5` | `CC BY 4.0` | Approved (`2026-12-30`) — Day 8 full header audit pending |
| **`INST6_PROMISE12`** | E | Institution 6 (`PROMISE12` subset) | 5 | 24 | `14 / 5 / 5` | `CC BY 4.0` | Approved (`2026-12-30`) — Day 8 full header audit pending |
| **`INST7_PROMISE12`** | F | Institution 7 (`PROMISE12` subset) | 5 | 19 | `11 / 4 / 4` | `CC BY 4.0` | Approved (`2026-12-30`) — resample `[0.273, 0.273, 2.2] mm` explicitly |
| **Total (`Inst 2–7`)** | — | **6 balanced open sites** | — | **268** | **`160 / 54 / 54`** *(min `n_test = 4`)* | `CC BY 4.0` | Machine-readable: [`metadata/site_manifest.csv`](metadata/site_manifest.csv) |

*(Optional sites tracked in `site_manifest.csv` but excluded from the core 6-site benchmark: `INST1_UCL_OPT` — 321 patients; `KRAKOW_EXT` `zenodo.7676958` — 114 `.tiff` pairs, verify `z=1.0` before computing `HD95` in mm.)*

---

## Primary Download Source & Mask Convention

- **Archive:** `zenodo.7013610` (`data.zip`, `3.29 GB` + `institution.txt` + `trial.txt`) — https://doi.org/10.5281/zenodo.7013610 (`https://zenodo.org/records/7013610`)
- **macOS metadata filter:** Ignore `__MACOSX/data/._*` files when extracting or scanning.
- **Whole-gland binary mask rule:** `((mask == 4) | (mask == 5)).astype(np.uint8)` (verified visually on sample `001000` slice 23: class `4` = outer peripheral zone, class `5` = inner central/transition zone; Zenodo text swaps class `4`'s label).
- **Spacing note:** `Inst 7` sample `005050` is `(512, 512, 50)` at `[0.273, 0.273, 2.2] mm`, whereas `Inst 1–6` samples are `[1.0, 1.0, 2.0] mm`. Inspect every volume header and resample explicitly in `src/data/`.

---

## Split & Leakage Scripts

Default ratios in `scripts/create_splits.py` are **`0.60 / 0.20 / 0.20`** with an automatic warning when any non-empty site has `n_test < 4` (and optional `--min-test-cases 4` hard guard):

```bash
# Generate deterministic patient-level 60/20/20 splits + LOSO folds for Inst 2–7
python3 scripts/create_splits.py \
  --data-dir /path/to/zenodo7013610/data \
  --institution-map /path/to/zenodo7013610/institution.txt \
  --include-institutions 2,3,4,5,6,7 \
  --min-test-cases 4 \
  --seed 42
```

Full split and leakage-check protocol: [`../docs/intern12/day5_split_and_leakage_plan.md`](../docs/intern12/day5_split_and_leakage_plan.md).

## Day 8 Pre-Freeze Verification Checklist (Intern 12)
- [x] Approve 6 open `CC BY 4.0` sites (`zenodo.7013610` `Inst 2–7`, `268` patients) & `60/20/20` split scheme (**Issues #13 & #17**, `2026-12-30`).
- [x] Switch active `data/metadata/site_manifest.csv` and `scripts/create_splits.py` defaults to `60/20/20` with `--min-test-cases` & pre-sliced guards.
- [ ] Run full **all-pairs duplicate scan** (hash + mid-slice correlation) and header/spacing/mask audit across all **`589`** volumes in `data.zip`.
- [ ] Freeze `data/splits/` (`split_version: "v1-frozen-d08"`, seed `42`) with zero overlap.
- [ ] Align `src/data/` loader resolution & normalization with I3's Day 8 `E0` memory sweep (**Issue #18**).
