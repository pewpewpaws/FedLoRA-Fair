# Day 2 — Data & Splits Paper Notes (Intern 12)

- **Author / Role:** Sidhardh — Intern 12 (Data & Splits, Week 1 Secretary, Team 1)
- **Date:** Day 2 (synced from [FedLoRA-Fair Google Doc diary](https://docs.google.com/document/d/1O3f-zOtphZTduN8kPuZCDponlVIrKgpBAnE5oAQ_J8Y/edit?tab=t.29ckmqw1bool) on `2026-12-27`)
- **Verification note:** All titles, author lists, years, venues, DOIs, and arXiv IDs were verified directly against **arXiv API** and **Crossref**. Exact benchmark scores are not copied unless read directly from the paper PDF.
- **Shared table:** [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md) (Rows **12–15** added for the 4 papers not yet in the table; `FLAP-SAM` is cross-referenced to open **PR #6** to avoid double-counting).

> **Quota:** 5 papers reviewed (**4 from 2024–2026** + 1 foundational 2021 MRI leakage paper) covering multi-site federated segmentation and data leakage.

---

## 1. FLAP-SAM — Asokan et al. (2024) *(Cross-referenced to PR #6)*

- **Full Title:** *A Federated Learning-Friendly Approach for Parameter-Efficient Fine-Tuning of SAM in 3D Segmentation*
- **Authors:** Mothilal Asokan, Joseph Geo Benjamin, Mohammad Yaqub, Karthik Nandakumar
- **Year / Venue:** 2024 (arXiv preprint, July 2024; LNCS proceedings 2025)
- **ID / Link:** [arXiv:2407.21739](https://arxiv.org/abs/2407.21739) · DOI: `10.48550/arXiv.2407.21739`
- **Summary (verified from abstract):** Combines federated learning with LoRA adapters on SAM for 3D medical image segmentation. Analyzes granular SAM components to identify layers to federate efficiently while keeping most parameters frozen, reporting ~48x lower communication cost than full fine-tuning on Fed-KiTS (~2.8x vs. SAMed), and validates on Fed-IXI and **Prostate MRI**.
- **Concrete rule for our data & splits:** Keep most SAM parameters frozen when training on small hospital cohorts (12–30 patients/site) to avoid overfitting; document exact per-site sample counts and verify whether any prostate MRI dataset preprocessing mirrors or diverges from FLAP-SAM.

---

## 2. pFedSAM — Wang et al. (2025) *(Table Row 12)*

- **Full Title:** *pFedSAM: Personalized Federated Learning of Segment Anything Model for Medical Image Segmentation*
- **Authors:** Tong Wang, Xingyue Zhao, Linghao Zhuang, Haoyu Zhao, Jiayi Yin, Yuyang He, Gang Yu, Bo Lin
- **Year / Venue:** 2025 (arXiv preprint, September 2025)
- **ID / Link:** [arXiv:2509.15638](https://arxiv.org/abs/2509.15638) · DOI: `10.48550/arXiv.2509.15638`
- **Summary (verified from abstract):** Presents a personalized federated SAM framework for heterogeneous medical image segmentation. Aggregates global parameters for cross-client commonalities while keeping local L-MoE components for domain-specific features, using decoupled global-local teacher-student knowledge distillation on two public datasets.
- **Concrete rule for our data & splits:** Preserve **strict site identity** in every split manifest (`site` field per case) and never mix scans across sites during client-level train/val partitioning, because domain-specific heterogeneity is central to both personalization and fairness evaluation.

---

## 3. Moradi et al. (2025) *(Table Row 13)*

- **Full Title:** *Optimizing Federated Learning Configurations for MRI Prostate Segmentation and Cancer Detection: A Simulation Study*
- **Authors:** Ashkan Moradi, Fadila Zerka, Joeran Sander Bosma, Mohammed R. S. Sunoqrot, Bendik S. Abrahamsen, Derya Yakar, Jeroen Geerdink, Henkjan Huisman, Tone Frost Bathen, Mattijs Elschot
- **Year / Venue:** 2025 (*Radiology: Artificial Intelligence*, Vol. 7, Issue 5; arXiv v2 July 2025)
- **ID / Link:** [DOI: `10.1148/ryai.240485`](https://doi.org/10.1148/ryai.240485) · [arXiv:2507.22790](https://arxiv.org/abs/2507.22790)
- **Summary (verified from abstract & Crossref):** Uses Flower FL with an `nnU-Net`-based architecture for T2-weighted MRI prostate segmentation (**4 clients, 1,294 patients**) and biparametric MRI csPCa detection (**3 clients, 1,440 patients**). Optimizes local epochs, rounds, and aggregation (`FedMedian` at 1 epoch / 300 rounds for segmentation; `FedAdagrad` at 5 epochs / 200 rounds for detection), evaluating on **independent test sets** with Dice / PI-CAI score and permutation testing.
- **Concrete rule for our data & splits:** Keep **held-out independent test sets completely untouched** during configuration/hyperparameter selection (matching our pre-Day-7 no-test-data rule). Note that our 6-site public benchmark (116 total expected cases, 97 open without I2CVB) is an order of magnitude smaller than Moradi et al.'s 1,294-patient cohort, so uncertainty intervals will be much wider.

---

## 4. REFORMS — Kapoor et al. (2024) *(Table Row 14)*

- **Full Title:** *REFORMS: Consensus-based Recommendations for Machine-learning-based Science*
- **Authors:** Sayash Kapoor, Emily M. Cantrell, Kenny Peng, Thanh Hien Pham, Christopher A. Bail, Odd Erik Gundersen, Jake M. Hofman, Jessica Hullman, Michael A. Lones, Momin M. Malik, Priyanka Nanayakkara, Russell A. Poldrack, Inioluwa Deborah Raji, Michael Roberts, Matthew J. Salganik, Marta Serra-Garcia, Brandon M. Stewart, Gilles Vandewiele, Arvind Narayanan
- **Year / Venue:** 2024 (*Science Advances*, Vol. 10)
- **ID / Link:** [DOI: `10.1126/sciadv.adk3452`](https://doi.org/10.1126/sciadv.adk3452)
- **Companion taxonomy:** Kapoor & Narayanan (2023), *Leakage and the reproducibility crisis in machine-learning-based science*, *Patterns*, [`10.1016/j.patter.2023.100804`](https://doi.org/10.1016/j.patter.2023.100804).
- **Summary (verified from Crossref & journal record):** Provides consensus reporting recommendations for ML-based science spanning study design, data partitioning, preprocessing isolation, evaluation integrity, and reproducibility checklists.
- **Concrete rule for our data & splits:**
  1. Fit/compute all dataset statistics (intensity mean/std, cropping bounds if learned, augmentations) **strictly inside the training split**, never across train + val + test.
  2. Freeze split manifests (`data/splits/`) with explicit seed, ratios, and patient IDs before Day 8 so every compared method sees identical patients.
  3. Record any missing/excluded/duplicate patients explicitly in the dataset audit and paper Limitations.

---

## 5. Yagis et al. (2021) *(Table Row 15)*

- **Full Title:** *Effect of data leakage in brain MRI classification using 2D convolutional neural networks*
- **Authors:** Ekin Yagis, Selamawet Workalemahu Atnafu, Alba García Seco de Herrera, Chiara Marzi, Riccardo Scheda, Marco Giannelli, Carlo Tessa, Luca Citi, Stefano Diciotti
- **Year / Venue:** 2021 (*Scientific Reports*, Vol. 11)
- **ID / Link:** [DOI: `10.1038/s41598-021-01681-w`](https://doi.org/10.1038/s41598-021-01681-w)
- **Summary (verified from Crossref & PubMed):** Empirically demonstrates how naive 2D **slice-level** random splitting leaks near-identical adjacent slices from the same patient across train and test sets, substantially inflating 2D CNN metrics compared with **subject-level** splitting.
- **Concrete rule for our data & splits:** Because SAM ViT-B processes **2D axial slices**, enforce **patient-level splitting BEFORE any 2D slice extraction, z-axis prostate clipping, cropping, intensity normalization, or augmentation**. Verify zero patient-ID and zero cross-archive image/hash overlap across `train`, `val`, and `test`.

---

## Concrete Split & Leakage Rules Derived from Day 2 Reading

| Rule | Enforced Check / Mechanism | Source Paper |
| :--- | :--- | :--- |
| **1. Patient-level split before slicing** | Split volume/patient IDs first; extract 2D slices only *after* assignment to `train` / `val` / `test`. | Yagis et al. (2021); REFORMS (2024) |
| **2. Cross-archive deduplication** | Check for duplicate/overlapping patients between `RUNMC` (`Prostate-3T`) and `PROMISE12` (both contain Radboud cases) via metadata/header/hash matching. | REFORMS (2024); Day 2 audit |
| **3. Preprocessing isolation** | Compute normalization, cropping, or augmentation parameters strictly per volume or inside `train` only — never globally across `train + test`. | REFORMS (2024) |
| **4. No test-set access pre-Day 7** | Keep test splits sealed during model/config debugging and baseline tuning. | Moradi et al. (2025); Team Day 1–7 rule |
| **5. Preserve site identity & small-sample honesty** | Keep explicit `site` labels in every manifest; report `n_test` alongside every score and consider 5-fold patient-level CV if `n_test = 2` is too noisy. | pFedSAM (2025); Moradi et al. (2025) |

---

## 5 Open Questions (Logged on Day 2)

1. Do any cases in `RUNMC` / `Prostate-3T` (NCI-ISBI 2013) duplicate patients in `PROMISE12` (both include Radboud cases), and how will we verify zero overlap via hashing/header checks before freezing splits?
2. Since SAM ViT-B operates on 2D slices, how do we enforce strict patient-level splits *before* slice extraction, z-axis prostate clipping, intensity normalization, and augmentation?
3. With only 2 test patients in `BIDMC`, `HK`, and `UCL` under a 70/15/15 split, should we switch to leave-one-site-out (LOSO) or patient-level k-fold CV for reliable worst-site Dice error bars?
4. Are masks consistent across all 6 sites (whole-gland binary vs. zone labels), and does center-cropping `I2CVB` (whole-body FOV) introduce domain-shortcut cues?
5. Since `I2CVB` Zenodo records (`162228`, `162231`) are restricted and the `SAML` Google Drive bundle has no standalone license, do we rely on approved direct downloads, use the 5 open sites (97 cases), or document the limitation explicitly in the paper?
