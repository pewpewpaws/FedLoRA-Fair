# Verified Dataset Sources, Licenses, and Citations

All DOIs, author lists, years, access statuses, and licenses below were verified directly against **DataCite**, **Crossref**, **Zenodo API**, and project pages (initial pass `2026-12-24`; updated `2026-12-29` with `zenodo.7013610`, `zenodo.7676958`, and `QIN-PROSTATE-Repeatability`).

> **Important before downloading / freezing:** Proposed primary open-licensed dataset (**Gate 1 / Day 5**) is **`zenodo.7013610` (`CC BY 4.0`, `Inst 2–7` = 6 balanced open sites, `268` patients)**. Legacy `I2CVB`, the `SAML` Google Drive bundle, raw `PROMISE12` / `RUNMC` / `BMC`, and `Prostate158` (`license: None`) are marked **excluded / superseded** pending Mentor sign-off.

---

## Proposed Primary & Backup Open-Licensed Sources (Verified `2026-12-29`)

| Source / Artifact | Covers Sites | Verified DOI | Access | License | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cross-institution Male Pelvic Structures** (`zenodo.7013610`) | `Inst 2–7` (proposed 6 sites, `268` patients; `Inst 1` optional `321`) | `10.5281/zenodo.7013610` | Open | **CC BY 4.0** (`cc-by-4.0`) | Proposed primary dataset (`589/589` paired volumes, explicit `institution.txt`; cite `arXiv:2209.05160`). |
| **Krakow / Ultragen Prostate MRI** (`zenodo.7676958`) | Optional external test site (`114` `.tiff` pairs) | `10.5281/zenodo.7676958` | Open | **CC BY 4.0** (`cc-by-4.0`) | Zero Radboud overlap; cite *J. Clin. Med.* 2023 (`10.3390/jcm12082836`) & *Appl. Sci.* 2023 (`10.3390/app13179871`). |
| **QIN-PROSTATE-Repeatability** (TCIA, BWH) | Backup (`15` patients, `90` DICOM SEG) | `10.7937/K9/TCIA.2018.MR1CKGND` | Open | **CC BY 4.0** (`cc-by-4.0`) | Cite TCIA DOI + Fedorov et al., *Scientific Data* 2018 (`10.1038/sdata.2018.281`). |

---

## Legacy / Excluded / Superseded Summary Matrix *(Pending Gate 1 Sign-Off)*

| Source / Artifact | Covers Sites | Verified DOI | Access | License / Terms | Mandatory Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ISBI-MR-Prostate-2013** (TCIA) | RUNMC, BMC (challenge annotations) | `10.7937/K9/TCIA.2015.zF0vlOPv` | Open | CC BY 3.0 (`cc-by-3.0`) | Attribution required |
| **PROSTATE-DIAGNOSIS** (TCIA) | BMC source images (1.5 T) | `10.7937/K9/TCIA.2015.FOQEUJVT` | Open | CC BY 3.0 (`cc-by-3.0`) | Attribution required |
| **Prostate-3T** (TCIA) | RUNMC source images (3.0 T) | `10.7937/K9/TCIA.2015.QJTV5IL5` | Open | CC BY 3.0 (`cc-by-3.0`) | Attribution required |
| **I2CVB mp-MRI Dataset** (Zenodo `162228` / `162231`) | I2CVB / HCRUDB | `10.5281/zenodo.162228`, `10.5281/zenodo.162231` | **Restricted** | CC BY 4.0 (`cc-by-4.0`) | Request/confirm access + attribution |
| **I2CVB Descriptive Paper** | I2CVB / HCRUDB | `10.1016/j.compbiomed.2015.02.009` | Published paper | — | Cite in publications |
| **PROMISE12 Archive** (Zenodo `8026660`) | UCL, BIDMC, HK | `10.5281/zenodo.8026660` | Open | `other-at` (`LICENSE.TXT`) | **Mandatory:** cite `10.1016/j.media.2013.12.002` |
| **PROMISE12 Paper** | UCL, BIDMC, HK | `10.1016/j.media.2013.12.002` | Published paper | — | **Mandatory** per `LICENSE.TXT` |
| **SAML Multi-Site Bundle** (`Processed_data_nii`) | All 6 sites (repackaged) | `10.1007/978-3-030-59713-9_46` (paper) | Google Drive link | **No explicit license stated** | Verify upstream terms; do not redistribute; cite SAML + FedDG + all 3 upstream sources |
| **FedDG Paper** | Requested by SAML dataset page | `10.1109/CVPR46437.2021.00107` | Published paper | — | Cite if using the SAML/FedDG multi-site organization |
| **Prostate158** (`zenodo.6481141`) | **Excluded** | `10.5281/zenodo.6481141` | Open | **`license: None`** | Excluded: no license stated via Zenodo API |

---

## Verification Warnings & Governance Notes

1. **PROMISE12 `LICENSE.TXT` (exact text verified):**
   > `You can use this data for your research. If you do that it is mandatory to cite https://doi.org/10.1016/j.media.2013.12.002.`
2. **I2CVB Zenodo records:**
   - Prostate MRI records are **restricted** (`access_right: restricted`): `10.5281/zenodo.162228` (*Multi-parmetric MRI prostate images*), `10.5281/zenodo.162231` (*Original multi-parametric MRI images of prostate*), and `10.5281/zenodo.61163` (*DCE-MRI prostate images*, `odc-odbl`, also restricted).
   - **Do NOT cite** `10.5281/zenodo.22195` or `10.5281/zenodo.34277` (also linked on `i2cvb.github.io`) — those are **retinopathy** datasets, not prostate MRI.
3. **SAML Google Drive repackaging (`Processed_data_nii`):**
   - Neither `https://liuquande.github.io/SAML/` nor `https://github.com/liuquande/SAML` states a standalone redistribution license for the repackaged bundle.
   - Note that the SAML page lists **FedDG (CVPR 2021)** as its requested citation, while the SAML GitHub README requests citing **SAML (MICCAI 2020)**. Cite **both** plus all three upstream primary sources.
   - Because I2CVB's original Zenodo records are marked **restricted**, confirm with your lab/advisor whether direct access approval on Zenodo is required before using the repackaged Site C data.
4. **TCIA pages:** Legacy `wiki.cancerimagingarchive.net/display/Public/ISBI-MR-PROSTATE-2013` returns `404`. Always use the current `www.cancerimagingarchive.net` URLs recorded in [`data/README.md`](README.md).
5. **Cross-archive patient overlap risk (`RUNMC` vs. `PROMISE12`):** Both `Prostate-3T` (`RUNMC`, 64 upstream patients on TCIA NBIA API) and `PROMISE12` include T2-weighted prostate MRI scans contributed by Radboud University Nijmegen Medical Centre. Always audit for duplicate/overlapping patients before freezing splits.
6. **Live API verification update (`2026-12-26` / `2026-12-27`):**
   - `Prostate-3T` (TCIA NBIA API): **64** patients / **64** axial T2w series (`283.9 MB`).
   - `PROSTATE-DIAGNOSIS` (TCIA NBIA API): **92** patients total / **368** series (`5,702.5 MB`), including **93** axial T2w candidates across **91** patients (`971.4 MB`).
   - `I2CVB` (Zenodo `162228` / `162231`): `access_right: restricted`, `files: 0` publicly exposed, `access_conditions` blank/unstated; `https://i2cvb.github.io/data/prostate-benchmark.tar.gz` returns `404`.
   - `SAML` Google Drive bundle (`Processed_data_nii.zip`): `1.5 GB`, large-file interstitial page (`200 text/html`), **no license stated on dataset page or GitHub README**.

---

## Verified BibTeX Citations

### 1. NCI-ISBI 2013, PROSTATE-DIAGNOSIS, and Prostate-3T (RUNMC & BMC)

```bibtex
@misc{bloch2015isbi,
  title        = {{NCI-ISBI 2013 Challenge: Automated Segmentation of Prostate Structures (ISBI-MR-Prostate-2013)}},
  author       = {Bloch, B. Nicholas and Madabhushi, Anant and Huisman, Henkjan and Freymann, John and Kirby, Justin and Grauer, Michael and Enquobahrie, Andinet and Jaffe, Carl and Clarke, Larry and Farahani, Keyvan},
  year         = {2015},
  publisher    = {The Cancer Imaging Archive},
  doi          = {10.7937/K9/TCIA.2015.zF0vlOPv}
}

@misc{bloch2015prostatediagnosis,
  title        = {{Data From PROSTATE-DIAGNOSIS}},
  author       = {Bloch, B. Nicholas and Jain, Ashali and Jaffe, C. Carl},
  year         = {2015},
  publisher    = {The Cancer Imaging Archive},
  doi          = {10.7937/K9/TCIA.2015.FOQEUJVT}
}

@misc{litjens2015prostate3t,
  title        = {{Data From Prostate-3T}},
  author       = {Litjens, Geert and Futterer, Jurgen and Huisman, Henkjan},
  year         = {2015},
  publisher    = {The Cancer Imaging Archive},
  doi          = {10.7937/K9/TCIA.2015.QJTV5IL5}
}
```

### 2. I2CVB (Site C / HCRUDB)

```bibtex
@article{lemaitre2015i2cvb,
  title        = {Computer-Aided Detection and diagnosis for prostate cancer based on mono and multi-parametric {MRI}: A review},
  author       = {Lema{\^i}tre, Guillaume and Mart{\'\i}, Robert and Freixenet, Jordi and Vilanova, Joan C. and Walker, Paul M. and Meriaudeau, Fabrice},
  journal      = {Computers in Biology and Medicine},
  volume       = {60},
  pages        = {8--31},
  year         = {2015},
  doi          = {10.1016/j.compbiomed.2015.02.009}
}

@dataset{lemaitre2016mpmri,
  title        = {Multi-parmetric {MRI} prostate images},
  author       = {Lema{\^i}tre, Guillaume and Mart{\'\i}, Robert and Meriaudeau, Fabrice},
  year         = {2016},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.162228}
}

@dataset{lemaitre2016mpmri_orig,
  title        = {Original multi-parametric {MRI} images of prostate},
  author       = {Lema{\^i}tre, Guillaume and Mart{\'\i}, Robert and Meriaudeau, Fabrice},
  year         = {2016},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.162231}
}
```

### 3. PROMISE12 (UCL, BIDMC, HK)

```bibtex
@article{litjens2014promise12,
  title        = {Evaluation of prostate segmentation algorithms for {MRI}: The {PROMISE12} challenge},
  author       = {Litjens, Geert and Toth, Robert and van de Ven, Wendy and Hoeks, Caroline and Kerkstra, Sjoerd and van Ginneken, Bram and Vincent, Graham and Guillard, Gwenael and Birbeck, Neil and Zhang, Jindang and Strand, Robin and Malmberg, Filip and Ou, Yangming and Davatzikos, Christos and Kirschner, Matthias and Jung, Florian and Yuan, Jing and Qiu, Wu and Gao, Qinquan and Edwards, Philip and Maan, Bianca and van der Heijden, Ferdinand and Ghose, Soumya and Mitra, Jhimli and Dowling, Jason and Barratt, Dean and Huisman, Henkjan and Madabhushi, Anant},
  journal      = {Medical Image Analysis},
  volume       = {18},
  number       = {2},
  pages        = {359--373},
  year         = {2014},
  doi          = {10.1016/j.media.2013.12.002}
}

@dataset{litjens2023promise12data,
  title        = {{PROMISE12}: Data from the {MICCAI} Grand Challenge: Prostate {MR} Image Segmentation 2012},
  author       = {Litjens, Geert and van Ginneken, Bram and Huisman, Henkjan and van de Ven, Wendy and Hoeks, Caroline and Barratt, Dean and Madabhushi, Anant},
  year         = {2023},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.8026660}
}
```

### 4. Multi-Site Harmonization & Benchmark Papers (SAML / FedDG)

```bibtex
@inproceedings{liu2020saml,
  title        = {Shape-Aware Meta-learning for Generalizing Prostate {MRI} Segmentation to Unseen Domains},
  author       = {Liu, Quande and Dou, Qi and Heng, Pheng-Ann},
  booktitle    = {Lecture Notes in Computer Science (MICCAI 2020)},
  pages        = {475--485},
  year         = {2020},
  doi          = {10.1007/978-3-030-59713-9_46}
}

@inproceedings{liu2021feddg,
  title        = {{FedDG}: Federated Domain Generalization on Medical Image Segmentation via Episodic Learning in Continuous Frequency Space},
  author       = {Liu, Quande and Chen, Cheng and Qin, Jing and Dou, Qi and Heng, Pheng-Ann},
  booktitle    = {2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages        = {1013--1023},
  year         = {2021},
  doi          = {10.1109/CVPR46437.2021.00107}
}
```

### 5. Proposed Open-Licensed Primary & Backup Sources (`zenodo.7013610`, Krakow, BWH)

```bibtex
@article{li2022pelvic,
  title        = {Prototypical few-shot segmentation for cross-institution male pelvic structures with spatial registration},
  author       = {Li, Yiwen and Fu, Yunguan and Gayo, Iani and Yang, Qianye and Min, Zhe and Saeed, Shaheer and Yan, Wen and Wang, Yipei and Noble, J. Alison and Emberton, Mark and Clarkson, Matthew J. and Huisman, Henkjan and Barratt, Dean and Prisacariu, Victor Adrian and Hu, Yipeng},
  journal      = {arXiv preprint arXiv:2209.05160},
  year         = {2022},
  doi          = {10.48550/arXiv.2209.05160}
}

@dataset{li2022zenodo7013610,
  title        = {Cross-institution Male Pelvic Structures},
  author       = {Li, Yiwen and Fu, Yunguan and Gayo, Iani and Yang, Qianye and Min, Zhe and Saeed, Shaheer and Yan, Wen and Wang, Yipei and Noble, J. Alison and Emberton, Mark and Clarkson, Matthew J. and Huisman, Henkjan and Barratt, Dean and Prisacariu, Victor Adrian and Hu, Yipeng},
  year         = {2022},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.7013610}
}

@dataset{gibala2023krakow,
  title        = {Prostate {MRI} {T2}-weighted images with peripherial and trasition zone segmentations including corresponding {PIRADS} and {PSA} values},
  author       = {Giba{\l}a, Sebastian and Obuchowicz, Rafa{\l} and Lasek, Julia and Schneider, Zofia and Pi{\'o}rkowski, Adam and Pociask, El{\.z}bieta and Nurzynska, Karolina},
  year         = {2023},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.7676958}
}

@article{gibala2023jcm,
  title        = {Textural Features of {MR} Images Correlate with an Increased Risk of Clinically Significant Cancer in Patients with High {PSA} Levels},
  author       = {Giba{\l}a, Sebastian and Obuchowicz, Rafa{\l} and Lasek, Julia and Schneider, Zofia and Pi{\'o}rkowski, Adam and Pociask, El{\.z}bieta and Nurzynska, Karolina},
  journal      = {Journal of Clinical Medicine},
  volume       = {12},
  number       = {8},
  pages        = {2836},
  year         = {2023},
  doi          = {10.3390/jcm12082836}
}

@article{gibala2023appsci,
  title        = {Textural Analysis Supports Prostate {MR} Diagnosis in {PIRADS} Protocol},
  author       = {Giba{\l}a, Sebastian and Obuchowicz, Rafa{\l} and Lasek, Julia and Pi{\'o}rkowski, Adam and Nurzynska, Karolina},
  journal      = {Applied Sciences},
  volume       = {13},
  number       = {17},
  pages        = {9871},
  year         = {2023},
  doi          = {10.3390/app13179871}
}

@misc{fedorov2018qinprostate,
  title        = {{Data From QIN-PROSTATE-Repeatability}},
  author       = {Fedorov, Andriy and Schwier, Michael and Clunie, David and Herz, Christian and Pieper, Steve and Kikinis, Ron and Tempany, Clare and Fennessy, Fiona},
  year         = {2018},
  publisher    = {The Cancer Imaging Archive},
  doi          = {10.7937/K9/TCIA.2018.MR1CKGND}
}

@article{fedorov2018scidata,
  title        = {An annotated test-retest collection of prostate multiparametric {MRI}},
  author       = {Fedorov, Andriy and Schwier, Michael and Clunie, David and Herz, Christian and Pieper, Steve and Kikinis, Ron and Tempany, Clare and Fennessy, Fiona},
  journal      = {Scientific Data},
  volume       = {5},
  number       = {1},
  year         = {2018},
  doi          = {10.1038/sdata.2018.281}
}
```
