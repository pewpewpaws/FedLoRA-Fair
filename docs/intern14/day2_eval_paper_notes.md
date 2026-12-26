# Day 2 Reading Notes — Fairness Metrics and Small-Test-Set Statistics

- **Author:** Intern 14 (Evaluation & Experiments, Team 1)
- **Date:** Day 2 (2026-12-25)
- **Companion table:** [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md)

> **Verification note:** I verified every title, author list, year, venue, DOI, and link on 2026-12-25 via arXiv, Nature/PubMed, IEEE/Semantic Scholar, HAL/ORCID, and Cornell URLs. I did not copy unverified benchmark tables. Check exact numbers inside each full PDF before you quote them in the proposal. Note that source #5 is a technical primer PDF, not a peer-reviewed paper.

---

## Project Context (Why These Sources Matter)

FedLoRA-Fair tests federated SAM ViT-B + LoRA prostate MRI segmentation across **6 hospital sites**:

| Site | Expected Cases | Field Strength |
| :--- | ---: | :--- |
| `RUNMC` | 30 | 3.0 T |
| `BMC` | 30 | 1.5 T |
| `I2CVB` | 19 | 3.0 T |
| `UCL` | 13 | 1.5 T & 3.0 T |
| `BIDMC` | 12 | 3.0 T |
| `HK` | 12 | 1.5 T |

The total dataset has **116 cases**. Each site test split is very small (only a few patients per site). We compare **FedAvg-LoRA**, **q-FFL-style weighting**, and **validation-loss weighting** across **at least 3 seeds**. We report **per-site Dice**, **average Dice**, **worst-site Dice**, and **error bars**.

---

## 1. FL-MedSegBench (2026)

- **Title:** *FL-MedSegBench: A Comprehensive Benchmark for Federated Learning on Medical Image Segmentation*
- **Authors:** Meilu Zhu, Zhiwei Wang, Axiu Mao, Yuxing Li, Xiaohan Xing, Yixuan Yuan, Edmund Y. Lam
- **Year / Venue:** 2026 (arXiv preprint, March 2026)
- **Links:** [arXiv:2603.11659](https://arxiv.org/abs/2603.11659) · DOI: `10.48550/arXiv.2603.11659`

### What I learned from this paper
- This paper builds one common benchmark for federated medical image segmentation.
- It compares generic federated methods (for example, `FedRDN`) and personalized methods (for example, `FedBN`, `Ditto`, `FedPer`, `FedRoD`, `SioBN`).
- It includes a **2D MRI prostate task (`Fed-Prostate`)**. That task uses the **same 6 hospital sites** as our project: `RUNMC`, `BMC`, `I2CVB`, `UCL`, `BIDMC`, and `HK`.
- It measures client fairness with three metrics:
  1. **`aDice`:** The equal-weight average of client Dice scores. Each hospital site counts the same.
  2. **`wDice`:** The worst-client Dice score (the lowest score among all sites).
  3. **`Std`:** The standard deviation of Dice scores across sites.
- The authors report that no single federated algorithm wins on every dataset. Personalized normalization methods often do better under strong site shift.

### How I will use this in FedLoRA-Fair
- I will propose **`aDice`**, **`wDice`**, and **`Std`** as our core Day 3 metric names.
- Equal weighting per site stops `RUNMC` (30 cases) and `BMC` (30 cases) from hiding failures at `BIDMC` (12 cases) and `HK` (12 cases).
- I still need to read the full PDF on Day 3 to check their exact split counts and verify whether we should cite their setup directly.

---

## 2. Metrics Reloaded (2024)

- **Title:** *Metrics reloaded: recommendations for image analysis validation*
- **Authors:** Lena Maier-Hein, Annika Reinke, Patrick Godau, Minu D. Tizabi, Florian Buettner, et al. (Metrics Reloaded Consortium)
- **Year / Venue:** 2024 (*Nature Methods*, Vol. 21, pp. 195–212; arXiv preprint 2022)
- **Links:** [Nature Methods DOI](https://doi.org/10.1038/s41592-023-02151-z) · [arXiv:2206.01653](https://arxiv.org/abs/2206.01653)

### What I learned from this paper
- Many imaging papers pick evaluation metrics by habit. Often, the metric does not match the clinical goal.
- A large expert group made a step-by-step guide called **Metrics Reloaded**.
- First, you write a **problem fingerprint**. It lists the clinical goal, target size, shape, class balance, and output type.
- Next, the guide points to valid metrics and lists common metric traps.
- It covers image classification, object detection, semantic segmentation, and instance segmentation.
- Overlap metrics like Dice can fail on edge cases such as tiny structures or empty masks. Distance metrics show boundary errors that Dice misses.

### How I will use this in FedLoRA-Fair
- In our Day 3 metric spec, I will state exact Dice rules (2D slice vs. 3D volume, empty-mask handling, and aggregation order).
- I want to check if one boundary metric (for example, `HD95`) fits our Day 3 plan as a secondary metric.
- I will cite this paper in our **Limitations** section.

---

## 3. Confidence Intervals for Brain MRI Segmentation (2025)

- **Title:** *Confidence intervals for performance estimates in brain MRI segmentation*
- **Authors:** Rosana El Jurdi, Gaël Varoquaux, Olivier Colliot
- **Year / Venue:** 2025 (*Medical Image Analysis*, Vol. 103, Article 103565; earlier arXiv preprint `2210.14677`)
- **Links:** [DOI: 10.1016/j.media.2025.103565](https://doi.org/10.1016/j.media.2025.103565) · [arXiv:2210.14677](https://arxiv.org/abs/2210.14677)

### What I learned from this paper
- Most segmentation papers report only one mean Dice score. They leave out confidence intervals.
- Medical test sets are often small because expert labels take time to make.
- Small test sets give noisy scores and **wide confidence intervals**.
- For example, with about **20 test samples**, a typical Dice spread gives a confidence interval width of roughly **8 Dice points**. *(I need to verify the exact wording and table in the full PDF before I quote this number in our paper.)*
- The authors test standard parametric intervals and non-parametric **bootstrap** intervals on 3D MRI segmentation tasks (with `U-Net` and `nnU-Net` on Medical Segmentation Decathlon tasks).
- Both interval methods agree well across different test sizes and score spreads.

### How I will use this in FedLoRA-Fair
- Our 6 sites have only **12 to 30 total cases each**. Each site test set will be smaller than 20 patients.
- Because of this, our per-site error bars will be **very wide**.
- I will report confidence intervals for every site and state clearly that small Dice gains can be noise.
- I will resample at the **patient/volume level**, not at the slice level.

---

## 4. Multi-Group Fairness Evaluation via CVaR Testing (2024)

- **Title:** *Multi-Group Fairness Evaluation via Conditional Value-at-Risk Testing*
- **Authors:** Lucas Monteiro Paes, Ananda Theertha Suresh, Alex Beutel, Flavio P. Calmon, Ahmad Beirami
- **Year / Venue:** 2024 (*IEEE Journal on Selected Areas in Information Theory*, Vol. 5, pp. 659–674; arXiv preprint Dec 2023)
- **Links:** [DOI: 10.1109/JSAIT.2024.3397741](https://doi.org/10.1109/JSAIT.2024.3397741) · [arXiv:2312.03867](https://arxiv.org/abs/2312.03867)

### What I learned from this paper
- Finding the exact worst group across many subgroups needs a huge number of samples.
- When subgroups are small, the lowest observed score is noisy and often looks worse than the true value.
- This paper uses **Conditional Value-at-Risk (CVaR)** testing instead of only strict worst-group testing.
- CVaR allows a small slack over groups. That greatly lowers the sample size needed to find unfair gaps.
- The paper also notes that checking weighted groups needs fewer samples than checking all groups equally with no prior.

### How I will use this in FedLoRA-Fair
- We only have **6 sites**, not hundreds of subgroups. So we can still report strict **worst-site Dice (`wDice`)**.
- Still, taking the **minimum of 6 noisy estimates** (`wDice = min_k Dice_k`) can push the score down by pure chance.
- I will note this **minimum bias** in our Limitations section.
- I also want to consider logging the **average of the 2 worst sites** as an extra tail-risk check in my Day 5 analysis plan.

---

## 5. A Statistics Primer for Fairness in Machine Learning (2026) — Technical Primer

- **Title:** *A Statistics Primer for Fairness in Machine Learning*
- **Author:** Angelina Wang
- **Year / Venue:** 2026 (Cornell University technical primer PDF; **not peer-reviewed**)
- **Link:** [Cornell PDF](https://angelina-wang.infosci.cornell.edu/website_files/A_Statistics_Primer_for_Fairness_in_Machine_Learning.pdf)

### What I learned from this guide
- This guide gives simple statistical rules for fairness checks.
- **Rule 1:** Always show sample size (`n`) next to every group score and confidence interval.
- **Rule 2:** Do **not** compare two groups by checking if their separate confidence intervals overlap. Compute a direct confidence interval for the **difference** (`Method A - Method B`).
- **Rule 3:** Watch out for **multiple hypothesis testing**. Many site-by-metric tests raise the chance of a false positive.
- **Rule 4:** Account for **non-independence**. Clustered data (such as slices from the same patient) lowers the true sample size.
- **Rule 5:** Do **not** drop outlier cases silently. Run a sensitivity check if outliers sit in one disadvantaged group.

### How I will use this in FedLoRA-Fair
- For **Gate 1 (Day 4)**, I will test **paired differences** (`Delta wDice` and `Delta aDice`) with direct bootstrap confidence intervals, not overlapping bar charts.
- I will show `n_test` beside every site row in our tables.
- I will keep all outlier MRI cases and review them on Day 12 with I2 and I3.

---

## 5 Open Questions for Team 1 (Day 2 Hand-In)

1. **Metric aggregation:** Should we compute primary Dice per **3D patient volume** (matching El Jurdi et al.) or per **2D slice** (matching `Fed-Prostate` in `FL-MedSegBench`), and should we add one boundary metric such as `HD95`?
2. **Error bar method:** Should our Day 5 analysis plan use **paired patient-level bootstrap CIs** directly on `Delta wDice` and `Delta aDice` across 3+ seeds, and how many bootstrap resamples should we fix before Day 7?
3. **Worst-site stability:** Because `BIDMC` and `HK` have only 12 total cases each, should we also track the **mean of the 2 worst sites** alongside strict `wDice` to reduce single-site minimum noise?
4. **Gate 1 decision margin:** What exact minimum gain in `wDice` (support) and maximum drop in `aDice` (harm) should count as meaningful when per-site error bars may span more than 8 Dice points?
5. **Same-dataset check:** Does `FL-MedSegBench` (`Fed-Prostate`) use the exact same 6-site download bundle and licence terms as our plan, and do we need to cite its split design on Day 3?
