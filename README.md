# FedLoRA-Fair

## Project Goal

**FedLoRA-Fair** aims to develop a **fair, privacy-preserving, and parameter-efficient federated learning framework** for multi-site **prostate MRI segmentation**.

Specifically, this project explores adapting the **Segment Anything Model (SAM, ViT-B)** using lightweight **LoRA (Low-Rank Adaptation)** modules across heterogeneous clinical sites—so institutions can collaboratively improve segmentation performance without sharing patient data, while keeping communication/compute costs low and addressing cross-site performance disparities (fairness) across scanners, field strengths, and institutions.

### Core Objectives
1. **Parameter-efficient adaptation:** Fine-tune SAM ViT-B via LoRA adapters rather than updating and communicating full backbone weights.
2. **Multi-site federated evaluation:** Benchmark across 6 heterogeneous prostate T2-weighted MRI sites (**RUNMC, BMC, I2CVB, UCL, BIDMC, HK**; derived from NCI-ISBI 2013, I2CVB, and PROMISE12).
3. **Cross-site fairness:** Track both overall and worst-site segmentation performance, drawing on literature including **FedSCA**, **FedEx-LoRA**, and **q-FFL**.
4. **Reproducibility:** Maintain deterministic data splits, pinned dependencies, standardized run logs (settings, seed, code version, peak memory), and verified dataset citations.

## Team Structure
- **Intern 11 (Research & Methods):** Literature review (FedSCA, FedEx-LoRA, q-FFL) and shared paper comparison table.
- **Intern 12 (Data & Splits):** Repository structure, task board, 6-site prostate MRI dataset sourcing/verification, and deterministic splits.
- **Intern 13 (Model & Federation):** Pinned PyTorch environment, SAM ViT-B + LoRA implementation, smoke tests, and federated aggregation.
- **Intern 14 (Evaluation & Experiments):** Standardized run-log format, fairness evaluation metrics, and GitHub issue/PR templates.

## Status
Initial repository setup (`main` initialized with project goal `README.md` and `.gitignore`). Additional layout, dataset documentation, verified citations, task board, and scripts are tracked via pull requests.
