# Day 2 Daily Report — Intern 13 (Model & Federation)

- **Date:** Day 2 (2026-12-25)
- **Author / Role:** Intern 13 — Model & Federation
- **Repository:** `pewpewpaws/FedLoRA-Fair`
- **Day 1 PR:** [#4 — `feat: Intern 13 Day 1 - SAM ViT-B environment and GPU smoke test`](https://github.com/pewpewpaws/FedLoRA-Fair/pull/4) (**MERGED** into `origin/main` at `1bc31cb`)
- **Day 2 Branch:** `feat/intern13-day2-literature-review` (branched from `origin/main` `1bc31cb`)
- **Scope:** Literature review only — SAM + LoRA memory requirements under an 8 GB (`8,192 MB`) GPU constraint. No packages installed, no GPU runs executed, no Day 1 evidence modified, no Day 3 work started.

---

## 1. Repository & PR Status Checked

- **`origin/main` latest commit:** `1bc31cb` (`Merge pull request #4 from pewpewpaws/feat/intern13-day1-setup`)
- **Merged PRs:**
  - [#1](https://github.com/pewpewpaws/FedLoRA-Fair/pull/1) — Intern 12 Day 1 repo layout, dataset docs, citations, task board, scripts (`MERGED`)
  - [#2](https://github.com/pewpewpaws/FedLoRA-Fair/pull/2) — Intern 14 Day 1 run-log spec, validator, GitHub templates (`MERGED`)
  - [#3](https://github.com/pewpewpaws/FedLoRA-Fair/pull/3) — Intern 11 Day 1 `FedSCA`, `FedEx-LoRA`, `q-FFL` notes & `docs/paper_comparison.md` rows 1–3 (`MERGED`)
  - [#4](https://github.com/pewpewpaws/FedLoRA-Fair/pull/4) — Intern 13 Day 1 SAM ViT-B env, smoke test & Colab T4 log (`MERGED`)
- **Open PRs (not touched / not merged):**
  - [#5](https://github.com/pewpewpaws/FedLoRA-Fair/pull/5) — Intern 14 Day 2 fairness metrics & small-test-set notes (`feat/intern14-day2-papers`, `OPEN`). Adds `docs/day2_eval_paper_notes.md` and edits `docs/paper_comparison.md` (rows 4–8). Checked to avoid duplicating papers or open questions.

---

## 2. Day 2 Deliverables & Evidence Links

| Deliverable | File / Link | Summary |
| :--- | :--- | :--- |
| Detailed SAM + LoRA memory literature review | [`docs/intern13/day2_model_paper_notes.md`](day2_model_paper_notes.md) | 11-column memory-focused review table for **FLAP-SAM**, **PEFT-SAM**, **SAM Fine-tuning Study (Gu et al.)**, and **MedSAGa**; Day 1 vs. published memory comparison; reading check on FLAP-SAM Table A; verification audit & discrepancies; 5 non-overlapping open research questions; verified citations. |
| Shared paper comparison table update | [`docs/shared/paper_comparison.md`](../shared/paper_comparison.md) | Added rows 16–19 (`FLAP-SAM`, `PEFT-SAM`, `SAM Fine-tuning Study`, `MedSAGa`) following the existing 11-column schema; updated counter to **18 / 12 unique peer-reviewed/arXiv papers** (**16 / 8 from 2024–2026**) + **1 technical primer**. |
| Day 2 daily report | [`docs/intern13/day2_daily_report_intern13.md`](day2_daily_report_intern13.md) | This status, evidence, discrepancy, and handoff summary. |
| Day 1 evidence (unmodified) | [`experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json`](../../experiments/smoke_tests/d01-smoke-none-s0-20261224-183833.json) | Preserved untouched (`2,771.21 MB` peak allocated / `3,104.0 MB` peak reserved synthetic inference only on Tesla T4). |

---

## 3. Core Takeaway: Day 1 Inference vs. Published Training Memory

- **Day 1 measurement (`2,771.21 MB` allocated, `3,104.0 MB` reserved):** Synthetic `1024×1024` `batch_size=1` forward-only `inference_mode()` smoke test on a Tesla T4 (`no LoRA, no backward pass, no optimizer`). **Does not establish 8 GB training feasibility.**
- **Published training memory findings (distinct settings):**
  - **PEFT-SAM (Table 8, 1 image, microscopy):** LoRA allocated **`12.8 GB`** vs. Full FT **`13.3 GB`** (only `0.5 GB` saved; both exceed `8 GB`). Late FT reduced VRAM to `9.6–9.7 GB`, and Freeze Encoder to `5.2–5.8 GB`.
  - **Gu et al. (Table 3, `1024×1024`, `batch_size=4`, A6000):** ViT-B Decoder LoRA allocated **`11,530 MB`** vs. En/Decoder LoRA **`30,578 MB`** (`~2.65×` increase for `+0.15M` trainable params). Cannot divide by 4 to estimate `batch_size=1`.
  - **FLAP-SAM (`224×224`, `N=5` slices, `batch_size=32`, A100-40GB):** Reports GPU **capacity** only; **no peak VRAM measured**.
  - **MedSAGa (`batch_size=12`, RTX A6000 48 GB):** Claims `66%` average memory efficiency, but **no raw MB/GB numbers are printed** in text or tables, and §4.3 contradicts Figure 1's legend.

---

## 4. Verification Highlights & Flagged Issues

1. **Verified directly from arXiv (2026-12-25):** Abstracts, LaTeXML HTML, and PDF pages for [2407.21739](https://arxiv.org/abs/2407.21739) (including PDF pp. 6–7 & Table A p. 12), [2502.00418](https://arxiv.org/abs/2502.00418) (v2 HTML), [2404.09957](https://arxiv.org/abs/2404.09957) (both v1 & v3 HTML — Table 3 ViT-B numbers identical; published in MELBA 2025), and [2407.15042](https://arxiv.org/abs/2407.15042) (HTML + PDF p. 2 Fig. 1).
2. **Flags documented honestly:**
   - `Figure 5` referenced in the downloaded reading notes for PEFT-SAM was **not found** in `2502.00418v2` HTML (Appendix A & Table 8 verified).
   - PEFT-SAM Tables 3–4 captions say *"9 datasets"* vs. 6 medical datasets listed in §2.4.
   - Numerical precision (`fp32` vs. AMP) is not explicitly confirmed in checked excerpts for PEFT-SAM Table 8, Gu et al. Table 3, FLAP-SAM, or MedSAGa.
   - FLAP-SAM omits `peak_vram_mb` and does not map `Site A–F` by name to `RUNMC/BMC/I2CVB/UCL/BIDMC/HK`; Table 1 vs. Table A `LoRADecFT` parameter count differs by `0.134M` (multi-class vs. single-class).
   - Gu et al. arXiv `jref` says MELBA Vol. `3` (2025) vs. v3 HTML LaTeX header `Volume: 2`.
   - MedSAGa §4.3 *"model memories"* wording contradicts Fig. 1 legend (`Optimizer`, `Gradient`, `Activation + Others`), §4.2 has ambiguous units (`18.81M` / `358M`), and `66%` / `61%` claims cannot be independently recomputed.

---

## 5. Coordination Notes & Handoff (No Day 3 Work Started)

- **Shared table merge coordination:** Open PR #5 (`feat/intern14-day2-papers`, Intern 14) also edits `docs/paper_comparison.md` (adding rows 4–8). Whichever PR merges second will renumber rows cleanly (combining both PRs yields 11 peer-reviewed papers + 1 technical primer, with 10 from 2024–2026).
- **Untracked local file preserved:** `experiments/smoke_tests/FedLoRA-Fair-Day-2-Reading-Notes.md` was already present as an untracked file in the workspace. It was left untouched and **excluded from staging/commits** because `experiments/smoke_tests/` is reserved for JSON smoke-test run logs.
- **Carried-over blocker from Day 1 (PR #4):** Colab global `pip check` conflicts (`numba`, `datasets`, `numpy`, `fsspec`, `huggingface-hub`, missing `jedi`) remain unresolved before Day 2+ Python runs that import those packages.
- **Next step (for Day 3, not started today):** Team review of the 5 open questions to decide the exact SAM ViT-B + LoRA configuration, resolution, precision, and earliest-trainable-block sweep to profile under an `8,192 MB` budget.
