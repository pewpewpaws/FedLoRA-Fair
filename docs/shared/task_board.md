# FedLoRA-Fair — Task Board (Updated 2026-12-30 — Gate 2)

> **Maintained by:** Intern 12 (Week 1 Secretary — hands over to Intern 13 in Week 2).
> **GitHub Sync Note:** `pewpewpaws/FedLoRA-Fair` `main` is at `d51b65e`. Reflects exact merged PRs, open PR #28, and Gate 2 Mentor approvals of Issues **#13** and **#17** (`2026-12-30`). Live GitHub Projects board can be linked at `https://github.com/pewpewpaws/FedLoRA-Fair/projects`.

---

## Board Snapshot

### Done (Merged on `main`)
| ID | Owner | Task | Artifact / PR |
| :--- | :--- | :--- | :--- |
| D1-I12-01..04, 07, 08 | Intern 12 | Repo layout, `README.md`, `.gitignore`, task board, 6-site catalog, citations, `verify_dataset.py`, `create_splits.py` | **PR #1** (merged) |
| D1-I14-01, 02 | Intern 14 | Run-log spec (`docs/shared/run_log_spec.md`), `scripts/validate_logs.py`, `.github/` issue & PR templates | **PR #2** (merged) |
| D1-I11-01, 02 | Intern 11 | Read FedSCA, FedEx-LoRA, q-FFL; start `docs/shared/paper_comparison.md` rows 1–3 | **PR #3** (merged) |
| D1-I13-01, 02 | Intern 13 | Pinned env (`env/`), SAM ViT-B smoke test & Day 1 Colab T4 log | **PR #4** (merged) |
| D2/D3-I11-01 | Intern 11 | Fed-LWR, FairFedMed/FairLoRA, FFA-LoRA notes, Day 3 baselines, table rows 4–6 | **PR #7** (merged) |
| D3-I13-01 | Intern 13 | SAM ViT-B + LoRA smoke test (`blocks.11.attn.qkv`) & Day 3 Colab T4 log | **PR #8** (merged) |
| OPS-01 | Intern 14 | Reorganize docs into `docs/shared/` and `docs/intern11..14/` | **PR #10** (merged) |
| D2/D3-I14-01 | Intern 14 | Eval paper notes, Day 3 metric definitions, table rows 7–11 | **PR #11** (merged) |
| D4-I14-01 | Intern 14 | Gate 1 decision criteria (`support / no effect / harm`) | **PR #12** (merged) |
| D2/D3-I12-01 | Intern 12 | Day 2 paper notes, table rows 12–15, Day 3 license/case log, PROMISE12 audit, manifest, Wk1 cleanup | **PR #14** (merged) |
| D2-I13-01 | Intern 13 | SAM & LoRA literature review (`docs/intern13/`, table rows 16–19; replaces closed PR #6) | **PR #16** (merged) |
| D4-I13-02 | Intern 13 | Gate 1 memory feasibility risk & mitigation | **PR #19** (merged) |
| OPS-02 | Intern 12 | Repo sync, stale docs cleanup, `create_splits.py` pre-sliced leakage guard | **PR #20** (merged) |
| D4-I11-01 | Intern 11 | Gate 1 research gap, falsifiable hypothesis, and `FedSA-LoRA` row 20 | **PR #21** (merged) |
| D5-I11-01 | Intern 11 (Arjun) | Day 5 weighting function & LoRA combining note | **PR #22** (merged) |
| D5-I12-01 | Intern 12 (Sidhardh) | Day 5 split & leakage plan (`zenodo.7013610` `Inst 2–7`, citations, `--institution-map`) | **PR #23** (merged) |
| D5/D6-I14-01 | Intern 14 (Anagha) | Analysis Plan v1, metrics, experiment plan, GPU-hr formula, limitations & risks `R1–R10` | **PR #24** (merged) |
| D6-I11-01 | Intern 11 (Arjun) | Day 6 Proposal Draft v1 (Abstract, Problem, Literature, Gap, Hypothesis & Method) | **PR #25** (merged) |
| D5-I13-01 | Intern 13 (Hidayath) | Day 5 SAM-LoRA architecture & federated data-flow Mermaid diagrams | **PR #26** (merged) |

### In Review / Open PRs
| ID | Owner | Task | Status / Action Needed |
| :--- | :--- | :--- | :--- |
| FIX-13-17-18 | Intern 11 / All | Activate `zenodo.7013610` `Inst 2–7` + `60/20/20` (`#13`/`#17`), fix `KRAKOW_EXT` CSV citation, add `smoke_test_lora_memcheck.py` (`fp32`/`amp`/`int8`) for `#18`, unit tests | **PR #28** (open — awaiting review & merge) |

### Issue Status (Gate 2 — `2026-12-30`)
| Issue | Owner | Summary | Status |
| :--- | :--- | :--- | :--- |
| **#13** | Intern 12 | `n_test = 2` on `UCL`/`BIDMC`/`HK` under `70/15/15` (+ Radboud overlap & `I2CVB` license) | **Approved & Closed (`2026-12-30`)** — switched to `zenodo.7013610` `Inst 2–7` + `60/20/20` (`min n_test = 4`). Full 589-vol audit tracked for Day 8. |
| **#17** | Intern 14 / 12 | `I2CVB` restricted; require **6 open-licensed sites** (no `SAML` GDrive bundle) | **Approved & Closed (`2026-12-30`)** — active `site_manifest.csv` & `data/README.md` switched to `zenodo.7013610` `Inst 2–7` (`CC BY 4.0`). |
| **#18** | Intern 13 | Single-block Day 3 LoRA smoke test ≠ full FL in `8,192 MB` (+ Mentor 8-bit quantization feedback) | **Open** — run `scripts/smoke_test_lora_memcheck.py` (`fp32` vs. `int8`) on Colab T4 and commit validated JSON logs. |

### Remaining Pre-Freeze / Day 8 Actions
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D6-I12-01 | Intern 12 | Draft Day 6 Dataset & leakage plan sections for proposal v1 | — |
| D6-I13-01 | Intern 13 | Draft Day 6 Model/Federation proposal section | — |
| D6-REV | Intern 11 / 14 | Complete Day 6 cross-team review (`>= 5` comments on another team's draft) | Pending draft link |
| D8-I12-01 | Intern 12 | Run full 589-vol duplicate + header/spacing audit & freeze `data/splits/` (`v1-frozen-d08`) | `Inst 2–7`, `60/20/20`, seed `42` |
| D8-I13-01 | Intern 13 | Run `E0` (50-step VRAM/throughput sweep + `fp32` vs. `int8` + 2-client handoff) | Resolves **#18** & measures real `t_step` |
| D9-I12-01 | Intern 12 | Build `src/data/` loader & preprocessing | Wait on I3's final resolution/normalization from `E0` |

---

## Quick Setup: Creating the Live GitHub Task Board

1. Open https://github.com/pewpewpaws/FedLoRA-Fair/projects → **Link a project** → **New project** → choose **Board** layout.
2. Name it `FedLoRA-Fair — Tasks`.
3. Configure columns: `Backlog` · `Ready` · `In Progress` · `In Review` · `Done`.
4. Add custom fields: `Owner` (Intern 11 / 12 / 13 / 14), `Day` (Day 1, Day 2, ...), `Area` (Research, Data, Model/FL, Eval/Ops).
5. Link open PRs/issues (`#18`, `PR #28`) to the board.
