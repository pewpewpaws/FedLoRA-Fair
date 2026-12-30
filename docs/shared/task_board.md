# FedLoRA-Fair — Task Board (Updated 2026-12-30 — Day 6)

> **Maintained by:** Intern 12 (Week 1 Secretary — hands over to **Intern 13** at the start of Week 2 / Day 8).
> **GitHub Sync Note:** `pewpewpaws/FedLoRA-Fair` `main` is at `d51b65e`. Reflects exact merged PRs, open issues, and Day 6 Proposal Draft v1 status verified on **2026-12-30**. Live GitHub Projects board can be linked at `https://github.com/pewpewpaws/FedLoRA-Fair/projects`.

---

## Board Snapshot

### Done (Merged on `main` at `d51b65e`)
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
| D2-I13-01 | Intern 13 | SAM & LoRA literature review (rebased onto `docs/intern13/`, table rows 16–19) | **PR #16** (merged) |
| D4-I13-02 | Intern 13 | Gate 1 memory feasibility risk & mitigation | **PR #19** (merged) |
| OPS-02 | Intern 12 | Repo sync, stale docs cleanup, Issue #17 candidates, `create_splits.py` pre-sliced leakage guard | **PR #20** (merged) |
| D4-I11-01 | Intern 11 | Gate 1 research gap, falsifiable hypothesis, and `FedSA-LoRA` table row | **PR #21** (merged) |
| D5-I11-01 | Intern 11 | Day 5 weighting function & LoRA combining note | **PR #22** (merged) |
| D5-I12-01 | Intern 12 | Day 5 split & leakage plan (`zenodo.7013610` `Inst 2–7`), citations, `--institution-map` | **PR #23** (merged) |
| D5/D6-I14-01 | Intern 14 | Day 5 Analysis Plan v1 & Day 6 Proposal Draft v1 (metrics, experiment plan, GPU-hr formula, risks) | **PR #24** (merged) |
| D6-I11-01 | Intern 11 | Day 6 Proposal Draft v1 (Abstract, Problem, Literature, Gap, Hypothesis & Method) | **PR #25** (merged) |
| D5-I13-01 | Intern 13 | Day 5 SAM-LoRA architecture & federated data flow | **PR #26** (merged) |

### In Review / Open PRs
| ID | Owner | Task | Status / Action Needed |
| :--- | :--- | :--- | :--- |
| D6-I12-01 | Intern 12 | Day 6 Proposal Draft v1 — Dataset & leakage plan + Wk 1 task board sync | **In PR** (`feat/intern12-day6-proposal`) |

### Open Issues (Pending Gate 2 / Mentor Sign-Off)
| Issue | Owner | Summary | Status / Decision Needed |
| :--- | :--- | :--- | :--- |
| **#13** | Intern 12 | `n_test = 2` on `UCL`/`BIDMC`/`HK` under `70/15/15` (+ Radboud overlap & I2CVB license) | Proposed fix merged (`zenodo.7013610` `Inst 2–7` + `60/20/20`) — awaiting Mentor close/sign-off at Gate 2 |
| **#17** | Intern 14 / 12 | `I2CVB` restricted; team requires **6 open-licensed sites** (no `SAML` GDrive bundle) | Proposed fix merged (`zenodo.7013610` `Inst 2–7`, `CC BY 4.0`) — awaiting Mentor close/sign-off at Gate 2 |
| **#18** | Intern 13 | Single-block Day 3 LoRA smoke test does not prove full federated training fits in `8,192 MB` | Pending 15-min memory test / Mentor confirmation before Day 7 freeze |

### Remaining Day 6–7 Items (Gate 2: Final Proposal & Plan Freeze)
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D6-I13-01 | Intern 13 | Draft Architecture & memory estimate (one `<= 15 min` test) for Proposal Draft v1 | Needed before Day 7 morning polish |
| D6-ALL-01 | All | Review another team's Proposal Draft v1 (`>= 5` comments) | Pending link to other team's draft |
| D7-ALL-01 | All | Gate 2 (Day 7): fix peer comments (morning), 5-min update (afternoon), freeze 13-section proposal + analysis plan + GPU request | Handover Wk 1 Sec (`I2`) → Wk 2 Sec (`I3`) after Day 7 |

### Backlog (Week 2: Days 8–14)
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D8-I12-01 | Intern 12 | Run full 589-volume duplicate/header audit, freeze site split CSVs/JSON (`v1-frozen-d08`), verify zero overlap | After Day 7 freeze |
| D8-I13-01 | Intern 13 | Final env, 50-step VRAM sweep (`E0`), real `t_step` GPU-hour booking, 1-command runner CLI; take over task board | Closes Issue #18 |
| D9-I12-01 | Intern 12 | Verify dataset folders/paths match `src/data/` loader and spot-check sample scans | Wait on I3's frozen resolution & normalization |

---

## Quick Setup: Creating the Live GitHub Task Board

1. Open https://github.com/pewpewpaws/FedLoRA-Fair/projects → **Link a project** → **New project** → choose **Board** layout.
2. Name it `FedLoRA-Fair — Tasks`.
3. Configure columns: `Backlog` · `Ready` · `In Progress` · `In Review` · `Done`.
4. Add custom fields: `Owner` (Intern 11 / 12 / 13 / 14), `Day` (Day 1, Day 2, ...), `Area` (Research, Data, Model/FL, Eval/Ops).
5. Link open PRs/issues (`#13`, `#17`, `#18`) to the board.
