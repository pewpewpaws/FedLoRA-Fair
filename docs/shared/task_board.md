# FedLoRA-Fair — Task Board (Updated 2026-12-28)

> **Maintained by:** Intern 12 (Week 1 Secretary — hands over to Intern 13 in Week 2).
> **GitHub Sync Note:** `pewpewpaws/FedLoRA-Fair` `main` is at `383ce94`. Reflects exact merged PRs, open PRs, and open issues verified on **2026-12-28**. Live GitHub Projects board can be linked at `https://github.com/pewpewpaws/FedLoRA-Fair/projects`.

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
| D2-I13-01 | Intern 13 | SAM & LoRA literature review (rebased onto `docs/intern13/`, table rows 16–19; replaces closed PR #6) | **PR #16** (merged) |

### In Review / Open PRs
| ID | Owner | Task | Status / Action Needed |
| :--- | :--- | :--- | :--- |
| D4-I13-02 | Intern 13 | Gate 1 memory feasibility risk & mitigation (**PR #19**) | **Open** — reviewed by **I2** (`I2 → I3`) |
| OPS-02 | Intern 12 | Repo sync, stale docs cleanup, Issue #17 candidates, `create_splits.py` pre-sliced leakage guard (**PR #20**) | **Open** (`0dd0058`) |
| D4-I11-01 | Intern 11 | Gate 1 research gap, falsifiable hypothesis, and `FedSA-LoRA` table row (**PR #21**) | **Open** |
| D5-I11-01 | Intern 11 | Day 5 weighting function & LoRA combining note (**PR #22**) | **Open** |
| D5-I12-01 | Intern 12 | Day 5 split & leakage plan (`zenodo.7013610` `Inst 2–7`, citations, `--institution-map`) | **In PR** (`feat/intern12-day5-split-plan`, stacked on PR #20) |

### Open Issues (Gate 1 Blockers)
| Issue | Owner | Summary | Decision / Action Needed |
| :--- | :--- | :--- | :--- |
| **#13** | Intern 12 | `n_test = 2` on `UCL`/`BIDMC`/`HK` under `70/15/15` breaks Gate 1 bootstrap CIs (+ Radboud overlap & I2CVB license) | Proposed resolution in `day5_split_and_leakage_plan.md` (`zenodo.7013610` `Inst 2–7` + `60/20/20`) — awaiting Mentor sign-off |
| **#17** | Intern 14 / 12 | `I2CVB` is non-open / restricted; team requires **6 open-licensed sites** (no `SAML` GDrive bundle) | Proposed resolution: **`zenodo.7013610` `Inst 2–7` (`CC BY 4.0`, 6 balanced sites)** — awaiting Mentor sign-off |
| **#18** | Intern 13 | Single-block Day 3 LoRA smoke test does not prove full federated training fits in `8,192 MB` | Mentor confirmation of baseline placement & pre-comparison 2-client handoff test |

### Open / Pending (Not Yet in Repo)
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D4-I11-01 | Intern 11 | Add `FedSA-LoRA` notes + 1-page Gate 1 gap statement & falsifiable hypothesis | Pending PR |
| D4-I12-02 | Intern 12 | Download & audit remaining open sites (`RUNMC`, `BMC`, and approved 6th site) + `PROMISE12` site-ID mapping + Radboud dedup | `PROMISE12` (50 paired) audited on `D:\`; awaiting Issue #17 decision |
| D1-I12-05 | Intern 12 | Link live GitHub Projects board (web UI) | Optional; steps below |

### Backlog (Day 5+)
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D5-I12-01 | Intern 12 | Patient-level split & leakage-check plan | **Done** in `docs/intern12/day5_split_and_leakage_plan.md` (proposed for Day 7 freeze) |
| D6-I12-01 | Intern 12 | Draft Dataset & leakage plan sections for proposal v1 | — |
| D8-I12-01 | Intern 12 | Freeze deterministic site split manifests & run zero-overlap audit | Wait until after Day 7 plan freeze |
| D9-I12-01 | Intern 12 | Build `src/data/` loader & preprocessing | Wait on I3's target image resolution & normalization |

---

## Quick Setup: Creating the Live GitHub Task Board

1. Open https://github.com/pewpewpaws/FedLoRA-Fair/projects → **Link a project** → **New project** → choose **Board** layout.
2. Name it `FedLoRA-Fair — Tasks`.
3. Configure columns: `Backlog` · `Ready` · `In Progress` · `In Review` · `Done`.
4. Add custom fields: `Owner` (Intern 11 / 12 / 13 / 14), `Day` (Day 1, Day 2, ...), `Area` (Research, Data, Model/FL, Eval/Ops).
5. Link open PRs/issues (`#13`, `#17`, `#18`, `#19`) to the board.
