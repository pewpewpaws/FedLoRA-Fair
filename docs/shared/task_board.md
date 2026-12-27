# FedLoRA-Fair — Task Board (Updated Day 4 — Gate 1)

> **Maintained by:** Intern 12 (Week 1 Secretary — hands over to Intern 13 in Week 2).
> **GitHub Sync Note:** Repo (`pewpewpaws/FedLoRA-Fair`) is live on `main` (`baa9db5`). Live GitHub Projects board can still be linked at `https://github.com/pewpewpaws/FedLoRA-Fair/projects`. This snapshot reflects exact merged PRs and open items as of **2026-12-27**.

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

### In Review / Open PRs
| ID | Owner | Task | Status / Action Needed |
| :--- | :--- | :--- | :--- |
| D2-I13-01 | Intern 13 | SAM & LoRA literature review (**PR #6**) | **Open** — needs path fix (`docs/intern13/` & `docs/shared/paper_comparison.md` after PR #10) |
| D4-I14-01 | Intern 14 | Gate 1 decision criteria — support / no effect / harm (**PR #12**) | **Open** — awaiting review by **I3** |
| D2/D3-I12-01 | Intern 12 | Sync Day 2 paper notes, table rows 12–15, Day 3 license/case log, manifest, Secretary cleanup | **In PR** (`feat/intern12-day2-day3-sync`) |

### Open / Blocked (Day 4 — Gate 1)
| ID | Owner | Task | Blocker / Notes |
| :--- | :--- | :--- | :--- |
| D4-I11-01 | Intern 11 | Add `FedSA-LoRA` notes + 1-page Gate 1 gap statement & falsifiable hypothesis | Pending push/PR |
| D4-I12-01 | Intern 12 | Log 1 real Gate 1 data/split flaw as a GitHub Issue | Opening via `.github/ISSUE_TEMPLATE/bug_or_flaw.md` |
| D4-I12-02 | Intern 12 | Download & audit 5 open sites (97 cases); leave `I2CVB` pending Mentor approval | `I2CVB` restricted; `SAML` bundle unstated license; confirm split scheme (`70/15/15` vs `5-fold CV`) |
| D4-I13-01 | Intern 13 | Log 1 real Gate 1 plan flaw issue + align experiment scope/resolution with Mentor | Needed before I2 builds `src/data/` |
| D1-I12-05 | Intern 12 | Link live GitHub Projects board (optional web UI setup) | See steps below |

### Backlog (Day 5+)
| ID | Owner | Task | Notes |
| :--- | :--- | :--- | :--- |
| D5-I12-01 | Intern 12 | Patient-level split & leakage-check plan | Blocked on Gate 1 split scheme & dataset scope |
| D6-I12-01 | Intern 12 | Draft Dataset & leakage plan sections for proposal v1 | — |
| D8-I12-01 | Intern 12 | Freeze deterministic site split manifests & run zero-overlap audit | Wait until after Day 7 plan freeze |
| D9-I12-01 | Intern 12 | Build `src/data/` loader & preprocessing | Wait on I3's target image resolution & normalization |

---

## Quick Setup: Creating the Live GitHub Task Board

1. Open https://github.com/pewpewpaws/FedLoRA-Fair/projects → **Link a project** → **New project** → choose **Board** layout.
2. Name it `FedLoRA-Fair — Tasks`.
3. Configure columns: `Backlog` · `Ready` · `In Progress` · `In Review` · `Done`.
4. Add custom fields: `Owner` (Intern 11 / 12 / 13 / 14), `Day` (Day 1, Day 2, ...), `Area` (Research, Data, Model/FL, Eval/Ops).
5. Link open PRs/issues (including Gate 1 flaw issues) to the board.
