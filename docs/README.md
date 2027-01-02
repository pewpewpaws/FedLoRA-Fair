# Documentation Layout

Docs are organized by ownership so each intern works in their own folder while shared specs live in `docs/shared/`:

```text
docs/
├── shared/          # Team-wide specs & trackers
│   ├── paper_comparison.md
│   ├── run_log_spec.md
│   └── task_board.md
├── intern11/        # Intern 11 — Research & Methods
│   ├── day1_paper_notes.md
│   ├── day2_research_paper_notes.md
│   ├── day3_baselines.md
│   ├── day4_gate1_gap_and_hypothesis.md
│   ├── day5_weighting_and_combining.md
│   └── day6_proposal_research_methods.md
├── intern12/        # Intern 12 — Data & Splits (Week 1 Secretary)
│   ├── day2_data_paper_notes.md
│   ├── day3_license_and_case_log.md
│   ├── day5_split_and_leakage_plan.md
│   └── day6_proposal_dataset_leakage.md
├── intern13/        # Intern 13 — Model & Federation (Week 2 Secretary)
│   ├── day2_daily_report_intern13.md
│   ├── day2_model_paper_notes.md
│   ├── day3_daily_report_intern13.md
│   ├── day4_gate1_memory_intern13.md
│   └── day5_architecture_intern13.md
└── intern14/        # Intern 14 — Evaluation & Experiments
    ├── day2_eval_paper_notes.md
    ├── day3_metric_definitions.md
    ├── day4_gate1_decision_criteria.md
    ├── day5_analysis_plan_v1.md
    └── day6_proposal_eval_risks.md
```

## Rules
- Put your personal daily notes, reports, and drafts in `docs/intern11/`..`docs/intern14/`.
- Update `docs/shared/` only for shared team docs (comparison table, run-log spec, task board).
- Keep `data/`, `env/`, `experiments/`, `notebooks/`, `scripts/`, `src/`, `tests/`, and `.github/` at the repo root so scripts, notebooks, and validators keep working without path changes.
