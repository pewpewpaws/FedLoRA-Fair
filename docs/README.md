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
│   └── day3_baselines.md
├── intern12/        # Intern 12 — Data & Splits (Week 1 Secretary)
├── intern13/        # Intern 13 — Model & Federation (Week 2 Secretary)
│   └── day3_daily_report_intern13.md
└── intern14/        # Intern 14 — Evaluation & Experiments
```

## Rules
- Put your personal daily notes, reports, and drafts in `docs/intern11/`..`docs/intern14/`.
- Update `docs/shared/` only for shared team docs (comparison table, run-log spec, task board).
- Keep `data/`, `env/`, `experiments/`, `notebooks/`, `scripts/`, `src/`, `tests/`, and `.github/` at the repo root so scripts, notebooks, and validators keep working without path changes.
