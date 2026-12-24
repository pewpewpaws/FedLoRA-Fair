## Summary
- **Project Day:** Day __
- **Author (Name / Role Today):** 
- **Reviewer (any teammate who did not author this PR):** 
- **Related Issue(s):** #

## What Changed & Evidence Link (for 17:30 daily report)
- 

## Handoff (for daily role rotation)
- **Done (link):** 
- **Next step:** 
- **Blocker:** 

## Checklist
- [ ] Work is on a feature branch (no direct pushes to `main`).
- [ ] No model checkpoints, MRI scans, or raw data committed to git.
- [ ] No fabricated, smoothed, or hand-edited numbers — every metric traces to `experiments/runs/<run_id>.json`.
- [ ] Failed runs (if any) are kept in `experiments/runs/` (or `experiments/smoke_tests/`) with `"status": "failed"` and `"error"`.
- [ ] `python3 scripts/validate_logs.py` passes (if run logs were added/touched).
- [ ] If **before Day 7**: GPU runs ≤ 15 min, no tuning, **no test data**.
- [ ] If **after Day 7**: any plan change has Mentor approval linked.
- [ ] Claims stay honest (no unproven "state-of-the-art" or "novel"; wide error bars reported for small sites).
- [ ] Peak VRAM (`peak_vram_mb`) and GPU name recorded for any GPU run.
