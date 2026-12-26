# Experiment & Smoke-Test Run Logs

- Put **real logged experiment runs only** in `experiments/runs/<run_id>.json`.
- Put **pre-Day-7 / quick hardware smoke tests** in `experiments/smoke_tests/<run_id>.json`.
- **One file per run**, immutable once logged. Never edit numbers by hand.
- **Keep failed runs** with `"status": "failed"` and an `"error"` message.
- **Never commit** model checkpoints (`*.pth`, `*.pt`, `*.safetensors`), MRI scans, or raw data to git.
- Template format (not a real run): [example_run.template.json](examples/example_run.template.json).
- Full schema & rules: [run_log_spec.md](../docs/shared/run_log_spec.md).

Validate before opening a PR:

```bash
python3 scripts/validate_logs.py
python3 scripts/validate_logs.py --runs-dir experiments/smoke_tests
```
