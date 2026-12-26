# Standardized Run-Log Specification (FedLoRA-Fair)

Role: **Evaluation & Experiments (Intern 14 / I4)**  
Review: **Any teammate who did not author the PR** (roles may rotate daily)

Every experiment and smoke test—**including failed runs**—must produce **one immutable JSON file** in:

```text
experiments/runs/<run_id>.json          # main experiments & ablations
experiments/smoke_tests/<run_id>.json   # short smoke tests & memory checks
```

One file per run avoids merge conflicts across feature branches and guarantees that every number in tables, plots, and the paper traces directly to a real logged run (Gate 4: 5-number trace).

## Naming Convention

```text
<day>-<method>-<agg>-s<seed>-<yyyymmdd-hhmmss>.json
```

Examples:
- `d01-smoke-none-s0-20261224-120000.json`
- `d11-fedavg_lora-ab-s42-20270103-141022.json`
- `d11-loss_weighted-b_only-s42-20270103-163510.json`

## Required Fields

| Field | Type | Rules |
|---|---|---|
| `run_id` | string | Unique ID matching the filename (without `.json`). |
| `day` | int | Project day `1` to `14`. |
| `owner` | string | One of `"I1"`, `"I2"`, `"I3"`, `"I4"`. |
| `status` | string | `"ok"` or `"failed"`. **Never delete failed runs.** |
| `error` | string or null | Required when `status == "failed"`; `null` when `status == "ok"`. |
| `git_commit` | string | 7–40 char hex commit SHA used for the run. |
| `git_dirty` | bool | `true` if there were uncommitted edits (`false` required for Gate 3/4 and paper tables). |
| `method` | string | e.g., `"smoke"`, `"centralized"`, `"fedavg_lora"`, `"qffl_lora"`, `"ffa_lora"`, `"loss_weighted"`. |
| `aggregation` | string | One of `"none"`, `"ab"`, `"b_only"`, `"product"`. |
| `weighting_params` | object | Method hyperparameters (e.g., `{"q": 2.0}` or `{"alpha": 1.0}`). Use `{}` if none. |
| `seed` | int | Random seed used (`>= 0`). Paper comparisons require **at least 3 seeds**. |
| `sites` | list[string] | Site codes included in the run (e.g., `["RUNMC", "BMC", "I2CVB", "UCL", "BIDMC", "HK"]`). Fallback floor: ≥4 sites. |
| `budget` | object | Equal-budget definition: `rounds`, `local_epochs`, `batch_size`, `max_steps` (int or null). |
| `split_version` | string | Split tag/hash (e.g., `"v1-frozen-d08"` or `"smoke-only"`). |
| `is_test_eval` | bool | **Must be `false` when `day < 7`** (no test data before Day 7). |
| `hardware` | object | `gpu_name` (string), `vram_limit_mb` (int, target `8192`), `peak_vram_mb` (number or null), `platform` (e.g., `"local"`, `"colab_t4"`). |
| `duration_sec` | number | Wall-clock runtime in seconds (`>= 0`). **Must be `<= 900` (15 min) when `day < 7`.** |
| `per_site_dice` | object or null | Map of `site_id -> Dice score [0, 1]` when `status == "ok"` and evaluated; `null` for smoke/failed runs. |
| `avg_dice` | number or null | Unweighted mean of `per_site_dice` values (must match within `1e-4` when provided). |
| `worst_site_dice` | number or null | Minimum of `per_site_dice` values (must match within `1e-4` when provided). |
| `artifact_paths` | list[string] | Relative or external paths to checkpoints/overlays (do **not** commit weights or MRI scans to git). |
| `command` | string | Exact command used to launch the run (for Gate 3 fresh-copy reruns). |
| `notes` | string | Short factual notes (e.g., why a run failed, OOM details, Colab disconnect). |

## Hard Rules Enforced by `scripts/validate_logs.py`

1. **No fabricated data:** `experiments/runs/` and `experiments/smoke_tests/` hold only real executed runs. Template examples live in `experiments/examples/` with `"is_template": true` and are excluded from tables.
2. **Keep failed runs:** Mark `"status": "failed"` and fill `"error"`. Do not overwrite or delete.
3. **Before Day 7 (`day < 7`):** `is_test_eval` must be `false` and `duration_sec` must be `<= 900` (15 minutes).
4. **Day 12 cutoff:** No new GPU runs after **15:00 on Day 12**.
5. **8 GB GPU reality check:** On larger cloud GPUs (e.g., Colab T4 with 15–16 GB VRAM), always record `gpu_name` and `peak_vram_mb`. The validator flags any run with `peak_vram_mb > 8192` as exceeding the 8 GB target.
6. **Equal budgets:** Compare `fedavg_lora`, `qffl_lora`, and `loss_weighted` only when `budget`, `sites`, and `split_version` match.

## Validate Locally

```bash
python3 scripts/validate_logs.py
python3 scripts/validate_logs.py --runs-dir experiments/smoke_tests
```

To verify the template file parses correctly:

```bash
python3 scripts/validate_logs.py --check-template
```
