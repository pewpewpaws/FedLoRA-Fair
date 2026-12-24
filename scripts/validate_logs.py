#!/usr/bin/env python3
"""Validate FedLoRA-Fair JSON run logs in experiments/runs/ (or smoke_tests/).

Uses Python standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REQUIRED_KEYS = {
    "run_id",
    "day",
    "owner",
    "status",
    "error",
    "git_commit",
    "git_dirty",
    "method",
    "aggregation",
    "weighting_params",
    "seed",
    "sites",
    "budget",
    "split_version",
    "is_test_eval",
    "hardware",
    "duration_sec",
    "per_site_dice",
    "avg_dice",
    "worst_site_dice",
    "artifact_paths",
    "command",
    "notes",
}

VALID_OWNERS = {"I1", "I2", "I3", "I4"}
VALID_STATUSES = {"ok", "failed"}
VALID_AGGREGATIONS = {"none", "ab", "b_only", "product"}
HEX_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
BUDGET_KEYS = {"rounds", "local_epochs", "batch_size", "max_steps"}
HARDWARE_KEYS = {"gpu_name", "vram_limit_mb", "peak_vram_mb", "platform"}


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_log(path: Path, allow_template: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path}: invalid JSON ({exc})"], warnings

    if not isinstance(data, dict):
        return [f"{path}: root must be a JSON object"], warnings

    if data.get("is_template") and not allow_template:
        errors.append(f"{path}: template file must not be placed in a real run-log directory")

    missing = sorted(REQUIRED_KEYS - set(data.keys()))
    if missing:
        errors.append(f"{path}: missing required keys: {', '.join(missing)}")
        return errors, warnings

    if not allow_template and data["run_id"] != path.stem:
        errors.append(f"{path}: run_id '{data['run_id']}' does not match filename stem '{path.stem}'")

    day = data["day"]
    if not isinstance(day, int) or isinstance(day, bool) or not (1 <= day <= 14):
        errors.append(f"{path}: 'day' must be an integer in [1, 14]")

    if data["owner"] not in VALID_OWNERS:
        errors.append(f"{path}: 'owner' must be one of {sorted(VALID_OWNERS)}")

    status = data["status"]
    if status not in VALID_STATUSES:
        errors.append(f"{path}: 'status' must be one of {sorted(VALID_STATUSES)}")
    elif status == "failed" and (not isinstance(data["error"], str) or not data["error"].strip()):
        errors.append(f"{path}: failed run must include a non-empty 'error' message")
    elif status == "ok" and data["error"] is not None:
        errors.append(f"{path}: 'ok' run must set 'error' to null")

    if not isinstance(data["git_commit"], str) or not HEX_SHA_RE.match(data["git_commit"]):
        errors.append(f"{path}: 'git_commit' must be a 7-40 char lowercase hex SHA")

    if not isinstance(data["git_dirty"], bool):
        errors.append(f"{path}: 'git_dirty' must be a boolean")
    elif data["git_dirty"]:
        warnings.append(f"{path}: git_dirty=true (clean commit required for Gate 3/4 and paper tables)")

    if data["aggregation"] not in VALID_AGGREGATIONS:
        errors.append(f"{path}: 'aggregation' must be one of {sorted(VALID_AGGREGATIONS)}")

    if not isinstance(data["weighting_params"], dict):
        errors.append(f"{path}: 'weighting_params' must be an object")

    seed = data["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        errors.append(f"{path}: 'seed' must be a non-negative integer")

    sites = data["sites"]
    if not isinstance(sites, list) or not sites or not all(isinstance(s, str) and s for s in sites):
        errors.append(f"{path}: 'sites' must be a non-empty list of site IDs")

    budget = data["budget"]
    if not isinstance(budget, dict) or not BUDGET_KEYS.issubset(budget.keys()):
        errors.append(f"{path}: 'budget' must include keys: {', '.join(sorted(BUDGET_KEYS))}")

    if not isinstance(data["is_test_eval"], bool):
        errors.append(f"{path}: 'is_test_eval' must be a boolean")
    elif isinstance(day, int) and day < 7 and data["is_test_eval"]:
        errors.append(f"{path}: rule violation — no test data allowed before Day 7 (day={day})")

    duration = data["duration_sec"]
    if not is_number(duration) or duration < 0:
        errors.append(f"{path}: 'duration_sec' must be a non-negative number")
    elif isinstance(day, int) and day < 7 and duration > 900:
        errors.append(f"{path}: rule violation — pre-Day-7 runs must be <= 900s / 15 min (got {duration}s)")

    hardware = data["hardware"]
    if not isinstance(hardware, dict) or not HARDWARE_KEYS.issubset(hardware.keys()):
        errors.append(f"{path}: 'hardware' must include keys: {', '.join(sorted(HARDWARE_KEYS))}")
    else:
        peak = hardware["peak_vram_mb"]
        if peak is not None:
            if not is_number(peak) or peak < 0:
                errors.append(f"{path}: 'hardware.peak_vram_mb' must be a non-negative number or null")
            elif peak > 8192:
                warnings.append(f"{path}: peak_vram_mb={peak} exceeds 8 GB (8192 MB) target")

    per_site = data["per_site_dice"]
    avg_dice = data["avg_dice"]
    worst_dice = data["worst_site_dice"]
    if per_site is not None:
        if not isinstance(per_site, dict) or not per_site:
            errors.append(f"{path}: 'per_site_dice' must be a non-empty object or null")
        else:
            bad_scores = [k for k, v in per_site.items() if not is_number(v) or not (0.0 <= v <= 1.0)]
            if bad_scores:
                errors.append(f"{path}: invalid Dice values (must be in [0, 1]) for: {', '.join(bad_scores)}")
            else:
                values = list(per_site.values())
                expected_avg = sum(values) / len(values)
                expected_worst = min(values)
                if avg_dice is None or not is_number(avg_dice) or abs(avg_dice - expected_avg) > 1e-4:
                    errors.append(f"{path}: 'avg_dice' ({avg_dice}) does not match mean(per_site_dice) ({expected_avg:.6f})")
                if worst_dice is None or not is_number(worst_dice) or abs(worst_dice - expected_worst) > 1e-4:
                    errors.append(f"{path}: 'worst_site_dice' ({worst_dice}) does not match min(per_site_dice) ({expected_worst:.6f})")
    elif avg_dice is not None or worst_dice is not None:
        errors.append(f"{path}: 'avg_dice' and 'worst_site_dice' must be null when 'per_site_dice' is null")

    if not isinstance(data["artifact_paths"], list) or not all(isinstance(p, str) for p in data["artifact_paths"]):
        errors.append(f"{path}: 'artifact_paths' must be a list of strings")

    if not isinstance(data["command"], str) or not data["command"].strip():
        errors.append(f"{path}: 'command' must be a non-empty string")

    if not isinstance(data["notes"], str):
        errors.append(f"{path}: 'notes' must be a string")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate FedLoRA-Fair JSON run logs.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("experiments/runs"),
        help="Directory containing immutable run JSON files (default: experiments/runs)",
    )
    parser.add_argument(
        "--check-template",
        action="store_true",
        help="Validate experiments/examples/example_run.template.json instead of experiments/runs/",
    )
    args = parser.parse_args()

    if args.check_template:
        files = [Path("experiments/examples/example_run.template.json")]
        allow_template = True
    else:
        if not args.runs_dir.exists():
            print(f"ERROR: directory not found: {args.runs_dir}")
            return 1
        files = sorted(args.runs_dir.glob("*.json"))
        allow_template = False

    if not files:
        print(f"OK: no run log files found in {args.runs_dir}")
        return 0

    all_errors: list[str] = []
    all_warnings: list[str] = []
    for path in files:
        errs, warns = validate_log(path, allow_template=allow_template)
        all_errors.extend(errs)
        all_warnings.extend(warns)

    for warning in all_warnings:
        print(f"WARN: {warning}")
    for error in all_errors:
        print(f"ERROR: {error}")

    if all_errors:
        print(f"FAILED: {len(all_errors)} error(s) across {len(files)} file(s).")
        return 1

    print(f"OK: validated {len(files)} file(s) with {len(all_warnings)} warning(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
