#!/usr/bin/env python3
"""Export frozen per-site split JSON to CSV and enforce zero-overlap assertions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Set


def main() -> int:
    parser = argparse.ArgumentParser(description="Export frozen split JSON to CSV and verify zero overlap.")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.split_json.read_text(encoding="utf-8"))
    sites = data["sites"]
    seed = data["seed"]
    ratios = data["ratios"]

    global_seen: Dict[str, str] = {}
    rows = []
    per_site_summary = {}

    for site in sorted(sites.keys()):
        splits = sites[site]["splits"]
        seen_sets: Dict[str, Set[str]] = {}
        for split_name in ("train", "val", "test"):
            ids = [entry["case_id"] for entry in splits[split_name]]
            seen_sets[split_name] = set(ids)
            if len(ids) != len(set(ids)):
                print(f"ERROR: Duplicate case_id inside {site}/{split_name}", file=sys.stderr)
                return 2
            for entry in splits[split_name]:
                cid = entry["case_id"]
                if cid in global_seen:
                    print(
                        f"ERROR: Cross-split or cross-site overlap for {cid}: {global_seen[cid]} vs {site}/{split_name}",
                        file=sys.stderr,
                    )
                    return 2
                global_seen[cid] = f"{site}/{split_name}"
                rows.append(
                    {
                        "site": site,
                        "split": split_name,
                        "case_id": cid,
                        "image": entry["image"],
                        "mask": entry["mask"],
                        "seed": seed,
                        "train_ratio": ratios["train"],
                        "val_ratio": ratios["val"],
                        "test_ratio": ratios["test"],
                    }
                )
        assert seen_sets["train"].isdisjoint(seen_sets["val"])
        assert seen_sets["train"].isdisjoint(seen_sets["test"])
        assert seen_sets["val"].isdisjoint(seen_sets["test"])
        per_site_summary[site] = {k: len(v) for k, v in seen_sets.items()}

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["site", "split", "case_id", "image", "mask", "seed", "train_ratio", "val_ratio", "test_ratio"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"VERIFIED ZERO OVERLAP across {len(global_seen)} unique patient IDs in {len(sites)} sites.")
    print(f"Per-site counts: {json.dumps(per_site_summary)}")
    print(f"Wrote {args.out_csv} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
