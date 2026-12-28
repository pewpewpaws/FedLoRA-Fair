#!/usr/bin/env python3
"""Generate deterministic per-site train/val/test splits for FedLoRA-Fair.

Uses the verified case pairing rules from verify_dataset.py and writes:
  1. Per-site split manifest JSON (seed, ratios, and case lists per site)
  2. Leave-one-site-out (LOSO) domain-generalization manifest JSON
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

from verify_dataset import load_manifest, scan_site_dir

SLICE_NAME_RE = re.compile(r"(?:^|[_\-.])(slice|slc|z)[_\-.]?\d+(?:$|[_\-.])", re.IGNORECASE)


def find_presliced_ids(case_ids: List[str]) -> List[str]:
    """Return case IDs that look like pre-sliced 2D files rather than 3D volumes."""
    return [cid for cid in case_ids if SLICE_NAME_RE.search(cid)]


def split_cases(
    cases: List[str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[str]]:
    shuffled = list(sorted(cases))
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": shuffled, "val": [], "test": []}
    if n == 2:
        return {"train": [shuffled[0]], "val": [], "test": [shuffled[1]]}

    n_train = max(1, round(n * train_ratio))
    n_val = 0 if val_ratio == 0 else max(1, round(n * val_ratio))
    # Always preserve at least 1 test case when n >= 3
    if n_train + n_val >= n:
        n_train = max(1, n - n_val - 1)
    n_test = n - n_train - n_val
    if n_test < 1:
        n_test = 1
        if n_train > 1:
            n_train -= 1
        elif n_val > 0:
            n_val -= 1

    train = sorted(shuffled[:n_train])
    val = sorted(shuffled[n_train : n_train + n_val])
    test = sorted(shuffled[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def _rel_or_abs(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def build_relative_entries(
    site: str,
    case_ids: List[str],
    images: Dict[str, Path],
    masks: Dict[str, Path],
    root: Path,
) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for cid in case_ids:
        img_rel = _rel_or_abs(images[cid], root)
        msk_rel = _rel_or_abs(masks[cid], root)
        entries.append({"site": site, "case_id": cid, "image": img_rel, "mask": msk_rel})
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Create deterministic prostate MRI splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/site_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--allow-partial", action="store_true", help="Write splits even if some sites are empty.")
    parser.add_argument(
        "--allow-slice-names",
        action="store_true",
        help="Bypass the pre-sliced 2D filename leakage guard (not recommended).",
    )
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio < 0 or (args.train_ratio + args.val_ratio) >= 1.0:
        print("ERROR: Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1.0.", file=sys.stderr)
        return 2

    rows = load_manifest(args.manifest)
    test_ratio = round(1.0 - args.train_ratio - args.val_ratio, 4)

    in_domain: Dict[str, object] = {
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": test_ratio,
        },
        "data_dir": args.data_dir.as_posix(),
        "sites": {},
    }
    all_site_codes = [r["site_code"] for r in rows]
    total_paired = 0
    empty_sites: List[str] = []
    seen_case_sites: Dict[str, List[str]] = {}

    for idx, row in enumerate(rows):
        site = row["site_code"]
        images, masks = scan_site_dir(args.data_dir / site)
        paired = sorted(set(images.keys()) & set(masks.keys()))
        if not args.allow_slice_names:
            suspected = find_presliced_ids(paired)
            if suspected:
                sample = ", ".join(suspected[:5])
                print(
                    f"ERROR: Site '{site}' contains filenames that look pre-sliced ({sample}). "
                    "Split strictly by 3D patient/volume ID BEFORE slicing to prevent patient leakage "
                    "(or pass --allow-slice-names if verified false positive).",
                    file=sys.stderr,
                )
                return 2
        for cid in paired:
            seen_case_sites.setdefault(cid, []).append(site)
        if not paired:
            empty_sites.append(site)
        total_paired += len(paired)

        # Derive a distinct, reproducible per-site seed from the global seed
        site_splits = split_cases(paired, args.train_ratio, args.val_ratio, seed=args.seed + idx * 101)
        in_domain["sites"][site] = {
            "counts": {k: len(v) for k, v in site_splits.items()},
            "splits": {
                k: build_relative_entries(site, v, images, masks, args.repo_root)
                for k, v in site_splits.items()
            },
        }

    cross_site_dups = {cid: sites for cid, sites in seen_case_sites.items() if len(sites) > 1}
    if cross_site_dups:
        print(
            f"WARNING: {len(cross_site_dups)} case_id(s) appear in multiple site folders "
            f"(sample: {list(cross_site_dups.items())[:5]}). Verify zero cross-site patient overlap "
            "before freezing splits.",
            file=sys.stderr,
        )

    if total_paired == 0 or (empty_sites and not args.allow_partial):
        print(
            f"No complete dataset ready to split (paired={total_paired}, empty_sites={empty_sites}). "
            "Download and process the 6 sites first, or pass --allow-partial.",
            file=sys.stderr,
        )
        return 1

    loso = {
        "seed": args.seed,
        "description": "Leave-one-site-out (LOSO) folds for cross-site fairness and generalization.",
        "folds": {
            held_out: {
                "train_sites": [s for s in all_site_codes if s != held_out],
                "test_site": held_out,
            }
            for held_out in all_site_codes
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.out_dir / f"in_domain_seed{args.seed}.json"
    loso_path = args.out_dir / "loso_folds.json"
    split_path.write_text(json.dumps(in_domain, indent=2), encoding="utf-8")
    loso_path.write_text(json.dumps(loso, indent=2), encoding="utf-8")

    print(f"Wrote {split_path} ({total_paired} paired cases)")
    print(f"Wrote {loso_path} ({len(all_site_codes)} folds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
