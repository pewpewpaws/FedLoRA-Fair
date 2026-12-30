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
from typing import Dict, List, Tuple

from verify_dataset import load_manifest, scan_site_dir

SLICE_NAME_RE = re.compile(r"(?:^|[_\-.])(slice|slc|z)[_\-.]?\d+(?:$|[_\-.])", re.IGNORECASE)


def find_presliced_ids(case_ids: List[str]) -> List[str]:
    """Return case IDs that look like pre-sliced 2D files rather than 3D volumes."""
    return [cid for cid in case_ids if SLICE_NAME_RE.search(cid)]


def load_institution_map(inst_map_path: Path) -> Dict[str, List[str]]:
    """Read a Zenodo 7013610-style institution.txt mapping file.

    Accepts lines formatted as `<case_id> <inst_id>` (whitespace or comma separated),
    ignoring blank lines and comments (`#`). Returns `{inst_label: [case_id, ...]}`.
    """
    groups: Dict[str, List[str]] = {}
    for line in inst_map_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = re.split(r"[\s,]+", stripped)
        if len(parts) < 2:
            continue
        cid, inst = parts[0], parts[1]
        if cid.lower() in ("case_id", "id", "patient_id"):
            continue
        groups.setdefault(inst, []).append(cid)
    return {k: sorted(set(v)) for k, v in sorted(groups.items())}


def scan_flat_dir_excluding_macosx(data_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    """Scan a flat directory for paired volumes while skipping __MACOSX and ._* junk."""
    images: Dict[str, Path] = {}
    masks: Dict[str, Path] = {}
    if not data_dir.exists():
        return images, masks
    from verify_dataset import is_mask_file, is_volume_file, normalize_case_id

    for p in sorted(data_dir.rglob("*")):
        if "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        if not is_volume_file(p):
            continue
        cid = normalize_case_id(p)
        if is_mask_file(p):
            masks[cid] = p
        else:
            images[cid] = p
    return images, masks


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
    parser.add_argument("--train-ratio", type=float, default=0.60)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument(
        "--min-test-cases",
        type=int,
        default=0,
        help="Optional hard minimum test cases per non-empty site (exits 2 if violated; always warns if < 4).",
    )
    parser.add_argument("--allow-partial", action="store_true", help="Write splits even if some sites are empty.")
    parser.add_argument(
        "--allow-slice-names",
        action="store_true",
        help="Bypass the pre-sliced 2D filename leakage guard (not recommended).",
    )
    parser.add_argument(
        "--institution-map",
        type=Path,
        default=None,
        help="Optional institution.txt path (e.g., zenodo.7013610) for flat directories; skips __MACOSX/ and ._* files.",
    )
    parser.add_argument(
        "--include-institutions",
        type=str,
        default=None,
        help="Optional comma-separated institution IDs to include when using --institution-map (e.g., 2,3,4,5,6,7).",
    )
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio < 0 or (args.train_ratio + args.val_ratio) >= 1.0:
        print("ERROR: Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1.0.", file=sys.stderr)
        return 2

    rows = load_manifest(args.manifest) if args.institution_map is None else []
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
    total_paired = 0
    empty_sites: List[str] = []
    seen_case_sites: Dict[str, List[str]] = {}

    if args.institution_map is not None:
        inst_groups = load_institution_map(args.institution_map)
        allowed = (
            {x.strip() for x in args.include_institutions.split(",") if x.strip()}
            if args.include_institutions
            else None
        )
        if allowed is not None:
            inst_groups = {k: v for k, v in inst_groups.items() if k in allowed}
        flat_images, flat_masks = scan_flat_dir_excluding_macosx(args.data_dir)
        all_site_codes = [f"INST{k}" for k in inst_groups.keys()]
        site_sources = [
            (f"INST{inst_id}", {c: flat_images[c] for c in cids if c in flat_images}, {c: flat_masks[c] for c in cids if c in flat_masks})
            for inst_id, cids in inst_groups.items()
        ]
    else:
        all_site_codes = [r["site_code"] for r in rows]
        site_sources = []
        for row in rows:
            site = row["site_code"]
            images, masks = scan_site_dir(args.data_dir / site)
            site_sources.append((site, images, masks))

    for idx, (site, images, masks) in enumerate(site_sources):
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

    small_test_sites: Dict[str, int] = {}
    min_n_test: int | None = None
    for site, info in in_domain["sites"].items():
        n_test = info["counts"]["test"]
        if info["counts"]["train"] + info["counts"]["val"] + n_test == 0:
            continue
        min_n_test = n_test if min_n_test is None else min(min_n_test, n_test)
        if n_test < 4:
            small_test_sites[site] = n_test
    in_domain["min_n_test"] = min_n_test
    in_domain["small_test_sites"] = small_test_sites

    if small_test_sites:
        print(
            f"WARNING: Small per-site test set(s) detected (n_test < 4): {small_test_sites}. "
            "Patient-level bootstrap CIs will be very wide (see Issue #13).",
            file=sys.stderr,
        )

    if args.min_test_cases > 0:
        below_min = {
            site: info["counts"]["test"]
            for site, info in in_domain["sites"].items()
            if (info["counts"]["train"] + info["counts"]["val"] + info["counts"]["test"]) > 0
            and info["counts"]["test"] < args.min_test_cases
        }
        if below_min:
            print(
                f"ERROR: Site(s) below --min-test-cases={args.min_test_cases}: {below_min}. "
                "Adjust ratios (e.g., 60/20/20) or switch to cross-validation (see Issue #13).",
                file=sys.stderr,
            )
            return 2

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
