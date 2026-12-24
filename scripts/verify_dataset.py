#!/usr/bin/env python3
"""Verify downloaded multi-site prostate MRI files against site_manifest.csv.

Supports common medical imaging formats (.nii, .nii.gz, .mhd, .nrrd) and
paired image/mask naming conventions (e.g., Case00.nii.gz + Case00_segmentation.nii.gz,
or separate images/ and masks/ subdirectories).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SUPPORTED_SUFFIXES = (".nii.gz", ".nii", ".mhd", ".nrrd")
MASK_HINTS = ("segmentation", "seg", "mask", "label", "gt")


def is_volume_file(path: Path) -> bool:
    name = path.name.lower()
    return path.is_file() and any(name.endswith(s) for s in SUPPORTED_SUFFIXES)


def strip_suffix(name: str) -> str:
    lower = name.lower()
    for s in SUPPORTED_SUFFIXES:
        if lower.endswith(s):
            return name[: -len(s)]
    return name


def is_mask_file(path: Path) -> bool:
    stem = strip_suffix(path.name).lower()
    parent_names = {p.lower() for p in path.parts}
    if any(h in parent_names for h in ("masks", "mask", "labels", "label", "segs", "segmentations")):
        return True
    tokens = re.split(r"[_\-.]+", stem)
    return any(t in MASK_HINTS for t in tokens)


def normalize_case_id(path: Path) -> str:
    stem = strip_suffix(path.name)
    # Remove trailing mask hint tokens such as _segmentation, _seg, _mask, _gt, _label
    cleaned = re.sub(
        r"([_\-.]+(segmentation|seg|mask|label|gt))+$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return cleaned


def scan_site_dir(site_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    images: Dict[str, Path] = {}
    masks: Dict[str, Path] = {}
    if not site_dir.exists():
        return images, masks

    for p in sorted(site_dir.rglob("*")):
        if not is_volume_file(p):
            continue
        cid = normalize_case_id(p)
        if is_mask_file(p):
            masks[cid] = p
        else:
            images[cid] = p
    return images, masks


def load_manifest(manifest_path: Path) -> List[Dict[str, str]]:
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify multi-site prostate MRI dataset folders.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing per-site folders (default: data/raw).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/metadata/site_manifest.csv"),
        help="Path to site_manifest.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write a JSON verification report.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any site is missing cases or has unpaired images/masks.",
    )
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"ERROR: Manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    rows = load_manifest(args.manifest)
    report: Dict[str, object] = {
        "data_dir": str(args.data_dir),
        "manifest": str(args.manifest),
        "sites": {},
    }

    total_expected = 0
    total_images = 0
    total_paired = 0
    all_ok = True

    header = f"{'SITE':<8} {'EXPECTED':>8} {'IMAGES':>8} {'MASKS':>8} {'PAIRED':>8}  STATUS"
    print(header)
    print("-" * len(header))

    for row in rows:
        site = row["site_code"]
        expected = int(row["expected_cases"])
        total_expected += expected

        site_dir = args.data_dir / site
        images, masks = scan_site_dir(site_dir)
        img_ids = set(images.keys())
        msk_ids = set(masks.keys())
        paired = sorted(img_ids & msk_ids)
        unpaired_images = sorted(img_ids - msk_ids)
        unpaired_masks = sorted(msk_ids - img_ids)

        total_images += len(images)
        total_paired += len(paired)

        if len(images) == 0 and len(masks) == 0:
            status = "MISSING"
            all_ok = False
        elif len(paired) == expected and not unpaired_images and not unpaired_masks:
            status = "OK"
        else:
            status = "CHECK"
            all_ok = False

        print(
            f"{site:<8} {expected:>8} {len(images):>8} {len(masks):>8} {len(paired):>8}  {status}"
        )

        report["sites"][site] = {
            "expected_cases": expected,
            "images_found": len(images),
            "masks_found": len(masks),
            "paired_cases": len(paired),
            "unpaired_images": unpaired_images,
            "unpaired_masks": unpaired_masks,
            "status": status,
        }

    print("-" * len(header))
    print(f"{'TOTAL':<8} {total_expected:>8} {total_images:>8} {'-':>8} {total_paired:>8}")

    report["summary"] = {
        "total_expected": total_expected,
        "total_images": total_images,
        "total_paired": total_paired,
        "all_ok": all_ok,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved verification report to {args.out}")

    if args.strict and not all_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
