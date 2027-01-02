#!/usr/bin/env python3
"""Verify frozen Day 8 splits against institution/trial maps and (optionally) data.zip.

On CPU without data.zip:
  - Checks CSV <-> JSON 1:1 parity, zero intra/cross-site overlap, min_n_test >= 4,
    pre-sliced filename guard, and exact match to institution.txt & trial.txt.
On Colab/Drive with --zip /path/to/data.zip:
  - Also confirms every frozen case_id has a readable paired image + mask inside data.zip
    (skipping __MACOSX/ and ._*), non-empty whole-gland mask (class 4 | 5), and non-collapsed
    intensity range (p99 - p01 > 0), and writes per-site spot-check diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_zenodo7013610 import (
    classify_member,
    load_id_map,
    parse_nii_header,
    percentiles,
    read_nii_array,
)
from create_splits import find_presliced_ids


def verify_splits_metadata(
    split_json: Path,
    split_csv: Path,
    inst_path: Path | None = None,
    trial_path: Path | None = None,
) -> Dict[str, object]:
    jdata = json.loads(split_json.read_text(encoding="utf-8"))
    with split_csv.open("r", newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))

    json_entries: Dict[str, tuple] = {}
    per_site: Dict[str, Dict[str, int]] = {}
    all_case_ids: List[str] = []

    for site, info in jdata["sites"].items():
        per_site[site] = {}
        sets: Dict[str, Set[str]] = {}
        for split_name in ("train", "val", "test"):
            entries = info["splits"][split_name]
            ids = [e["case_id"] for e in entries]
            assert len(ids) == len(set(ids)), f"Duplicate within {site}/{split_name}"
            sets[split_name] = set(ids)
            per_site[site][split_name] = len(ids)
            all_case_ids.extend(ids)
            for e in entries:
                cid = e["case_id"]
                assert cid not in json_entries, f"Overlap for {cid}: {json_entries[cid]} vs {(site, split_name)}"
                json_entries[cid] = (site, split_name)
        assert sets["train"].isdisjoint(sets["val"])
        assert sets["train"].isdisjoint(sets["test"])
        assert sets["val"].isdisjoint(sets["test"])

    assert not find_presliced_ids(all_case_ids), "Pre-sliced filename detected in frozen splits!"

    csv_entries = {r["case_id"]: (r["site"], r["split"]) for r in csv_rows}
    assert len(csv_rows) == len(csv_entries), "Duplicate case_id in frozen CSV!"
    assert csv_entries == json_entries, "CSV and JSON frozen splits do not match 1:1!"

    if inst_path is not None:
        inst_map = load_id_map(inst_path)
        for cid, (site, _split) in json_entries.items():
            expected_inst = str(jdata["sites"][site]["inst_id"])
            assert inst_map.get(cid) == expected_inst, (
                f"Case {cid} mapped to inst={inst_map.get(cid)} in institution.txt, expected {expected_inst}"
            )
    if trial_path is not None:
        trial_map = load_id_map(trial_path)
        for site, info in jdata["sites"].items():
            for split_name in ("train", "val", "test"):
                for e in info["splits"][split_name]:
                    cid = e["case_id"]
                    assert str(e.get("trial_id")) == trial_map.get(cid), (
                        f"Trial mismatch for {cid}: split={e.get('trial_id')} vs trial.txt={trial_map.get(cid)}"
                    )

    totals = {
        "train": sum(v["train"] for v in per_site.values()),
        "val": sum(v["val"] for v in per_site.values()),
        "test": sum(v["test"] for v in per_site.values()),
    }
    min_test = min(v["test"] for v in per_site.values())
    assert min_test >= 4, f"Expected min_n_test >= 4, got {min_test}"
    return {
        "split_version": jdata.get("split_version"),
        "seed": jdata["seed"],
        "sites": len(per_site),
        "total_cases": len(json_entries),
        "totals": totals,
        "min_n_test": min_test,
        "per_site": per_site,
        "zero_overlap_verified": True,
        "presliced_guard_hits": 0,
    }


def verify_against_zip(zip_path: Path, split_json: Path) -> Dict[str, object]:
    jdata = json.loads(split_json.read_text(encoding="utf-8"))
    images: Dict[str, str] = {}
    masks: Dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in zf.namelist():
            if "__MACOSX" in m or Path(m).name.startswith("._"):
                continue
            cls = classify_member(m)
            if cls is None:
                continue
            kind, cid = cls
            if kind == "mask":
                masks[cid] = m
            else:
                images[cid] = m

        missing: List[str] = []
        collapsed: List[str] = []
        empty_masks: List[str] = []
        samples: Dict[str, Dict[str, object]] = {}

        for site, info in sorted(jdata["sites"].items()):
            checked = 0
            for split_name in ("train", "val", "test"):
                for e in info["splits"][split_name]:
                    cid = e["case_id"]
                    if cid not in images or cid not in masks:
                        missing.append(f"{site}/{split_name}/{cid}")
                        continue
                    checked += 1
                    if site not in samples and split_name == "train":
                        im_b = zf.read(images[cid])
                        mk_b = zf.read(masks[cid])
                        im_h = parse_nii_header(im_b)
                        mk_h = parse_nii_header(mk_b)
                        im_a = read_nii_array(im_b, im_h)
                        mk_a = read_nii_array(mk_b, mk_h)
                        step = max(1, len(im_a) // 5000)
                        svals = [float(im_a[i]) for i in range(0, len(im_a), step)]
                        pcts = percentiles(svals, (1, 99))
                        c4, c5 = mk_a.count(4), mk_a.count(5)
                        if (pcts["p99"] - pcts["p01"]) <= 1e-6:
                            collapsed.append(cid)
                        if (c4 + c5) == 0:
                            empty_masks.append(cid)
                        samples[site] = {
                            "case_id": cid,
                            "image_member": images[cid],
                            "mask_member": masks[cid],
                            "shape": list(im_h["shape"][:3]),
                            "spacing_mm": list(im_h["spacing"][:3]),
                            "p01": pcts["p01"],
                            "p99": pcts["p99"],
                            "class_4": c4,
                            "class_5": c5,
                            "wg_voxels": c4 + c5,
                        }
    return {
        "zip_path": str(zip_path),
        "missing_pairs": missing,
        "collapsed_samples": collapsed,
        "empty_mask_samples": empty_masks,
        "sample_scans": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify frozen Day 8 splits and optional data.zip paths.")
    parser.add_argument("--split-json", type=Path, default=Path("data/splits/in_domain_seed42.json"))
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/site_splits_inst2_to_7_seed42.csv"))
    parser.add_argument("--institution", type=Path, default=None)
    parser.add_argument("--trial", type=Path, default=None)
    parser.add_argument("--zip", dest="zip_path", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    result: Dict[str, object] = {
        "metadata_check": verify_splits_metadata(args.split_json, args.split_csv, args.institution, args.trial)
    }
    if args.zip_path is not None:
        result["zip_check"] = verify_against_zip(args.zip_path, args.split_json)
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
