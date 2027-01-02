#!/usr/bin/env python3
"""Zero-dependency audit of Zenodo 7013610 (Cross-institution Male Pelvic Structures).

Reads `data.zip` directly in-place (skipping `__MACOSX/` and `._*` junk) using Python's
standard library (`zipfile`, `struct`, `array`, `hashlib`, `math`).

Produces:
  1. Paired volume counts vs. institution.txt & trial.txt (all 589 volumes)
  2. Per-institution min/max voxel spacing (mm), dimensions, and empty-mask check (class 4 | 5)
  3. Exact SHA-256 duplicate check (all volumes) + normalized mid-slice Pearson correlation
     across all cross-site pairs in Inst 2-7 (threshold >= 0.85)
  4. Spot-check sample scan summary per institution (intensity p01/p99, collapsed-range check,
     class 4/5 voxel counts, estimated whole-gland volume in mL)
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import struct
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

NII_DTYPE = {
    2: ("B", 1),   # uint8
    4: ("h", 2),   # int16
    8: ("i", 4),   # int32
    16: ("f", 4),  # float32
    64: ("d", 8),  # float64
    256: ("b", 1), # int8
    512: ("H", 2), # uint16
    768: ("I", 4), # uint32
}


def load_id_map(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            mapping[parts[0]] = parts[1]
    return mapping


def parse_nii_header(raw: bytes) -> Dict[str, object]:
    if len(raw) < 352:
        raise ValueError(f"NIfTI buffer too short ({len(raw)} bytes)")
    sizeof_hdr_le = struct.unpack_from("<i", raw, 0)[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    else:
        sizeof_hdr_be = struct.unpack_from(">i", raw, 0)[0]
        if sizeof_hdr_be == 348:
            endian = ">"
        else:
            raise ValueError(f"Unrecognized NIfTI sizeof_hdr ({sizeof_hdr_le})")

    dims = struct.unpack_from(f"{endian}8h", raw, 40)
    ndim = dims[0]
    shape = tuple(dims[1 : ndim + 1])
    datatype = struct.unpack_from(f"{endian}h", raw, 70)[0]
    pixdim = struct.unpack_from(f"{endian}8f", raw, 76)
    spacing = tuple(round(float(x), 6) for x in pixdim[1 : ndim + 1])
    vox_offset = int(struct.unpack_from(f"{endian}f", raw, 108)[0])
    scl_slope, scl_inter = struct.unpack_from(f"{endian}2f", raw, 112)
    if scl_slope == 0.0 or math.isnan(scl_slope):
        scl_slope = 1.0
    if math.isnan(scl_inter):
        scl_inter = 0.0
    qform_code, sform_code = struct.unpack_from(f"{endian}2h", raw, 252)
    return {
        "endian": endian,
        "shape": shape,
        "datatype": datatype,
        "spacing": spacing,
        "vox_offset": vox_offset,
        "scl_slope": scl_slope,
        "scl_inter": scl_inter,
        "qform_code": qform_code,
        "sform_code": sform_code,
    }


def read_nii_array(raw: bytes, hdr: Dict[str, object]) -> array.array:
    dt = int(hdr["datatype"])
    if dt not in NII_DTYPE:
        raise ValueError(f"Unsupported NIfTI datatype {dt}")
    code, itemsize = NII_DTYPE[dt]
    nx, ny, nz = hdr["shape"][:3]  # type: ignore[index]
    count = nx * ny * nz
    start = int(hdr["vox_offset"])
    end = start + count * itemsize
    if end > len(raw):
        raise ValueError(f"Truncated NIfTI payload: need {end}, got {len(raw)}")
    arr = array.array(code)
    arr.frombytes(raw[start:end])
    endian = str(hdr["endian"])
    if (endian == "<" and sys.byteorder == "big") or (endian == ">" and sys.byteorder == "little"):
        arr.byteswap()
    return arr


def downsample_mid_slice(arr: array.array, shape: Tuple[int, ...], grid: int = 64) -> List[float]:
    nx, ny, nz = shape[:3]
    z = nz // 2
    plane_offset = z * nx * ny
    vals: List[float] = []
    for gy in range(grid):
        sy = min(ny - 1, int(gy * ny / grid))
        row_off = plane_offset + sy * nx
        for gx in range(grid):
            sx = min(nx - 1, int(gx * nx / grid))
            vals.append(float(arr[row_off + sx]))
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals)
    if var <= 1e-12:
        return [0.0] * len(vals)
    std = math.sqrt(var)
    return [(v - mean) / std for v in vals]


def normalized_corr(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / len(a)


def percentiles(vals: List[float], ps: Tuple[float, ...]) -> Dict[str, float]:
    s = sorted(vals)
    n = len(s)
    out: Dict[str, float] = {}
    for p in ps:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        out[f"p{int(p):02d}"] = round(s[idx], 4)
    return out


def classify_member(member: str) -> Optional[Tuple[str, str]]:
    if not member.startswith("data/") or not member.endswith(".nii") or "/._" in member:
        return None
    name = Path(member).name[:-4]  # strip .nii
    lower = name.lower()
    if lower.endswith("_label") or lower.endswith("_mask") or lower.endswith("_seg"):
        cid = name.rsplit("_", 1)[0]
        return ("mask", cid)
    return ("image", name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Zenodo 7013610 data.zip in-place.")
    parser.add_argument("--zip", dest="zip_path", type=Path, required=True)
    parser.add_argument("--institution", dest="inst_path", type=Path, required=True)
    parser.add_argument("--trial", dest="trial_path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corr-threshold", type=float, default=0.85)
    parser.add_argument("--dup-insts", type=str, default="2,3,4,5,6,7")
    args = parser.parse_args()

    inst_map = load_id_map(args.inst_path)
    trial_map = load_id_map(args.trial_path)
    dup_insts = {x.strip() for x in args.dup_insts.split(",") if x.strip()}

    images: Dict[str, str] = {}
    masks: Dict[str, str] = {}
    macosx_skipped = 0

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if "__MACOSX" in member or Path(member).name.startswith("._"):
                macosx_skipped += 1
                continue
            cls = classify_member(member)
            if cls is None:
                continue
            kind, cid = cls
            if kind == "mask":
                masks[cid] = member
            else:
                images[cid] = member

        paired = sorted(set(images) & set(masks))
        unpaired_images = sorted(set(images) - set(masks))
        unpaired_masks = sorted(set(masks) - set(images))
        missing_from_zip = sorted(set(inst_map) - set(paired))
        extra_in_zip = sorted(set(paired) - set(inst_map))

        per_inst_counts: Dict[str, int] = defaultdict(int)
        per_inst_spacing_min: Dict[str, List[float]] = {}
        per_inst_spacing_max: Dict[str, List[float]] = {}
        per_inst_shapes: Dict[str, set] = defaultdict(set)
        empty_wg_masks: List[str] = []
        corrupt_cases: List[Dict[str, str]] = []
        all_labels: set = set()
        img_sha_to_ids: Dict[str, List[str]] = defaultdict(list)
        mid_vecs: Dict[str, Tuple[str, List[float]]] = {}
        spot_checks: Dict[str, Dict[str, object]] = {}

        for cid in paired:
            inst = inst_map.get(cid, "UNKNOWN")
            per_inst_counts[inst] += 1
            try:
                im_bytes = zf.read(images[cid])
                mk_bytes = zf.read(masks[cid])
                im_hdr = parse_nii_header(im_bytes)
                mk_hdr = parse_nii_header(mk_bytes)
                im_arr = read_nii_array(im_bytes, im_hdr)
                mk_arr = read_nii_array(mk_bytes, mk_hdr)
            except Exception as exc:
                corrupt_cases.append({"case_id": cid, "inst": inst, "error": str(exc)})
                continue

            sp = list(im_hdr["spacing"][:3])  # type: ignore[index]
            sh = tuple(im_hdr["shape"][:3])   # type: ignore[index]
            per_inst_shapes[inst].add(sh)
            if inst not in per_inst_spacing_min:
                per_inst_spacing_min[inst] = list(sp)
                per_inst_spacing_max[inst] = list(sp)
            else:
                for i in range(3):
                    per_inst_spacing_min[inst][i] = min(per_inst_spacing_min[inst][i], sp[i])
                    per_inst_spacing_max[inst][i] = max(per_inst_spacing_max[inst][i], sp[i])

            if im_hdr["shape"][:3] != mk_hdr["shape"][:3]:
                corrupt_cases.append(
                    {"case_id": cid, "inst": inst, "error": f"shape mismatch img={im_hdr['shape']} mk={mk_hdr['shape']}"}
                )

            c4 = mk_arr.count(4)
            c5 = mk_arr.count(5)
            wg = c4 + c5
            if wg == 0:
                empty_wg_masks.append(f"{cid} (inst={inst})")
            for u in set(mk_arr):
                all_labels.add(int(u))

            sha = hashlib.sha256(im_bytes).hexdigest()
            img_sha_to_ids[sha].append(f"{cid}(inst={inst})")

            if inst in dup_insts:
                mid_vecs[cid] = (inst, downsample_mid_slice(im_arr, sh))

            if inst not in spot_checks:
                # Sample every ~100th voxel for fast exact-scale intensity summary
                step = max(1, len(im_arr) // 5000)
                sampled = [float(im_arr[i]) for i in range(0, len(im_arr), step)]
                pcts = percentiles(sampled, (1, 99))
                vol_ml = round((wg * sp[0] * sp[1] * sp[2]) / 1000.0, 2)
                spot_checks[inst] = {
                    "case_id": cid,
                    "trial": trial_map.get(cid, "?"),
                    "shape": list(sh),
                    "spacing_mm": sp,
                    "qform_sform": [im_hdr["qform_code"], im_hdr["sform_code"]],
                    "intensity_min": round(min(sampled), 3),
                    "intensity_p01": pcts["p01"],
                    "intensity_p99": pcts["p99"],
                    "intensity_max": round(max(sampled), 3),
                    "collapsed_range": (pcts["p99"] - pcts["p01"]) <= 1e-6,
                    "mask_class_4_voxels": c4,
                    "mask_class_5_voxels": c5,
                    "whole_gland_voxels": wg,
                    "estimated_volume_ml": vol_ml,
                }

    exact_sha_dups = {h: ids for h, ids in img_sha_to_ids.items() if len(ids) > 1}

    # Cross-site normalized mid-slice Pearson correlation across dup_insts (e.g., Inst 2-7)
    dup_ids = sorted(mid_vecs.keys())
    cross_site_corr_hits: List[Dict[str, object]] = []
    within_site_corr_hits: List[Dict[str, object]] = []
    max_cross_corr = -1.0
    max_cross_pair = None
    pairs_checked = 0

    for i in range(len(dup_ids)):
        c1 = dup_ids[i]
        i1, v1 = mid_vecs[c1]
        for j in range(i + 1, len(dup_ids)):
            c2 = dup_ids[j]
            i2, v2 = mid_vecs[c2]
            corr = normalized_corr(v1, v2)
            if i1 != i2:
                pairs_checked += 1
                if corr > max_cross_corr:
                    max_cross_corr = corr
                    max_cross_pair = (c1, i1, c2, i2)
                if corr >= args.corr_threshold:
                    cross_site_corr_hits.append(
                        {"case_a": c1, "inst_a": i1, "case_b": c2, "inst_b": i2, "corr": round(corr, 4)}
                    )
            elif corr >= 0.99:
                within_site_corr_hits.append(
                    {"case_a": c1, "inst_a": i1, "case_b": c2, "inst_b": i2, "corr": round(corr, 4)}
                )

    per_inst_summary = {}
    for inst in sorted(per_inst_counts.keys()):
        per_inst_summary[inst] = {
            "count": per_inst_counts[inst],
            "spacing_min_mm": per_inst_spacing_min.get(inst),
            "spacing_max_mm": per_inst_spacing_max.get(inst),
            "unique_shapes_count": len(per_inst_shapes[inst]),
            "sample_shapes": [list(s) for s in sorted(per_inst_shapes[inst])[:5]],
        }

    report = {
        "zip_path": str(args.zip_path),
        "macosx_entries_skipped": macosx_skipped,
        "institution_txt_entries": len(inst_map),
        "images_found": len(images),
        "masks_found": len(masks),
        "paired_volumes": len(paired),
        "unpaired_images": unpaired_images,
        "unpaired_masks": unpaired_masks,
        "missing_from_zip": missing_from_zip,
        "extra_in_zip": extra_in_zip,
        "corrupt_cases": corrupt_cases,
        "empty_whole_gland_masks": empty_wg_masks,
        "all_mask_labels_observed": sorted(all_labels),
        "exact_sha256_duplicate_groups": exact_sha_dups,
        "cross_site_corr_audit": {
            "institutions": sorted(dup_insts),
            "volumes_checked": len(dup_ids),
            "cross_site_pairs_checked": pairs_checked,
            "threshold": args.corr_threshold,
            "max_cross_site_corr": round(max_cross_corr, 4),
            "max_cross_site_pair": max_cross_pair,
            "hits_above_threshold": cross_site_corr_hits,
            "within_site_near_exact_hits": within_site_corr_hits,
        },
        "per_institution": per_inst_summary,
        "spot_checks": spot_checks,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "paired_volumes": len(paired),
                "macosx_skipped": macosx_skipped,
                "corrupt_cases": len(corrupt_cases),
                "empty_wg_masks": len(empty_wg_masks),
                "exact_sha256_dups": len(exact_sha_dups),
                "cross_site_corr_hits": len(cross_site_corr_hits),
                "max_cross_site_corr": round(max_cross_corr, 4),
                "within_site_near_exact_hits": len(within_site_corr_hits),
                "all_labels": sorted(all_labels),
            },
            indent=2,
        )
    )
    print(f"Saved full audit JSON to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
