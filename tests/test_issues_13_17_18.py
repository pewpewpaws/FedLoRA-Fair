#!/usr/bin/env python3
"""Unit tests verifying code/metadata fixes for Issues #13, #17, and #18."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import typing
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import create_splits  # noqa: E402
import smoke_test_lora_memcheck as memcheck  # noqa: E402
import validate_logs  # noqa: E402


class TestIssue13And17Fixes(unittest.TestCase):
    def test_proposed_manifest_has_six_open_ccby4_sites_and_fixed_krakow_citation(self) -> None:
        csv_path = REPO_ROOT / "data" / "metadata" / "site_manifest_zenodo7013610_proposed.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))

        primary = [r for r in rows if r["status"] == "proposed_gate1_zenodo7013610"]
        self.assertEqual(len(primary), 6)
        self.assertEqual(sum(int(r["expected_cases"]) for r in primary), 268)
        for r in primary:
            self.assertEqual(r["access_status"], "open")
            self.assertEqual(r["license"], "cc-by-4.0")
            self.assertNotIn("I2CVB", r["site_code"])

        krakow = next(r for r in rows if r["site_code"] == "KRAKOW_EXT")
        self.assertNotIn("Cancers 2023", json.dumps(krakow))
        self.assertIn("J. Clin. Med. 2023", krakow["field_strength_T"])
        self.assertIn("Appl. Sci. 2023", krakow["scanner_vendor"])

    def test_create_splits_type_hints_resolve(self) -> None:
        hints = typing.get_type_hints(create_splits.scan_flat_dir_excluding_macosx)
        self.assertIn("return", hints)

    def test_create_splits_defaults_60_20_20_and_inst2_7_min_test_4(self) -> None:
        counts = {"2": 45, "3": 74, "4": 82, "5": 24, "6": 24, "7": 19}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "splits"
            data_dir.mkdir()
            (data_dir / "__MACOSX" / "data").mkdir(parents=True)
            # macOS junk that must be ignored
            (data_dir / "__MACOSX" / "data" / "._000001.nii.gz").write_bytes(b"junk")
            (data_dir / "._000001_seg.nii.gz").write_bytes(b"junk")

            lines = []
            seq = 1
            for inst, n in counts.items():
                for _ in range(n):
                    cid = f"{seq:06d}"
                    (data_dir / f"{cid}.nii.gz").write_bytes(b"img")
                    (data_dir / f"{cid}_seg.nii.gz").write_bytes(b"msk")
                    lines.append(f"{cid} {inst}")
                    seq += 1
            inst_map = root / "institution.txt"
            inst_map.write_text("\n".join(lines), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "create_splits.py"),
                    "--data-dir",
                    str(data_dir),
                    "--institution-map",
                    str(inst_map),
                    "--include-institutions",
                    "2,3,4,5,6,7",
                    "--out-dir",
                    str(out_dir),
                    "--min-test-cases",
                    "4",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertNotIn("WARNING: Small per-site test set", res.stderr)

            split_json = json.loads((out_dir / "in_domain_seed42.json").read_text(encoding="utf-8"))
            self.assertEqual(split_json["ratios"], {"train": 0.6, "val": 0.2, "test": 0.2})
            self.assertEqual(split_json["min_n_test"], 4)
            self.assertEqual(split_json["small_test_sites"], {})

    def test_create_splits_warns_and_rejects_min_test_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "splits"
            data_dir.mkdir()
            lines = []
            for i in range(12):
                cid = f"case{i:02d}"
                (data_dir / f"{cid}.nii.gz").write_bytes(b"img")
                (data_dir / f"{cid}_seg.nii.gz").write_bytes(b"msk")
                lines.append(f"{cid} 5")
            inst_map = root / "institution.txt"
            inst_map.write_text("\n".join(lines), encoding="utf-8")

            # Legacy 70/15/15 on 12 cases -> n_test = 2 (fails --min-test-cases 4)
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "create_splits.py"),
                    "--data-dir",
                    str(data_dir),
                    "--institution-map",
                    str(inst_map),
                    "--train-ratio",
                    "0.70",
                    "--val-ratio",
                    "0.15",
                    "--min-test-cases",
                    "4",
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("WARNING: Small per-site test set", res.stderr)
            self.assertIn("below --min-test-cases=4", res.stderr)

    def test_create_splits_rejects_presliced_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_dir = root / "RUNMC"
            site_dir.mkdir(parents=True)
            (site_dir / "Case00_slice01.nii.gz").write_bytes(b"img")
            (site_dir / "Case00_slice01_seg.nii.gz").write_bytes(b"msk")
            manifest = root / "manifest.csv"
            manifest.write_text("site_code\nRUNMC\n", encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "create_splits.py"),
                    "--data-dir",
                    str(root),
                    "--manifest",
                    str(manifest),
                    "--out-dir",
                    str(root / "splits"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("pre-sliced", res.stderr)


class TestIssue18MemcheckScript(unittest.TestCase):
    def test_parse_blocks(self) -> None:
        self.assertEqual(memcheck.parse_blocks("11"), [11])
        self.assertEqual(memcheck.parse_blocks("8-11"), [8, 9, 10, 11])
        self.assertEqual(memcheck.parse_blocks("11, 6, 8-9, 8"), [6, 8, 9, 11])
        with self.assertRaises(ValueError):
            memcheck.parse_blocks("12")
        with self.assertRaises(ValueError):
            memcheck.parse_blocks("10-8")
        with self.assertRaises(ValueError):
            memcheck.parse_blocks("foo")

    def test_parser_modes_and_defaults(self) -> None:
        args = memcheck.build_parser().parse_args(["--checkpoint", "sam.pth"])
        self.assertEqual(args.mode, "fp32")
        self.assertEqual(args.blocks, "11")
        self.assertEqual(args.steps, 3)
        self.assertEqual(args.clients, 2)
        for mode in ("fp32", "amp_fp16", "amp_bf16", "int8"):
            parsed = memcheck.build_parser().parse_args(["--checkpoint", "sam.pth", "--mode", mode])
            self.assertEqual(parsed.mode, mode)

    def test_failure_log_passes_validator(self) -> None:
        # Running with missing checkpoint writes a valid status=failed JSON log.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rc = memcheck.main(
                [
                    "--checkpoint",
                    str(out_dir / "missing.pth"),
                    "--mode",
                    "int8",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 1)
            logs = list(out_dir.glob("*.json"))
            self.assertEqual(len(logs), 1)
            data = json.loads(logs[0].read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "failed")
            self.assertIsNotNone(data["error"])
            self.assertFalse(data["is_test_eval"])
            errs, warns = validate_logs.validate_log(logs[0])
            self.assertEqual(errs, [], msg=errs)
            self.assertEqual(warns, [], msg=warns)


if __name__ == "__main__":
    unittest.main()
