"""CPU unit tests for Day 8 frozen splits and Day 9 verification scripts."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_frozen_splits import verify_splits_metadata  # noqa: E402


class TestFrozenSplitsDay8Day9(unittest.TestCase):
    def setUp(self) -> None:
        self.split_json = REPO_ROOT / "data" / "splits" / "in_domain_seed42.json"
        self.split_csv = REPO_ROOT / "data" / "splits" / "site_splits_inst2_to_7_seed42.csv"
        self.loso_json = REPO_ROOT / "data" / "splits" / "loso_folds.json"

    def test_frozen_metadata_parity_and_zero_overlap(self) -> None:
        res = verify_splits_metadata(self.split_json, self.split_csv)
        self.assertEqual(res["split_version"], "v1-frozen-d08")
        self.assertEqual(res["seed"], 42)
        self.assertEqual(res["sites"], 6)
        self.assertEqual(res["total_cases"], 268)
        self.assertEqual(res["totals"], {"train": 159, "val": 54, "test": 55})
        self.assertEqual(res["min_n_test"], 4)
        self.assertTrue(res["zero_overlap_verified"])
        self.assertEqual(res["presliced_guard_hits"], 0)

    def test_exact_per_site_counts(self) -> None:
        data = json.loads(self.split_json.read_text(encoding="utf-8"))
        expected = {
            "INST2_PROSTATE3T": {"train": 27, "val": 9, "test": 9},
            "INST3_PROSTATEDX": {"train": 44, "val": 15, "test": 15},
            "INST4_PMRIDB": {"train": 49, "val": 16, "test": 17},
            "INST5_PROMISE12": {"train": 14, "val": 5, "test": 5},
            "INST6_PROMISE12": {"train": 14, "val": 5, "test": 5},
            "INST7_PROMISE12": {"train": 11, "val": 4, "test": 4},
        }
        actual = {s: info["counts"] for s, info in data["sites"].items()}
        self.assertEqual(actual, expected)
        self.assertEqual(data["small_test_sites"], {})

    def test_csv_row_count_and_headers(self) -> None:
        with self.split_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            self.assertEqual(
                reader.fieldnames,
                ["site", "split", "case_id", "image", "mask", "seed", "train_ratio", "val_ratio", "test_ratio"],
            )
        self.assertEqual(len(rows), 268)

    def test_loso_folds_no_self_leakage(self) -> None:
        loso = json.loads(self.loso_json.read_text(encoding="utf-8"))
        self.assertEqual(len(loso["folds"]), 6)
        for held_out, fold in loso["folds"].items():
            self.assertEqual(fold["test_site"], held_out)
            self.assertNotIn(held_out, fold["train_sites"])
            self.assertEqual(len(fold["train_sites"]), 5)


if __name__ == "__main__":
    unittest.main()
