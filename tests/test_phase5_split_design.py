"""Calendar and experiment contracts only. No data arrays or model execution."""
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile
import unittest

from src.models import phase5_split_design as design


class TemporalDesignTests(unittest.TestCase):
    def test_exact_boundaries_and_cutoffs(self):
        expected = [
            ("2023-11-12", "2023-11-13", "2023-12-31", "2024-01-01", "2024-04-30", 370, 121),
            ("2024-03-12", "2024-03-13", "2024-04-30", "2024-05-01", "2024-08-31", 491, 123),
            ("2024-07-13", "2024-07-14", "2024-08-31", "2024-09-01", "2024-12-31", 614, 122),
        ]
        folds = list(design.folds())
        self.assertEqual([f["fold"] for f in folds], ["F1", "F2", "F3"])
        for f, row in zip(folds, expected):
            self.assertEqual(str(f["train_start"]), "2022-11-08")
            self.assertEqual(tuple(str(f[key]) for key in (
                "train_end", "inner_validation_start", "inner_validation_end",
                "outer_evaluation_start", "outer_evaluation_end")), row[:5])
            self.assertEqual((f["train_windows"], f["inner_validation_windows"],
                              f["outer_evaluation_windows"]), (row[5], 49, row[6]))
            for key in ("scaler_cutoff", "target_statistics_cutoff"):
                self.assertEqual(f[key], f["train_end"])
                self.assertLess(f[key], f["inner_validation_start"])

    def test_histories_and_coverage(self):
        rows = list(design.windows())
        self.assertEqual(len(rows), 540 + 663 + 785)
        for r in rows:
            t = r["target_date"]
            self.assertGreaterEqual(r["input_start"], date(2022, 11, 1))
            self.assertEqual(r["input_start"], t - timedelta(days=7))
            self.assertEqual(r["input_end"], t - timedelta(days=1))
            self.assertLessEqual(t, date(2024, 12, 31))

    def test_split_membership_and_expansion(self):
        previous, evaluated = set(), set()
        for fold in design.folds():
            rows = [r for r in design.windows() if r["fold"] == fold["fold"]]
            train, inner, outer = groups = [
                [r["target_date"] for r in rows if r["split"] == split]
                for split in ("train", "inner_validation", "outer_evaluation")]
            for dates, split in zip(groups, ("train", "inner_validation", "outer_evaluation")):
                self.assertEqual(dates, [fold[split + "_start"] + timedelta(days=i)
                                         for i in range(fold[split + "_windows"])])
            self.assertLess(previous, set(train))
            previous = set(train)
            self.assertLess(max(train), min(inner))
            self.assertLess(max(inner), min(outer))
            self.assertTrue(evaluated.isdisjoint(outer))
            evaluated.update(outer)
        self.assertEqual(evaluated, {date(2024, 1, 1) + timedelta(days=i) for i in range(366)})

    def test_tiers(self):
        plan = design.config()
        base = ["persistence", "ridge", "gru", "dlinear", "stgcn", "pigt_v3"]
        self.assertEqual(plan["neural_models"], base[2:])
        self.assertEqual(list(plan["tiers"]), ["A", "B", "C"])
        for row, counts in zip(design.budget(plan), [(4, 1, 5, 0), (12, 3, 15, 0), (36, 3, 39, 3)]):
            tier = plan["tiers"][row["tier"]]
            full = row["tier"] == "C"
            smoke = row["tier"] == "A"
            self.assertEqual(tier["folds"], ["F1"] if smoke else ["F1", "F2", "F3"])
            self.assertEqual(tier["epochs"], 1 if smoke else 30)
            self.assertEqual(tier["seeds"], [7, 21, 42] if full else [42])
            self.assertEqual(tier["models"], base + (["pigt_v3_ensemble", "pigt_v3_ensemble_ridge"]
                                                      if full else []))
            self.assertEqual(tuple(row[k] for k in ("neural_fits", "ridge_fits",
                                                    "total_training_fits", "hybrid_calibrations")), counts)

    def test_metadata_and_repeatability(self):
        metadata = json.loads((design.ROOT / "data/final/metadata.json").read_text())
        for key in ("feature", "target"):
            self.assertEqual(design.config()[key + "s"], metadata[key + "_order"])
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                design.write_metadata(Path(tmp))
                for path in Path(tmp).iterdir():
                    self.assertEqual(path.read_text(), (design.OUT / path.name).read_text())
