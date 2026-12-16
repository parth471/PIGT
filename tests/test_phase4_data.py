import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import phase4_data as p


class DailyErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits, _ = p.load_daily()

    def test_shape(self):
        for shape in [(117, 8), (118, 7), (8, 118)]:
            with self.assertRaises(ValueError):
                p.validate_errors(np.zeros(shape), "bad")

    def test_invalid_values(self):
        for value in [np.nan, np.inf, -np.inf, -1, 181]:
            a = np.zeros((118, 8))
            a[0, 6] = value
            with self.assertRaises(ValueError):
                p.validate_errors(a, "bad")

    def test_dates(self):
        dates = self.splits["validation"][0]
        self.assertTrue(set(dates).isdisjoint(self.splits["test"][0]))
        for bad in [dates[1:], dates[::-1], self.splits["test"][0]]:
            with self.assertRaises(ValueError):
                p.validate_dates(bad, dates, "bad")

    def test_seed_average(self):
        for _, models, seeds in self.splits.values():
            for model, group in seeds.items():
                expected = (group[7] + group[21] + group[42]) / 3
                np.testing.assert_allclose(models[model], expected)
            self.assertFalse(np.allclose(models["pigt_v3"], models["pigt_v3_ensemble"]))
        with self.assertRaises(ValueError):
            p.seed_mean({7: np.zeros((118, 8))})

    def test_skill(self):
        pct = p.skill(np.array([1., 110.]), np.array([2., 100.]))
        np.testing.assert_allclose(pct, [50, -10])
        self.assertAlmostEqual(pct.mean(), 20)
        with self.assertRaises(ValueError):
            p.skill(np.ones(2), np.zeros(2))

    def test_catalog_failure(self):
        catalog = pd.read_csv(p.RESULTS / "catalog/comparisons/historical_test_mae.csv")
        catalog.loc[0, "ridge"] += 0.01
        with self.assertRaisesRegex(ValueError, "catalog mismatch"):
            p.summarize("test", self.splits["test"][1], catalog)

    def test_outputs_and_historical_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p.run(root)
            summary = pd.read_csv(root / "comparisons/descriptive_summary.csv")
            self.assertEqual(summary.shape, (128, 12))
            historical = summary[summary.split == "test"].groupby("model").skill_pct.mean()
            np.testing.assert_allclose(historical.loc[list(p.HISTORICAL)],
                                       [0, 9.16, 9.60, 7.70, 10.04, 13.06, 16.33, 16.89],
                                       atol=0.005, rtol=0)
            for split in ["validation", "test", "per_seed"]:
                frame = pd.read_csv(root / f"daily_errors/{split}_daily_mae.csv")
                self.assertFalse(frame.isna().any().any())
                self.assertFalse(frame.duplicated(list(frame.columns[:-1])).any())
                if split == "per_seed":
                    self.assertEqual(frame.shape, (22656, 7))
                    self.assertEqual(set(frame.seed), {7, 21, 42})
                else:
                    self.assertEqual(frame.shape, (7552, 6))
                    self.assertEqual(set(frame.split), {split})
