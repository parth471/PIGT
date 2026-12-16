import unittest

import numpy as np
import pandas as pd

from src.models import phase4_bootstrap as b


class BootstrapTests(unittest.TestCase):
    def test_sampling(self):
        for length in (7, 14):
            x = b.sample_indices(118, length, np.random.default_rng(42))
            np.testing.assert_array_equal(x, b.sample_indices(118, length, np.random.default_rng(42)))
            self.assertEqual(x.shape, (5000, 118))
            starts = x[:, ::length]
            self.assertEqual((starts.min(), starts.max()), (0, 118-length))
            for i in range(0, 118, length):
                block = x[:, i:i+length]
                np.testing.assert_array_equal(np.diff(block, axis=1), 1)
        with self.assertRaises(ValueError):
            b.sample_indices(118, 119, np.random.default_rng(42))

    def test_shared_indices_and_persistence(self):
        a = np.arange(1., 33.).reshape(4, 8)
        models = {"candidate": a, "reference": a+2, "persistence": a*2}
        draws = np.array([[0, 1, 0, 1], [2, 3, 2, 3]])
        means = b.paired_means(models, draws)
        for name, matrix in models.items():
            np.testing.assert_allclose(means[name][1:], matrix[draws].mean(axis=1))
        _, _, cs, rs = b.effects(means["candidate"], means["reference"], means["persistence"])
        expected = (200 / models["persistence"][draws].mean(axis=1)).mean(axis=1)
        np.testing.assert_allclose((cs-rs)[1:], expected)
        self.assertNotEqual(expected[0], expected[1])

    def test_identical(self):
        a = np.arange(1., 81.).reshape(10, 8)
        delta, pct, cs, rs = b.effects(a, a, a)
        for values in (delta, pct, cs-rs):
            for value in b.interval(values, "effect").values():
                np.testing.assert_array_equal(value, 0)

    def test_constant_and_sign(self):
        a = np.ones((25, 8))
        for sign in (1, -1):
            delta, pct, cs, rs = b.effects((2-sign)*a, 2*a, 4*a)
            for values, expected in [(delta, sign), (pct, 50*sign), (cs-rs, 25*sign)]:
                stats = b.interval(values, "effect")
                for field in ("effect", "effect_lower", "effect_upper"):
                    np.testing.assert_allclose(stats[field], expected)
                self.assertTrue(np.all(stats["effect_excludes_zero"]))

    def test_invalid_denominators(self):
        a = np.ones((12, 8))
        for value in (0, -1, np.inf, np.nan):
            bad = a.copy()
            bad[-1, 3] = value
            with self.assertRaises(ValueError):
                b.effects(a, bad, a)
            with self.assertRaises(ValueError):
                b.effects(a, a, bad)

    def test_dimensions_and_split_separation(self):
        splits, _ = b.data.load_daily()
        targets, aggregate = b.analyze(splits)
        sensitivity = b.sensitivity(targets, aggregate)
        self.assertEqual(targets.shape, (224, 18))
        self.assertEqual(aggregate.shape, (28, 11))
        self.assertEqual(sensitivity.shape, (238, 12))
        summary = pd.read_csv(b.data.OUTPUT / "comparisons/descriptive_summary.csv")
        skill = summary.groupby(["split", "model"]).aggregate_skill_pct.first()
        for row in aggregate.itertuples():
            self.assertAlmostEqual(row.difference_pp, skill[row.split, row.candidate] -
                                   skill[row.split, row.reference])
        splits["validation"] = splits["test"]
        with self.assertRaises(ValueError):
            b.analyze(splits, reps=5)
