import unittest

import numpy as np
import pandas as pd

from src.models import phase4_salinity_sensitivity as s


class SalinityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = s.analyze()

    def test_mask_weights_and_decomposition(self):
        self.assertEqual(np.array(s.data.TARGETS)[s.KEEP].tolist(),
                         ["sst", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"])
        models, pairs = self.frames[:2]
        np.testing.assert_allclose(models.skill_8_pct, (7*models.skill_7_pct+models.salinity_skill_pct)/8)
        np.testing.assert_allclose(pairs.effect_8_pp, 7*pairs.effect_7_pp/8+pairs.salinity_contribution_pp)
        np.testing.assert_allclose(pairs.effect_7_pp-pairs.effect_8_pp, pairs.change_pp)

    def test_original_intervals_and_wins(self):
        base = s.data.OUTPUT
        old = pd.read_csv(base/"confidence_intervals/aggregate_bootstrap_intervals.csv")
        joined = old.merge(self.frames[4], on=s.KEY+["block_days"], validate="one_to_one")
        self.assertEqual(len(joined), 28)
        for suffix in ("", "_lower", "_upper", "_se"):
            np.testing.assert_allclose(joined["difference_pp"+suffix], joined["effect_8_pp"+suffix],
                                       atol=1e-12, rtol=0)
        rates = pd.read_csv(base/"comparisons/daily_win_rates.csv")
        matched = self.frames[3].merge(rates[rates.target == "aggregate"], on=s.KEY, validate="many_to_one")
        self.assertEqual(len(matched), 28)
        np.testing.assert_allclose(matched.original_win_pct, matched.candidate_win_pct)

    def test_same_dates_and_resampled_denominators(self):
        a = np.arange(1., 41.).reshape(5, 8)
        idx = np.array([[0, 1, 2, 0, 1], [2, 3, 4, 3, 4]])
        models = {"c": a, "r": a+np.arange(8), "persistence": a+1}
        full, reduced = s.paired_effects(s.b.paired_means(models, idx), "c", "r")
        effects = 100*np.arange(8)/(a[idx]+1).mean(1)
        np.testing.assert_allclose(full[1:], effects.mean(1))
        np.testing.assert_allclose(reduced[1:], np.delete(effects, 1, axis=1).mean(1))
        self.assertNotEqual(reduced[1], reduced[2])

    def test_denominators_and_daily_credit(self):
        for x in [0, -1]:
            self.assertTrue(np.isnan(s.retained(x, 1)))
        self.assertEqual(s.retained(2, -1), -50)
        c = np.ones((3, 8))
        r = c.copy()
        r[0, 0], r[1, 0], r[2, 1] = 2, 0, 2
        old, new = s.daily_scores({"c": c, "r": r, "persistence": c}, "c", "r")
        np.testing.assert_array_equal(old[0], [1, 0, 1])
        np.testing.assert_array_equal(new[2], [1, 0, .5])
        rates = self.frames[3]
        self.assertTrue((rates.wins+rates.losses+rates.ties == 118).all())
        np.testing.assert_allclose(rates.tie_adjusted_pct, 100*(rates.wins+rates.ties/2)/118)

    def test_families(self):
        groups = self.frames[2].groupby("family")
        self.assertEqual(len(groups), 4)
        self.assertTrue((groups.size() == 7).all())
        for _, g in groups:
            self.assertEqual(g.split.nunique(), 1)
            self.assertEqual(g.block_days.nunique(), 1)
            np.testing.assert_allclose(g.holm_p, s.sig.adjust(g.raw_p)[0])

    def test_structural_consistency(self):
        base = s.data.OUTPUT
        original = pd.read_csv(base/"comparisons/target_significance.csv")
        ties = original[original.structural_tie]
        self.assertEqual(len(ties), 16)
        self.assertTrue((ties.raw_p == 1).all() and (ties.holm_p == 1).all())
        ci = pd.read_csv(base/"confidence_intervals/target_bootstrap_intervals.csv")
        merged = ties.merge(ci, on=s.KEY+["target", "block_days"], validate="one_to_one")
        self.assertEqual(len(merged), 16)
        for name in ("absolute", "relative_pct"):
            for suffix in ("", "_se", "_lower", "_upper", "_excludes_zero"):
                self.assertTrue((merged[name+suffix] == 0).all())
        sensitivity = pd.read_csv(base/"comparisons/block_length_sensitivity.csv")
        self.assertEqual((sensitivity.interpretation == "structural_tie").sum(), 16)

    def test_deterministic_dimensions(self):
        self.assertEqual([x.shape for x in self.frames],
                         [(16, 9), (14, 10), (28, 19), (28, 18), (28, 19)])
        for x, y in zip(self.frames, s.analyze()):
            pd.testing.assert_frame_equal(x, y, check_exact=True)
