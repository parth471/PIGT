import unittest

import numpy as np
import pandas as pd

from src.models import phase4_significance as s


class SignificanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = s.analyze()

    def test_tolerance_and_tie_credit(self):
        w, t, adj = s.win_scores(np.array([2., -1., 0., s.TOL, -s.TOL, 2*s.TOL]))
        np.testing.assert_array_equal(w, [1, 0, 0, 0, 0, 1])
        self.assertEqual(t.sum(), 3)
        self.assertEqual((1-w-t).sum(), 1)
        self.assertAlmostEqual(adj.mean(), 3.5/6)
        w, t, adj = s.win_scores(np.zeros(118))
        self.assertEqual((w.sum(), t.sum(), adj.mean()), (0, 118, .5))

    def test_centering_and_resolution(self):
        # For observed 2 only 0 and 4 reach the centered threshold.
        x = np.array([2., 0., 1., 3., 4.])
        for sign in (1, -1):
            self.assertEqual(s.centered_p(sign*x), 3/5)
            self.assertEqual(s.centered_p(sign*np.ones(5001)), 1/5001)
        self.assertEqual(s.centered_p(np.zeros(5001)), 1)

    def test_adjustment(self):
        p = np.array([.03, .001, .04, .01, 1])
        holm, bh = s.adjust(p)
        np.testing.assert_allclose(holm, [.09, .005, .09, .04, 1])
        np.testing.assert_allclose(bh, [.05, .005, .05, .025, 1])
        for a in (holm, bh):
            self.assertTrue((np.diff(a[np.argsort(p)]) >= 0).all())

    def test_families_and_structural_ties(self):
        daily, rates, targets, aggregates, changes = self.frames
        for table, size in [(targets, 56), (aggregates, 7)]:
            groups = table.groupby("family")
            self.assertEqual(len(groups), 4)
            self.assertTrue((groups.size() == size).all())
            self.assertTrue((groups.split.nunique() == 1).all())
            self.assertTrue((groups.block_days.nunique() == 1).all())
        ties = targets[targets.structural_tie]
        self.assertEqual(len(ties), 16)
        self.assertTrue((ties.raw_p == 1).all() and (ties.holm_p == 1).all())
        self.assertTrue((ties.effect == 0).all())
        self.assertTrue((daily[daily.structural_tie].ties == 118).all())
        self.assertTrue((rates[rates.structural_tie].tie_adjusted_win_pct_lower == 50).all())
        self.assertTrue((daily.candidate_wins + daily.reference_wins + daily.ties == 118).all())

    def test_direct_paired_win_intervals(self):
        splits, _ = s.data.load_daily()
        rng = np.random.default_rng(42)
        for split, (_, models, _) in splits.items():
            for days in (7, 14):
                indices = s.b.sample_indices(118, days, rng)
                rows = self.frames[1]
                row = rows[(rows.split == split) & (rows.block_days == days)].iloc[0]
                diff = models[row.reference][indices, 0] - models[row.candidate][indices, 0]
                pct = 100*(diff > s.TOL).mean(1)
                np.testing.assert_allclose(np.percentile(pct, [2.5, 97.5]),
                    [row.candidate_win_pct_lower, row.candidate_win_pct_upper])

    def test_dimensions_and_determinism(self):
        self.assertEqual([a.shape for a in self.frames],
                         [(126, 19), (252, 16), (224, 18), (28, 18), (126, 13)])
        for a, b in zip(self.frames, s.analyze()):
            pd.testing.assert_frame_equal(a, b, check_exact=True)

    def test_effect_direction(self):
        for sign, label in [(1, "candidate"), (-1, "reference")]:
            table = self.frames[3].copy()
            table["raw_p"] = 1/5001
            table["effect"] = sign
            self.assertTrue(s.correct(table).conclusion.str.endswith(label).all())
