"""Milestone 6 statistical and publication regression checks."""
import unittest
import numpy as np
import pandas as pd
from src.models import phase5_temporal as t
from src.models.phase5_publication import render


class Temporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        xs = {}
        for i,f in enumerate(t.F):
            x = np.ones((14+i,6,2,8))
            x[:,5,0,1] = .25*i
            x[:,:,1] = x[:,:,0]**2
            xs[f] = pd.date_range("2024-01-01",periods=len(x)),x
        cls.data = t.analyze(xs,[],100)

    def test_aggregation(self):
        a = self.data["aggregate_skill"]
        s = a[a.model=="pigt_v3"].set_index("scope")
        self.assertAlmostEqual(s.loc["macro","all_pct"],9.375)
        self.assertAlmostEqual(s.loc["pooled","all_pct"],12.5*(14+.75*15+.5*16)/45)
        self.assertTrue((s.without_pct==0).all())
        self.assertGreater(s.loc["omit_F3","all_pct"],9.375)
        self.assertEqual(len(self.data["fold_stability"]),60)

    def test_paired_blocks(self):
        x = np.random.default_rng(5).random((31,1,2,8)).repeat(6,axis=1)
        for b in t.BLOCKS:
            d = t.draws(x,b,np.random.default_rng(42),100)
            np.testing.assert_allclose(d[:,0],d[:,5])
            np.testing.assert_allclose(d[0],x.mean(0))
        ci = self.data["bootstrap_intervals"]
        # Different constants in each fold give no variation under stratification.
        self.assertLess(ci.effect_se.max(),1e-12)
        self.assertEqual(len(ci),720)

    def test_holm(self):
        for _,g in self.data["significance"].groupby(["scope","block","family"]):
            self.assertEqual(len(g),10 if g.family.iloc[0]=="skill" else 40)
            np.testing.assert_allclose(g.holm,t.stat.adjust(g.p)[0])

    def test_wins(self):
        w = self.data["daily_win_rates"]
        self.assertTrue((w[w.target=="without_salinity"].rate_pct==50).all())
        self.assertTrue((w[(w.target=="all")&(w.model=="pigt_v3")].rate_pct==100).all())

    def test_physical(self):
        a = np.zeros((2,8))
        a[:,6] = [359,3]
        y = np.zeros_like(a)
        y[:,6] = 1
        v = np.ones_like(a,bool)
        v[0,0] = False
        a[0,0] = np.nan
        mae,mse = t.errors(a,y,v)
        self.assertEqual((mae[6],mse[6],mae[0]),(2,4,0))

    def test_tables(self):
        self.assertIn(r"without\_pct",render(self.data["aggregate_skill"],True))
        self.assertIn("| ---",render(self.data["model_metrics"]))

    def test_publication(self):
        if not (t.OUT/"figure_table_index.md").exists():
            self.skipTest("Local analysis outputs unavailable")
        for i in range(1,10):
            for ext,header in [("png",b"\x89PNG"),("pdf",b"%PDF"),("svg",b"<?xml")]:
                content = (t.OUT/f"figures/figure_{i:02}.{ext}").read_bytes()
                self.assertTrue(content.startswith(header) and len(content)>5000)
        for k in self.data:
            for ext in ("csv","md","tex"):
                self.assertGreater((t.OUT/f"tables/{k}.{ext}").stat().st_size,100)
        c = pd.read_csv(t.OUT/"computational_efficiency.csv")
        self.assertEqual(render(c,True).count("begin{longtable}"),3)
        resumed = c[c.starts>1].iloc[0]
        self.assertEqual(resumed.restored_epoch,27)
        self.assertGreater(resumed.epoch_s,resumed.final_attempt_s)
