"""Post hoc bootstrap sensitivity regressions."""
import unittest
import numpy as np
import pandas as pd
from src.models import phase6_resolution as h


class Resolution(unittest.TestCase):
    def test_stream(self):
        for block in [7,14]:
            a = h.multiplicities(block,127,11)
            b = h.r.counts(block,127)
            np.testing.assert_array_equal(a,b)
            for f,n in zip(h.r.FOLDS,[121,123,122]):
                np.testing.assert_array_equal(a[:,h.r.e.SLICES[f]].sum(1),np.full(127,n))

    def test_batches(self):
        draws = h.multiplicities(7,113,16)
        rng = np.random.default_rng(42)
        for kind,k,width in [("regional",8,3),("conditional",22,3),("detection",8,4)]:
            x = rng.random((366,6,k,width))
            x[:,1] = x[:,5]
            point,values = h.contrasts(x,draws,kind,13)
            original = h.r.simulate(x,draws.astype(float),kind)
            for family,v in original.items():
                sign = -1 if family in ("aggregate_skill","detection_CSI") else 1
                np.testing.assert_allclose(point[family][0],v[0])
                np.testing.assert_allclose(values[family],sign*(v[:,:5]-v[:,5:6]).transpose(1,2,0),
                                           atol=1e-11)
                np.testing.assert_allclose(values[family][1],0,atol=1e-11)

    def test_resolution_and_validity(self):
        values = np.ones(50001)
        self.assertAlmostEqual(h.r.infer(values,True)[5],1/50001)
        values[1:2501] = np.nan
        self.assertEqual(h.r.infer(values,True)[:3],(47500,.95,"ok"))
        self.assertEqual(h.r.infer(values,False)[6],1)
        values[2501] = np.nan
        self.assertEqual(h.r.infer(values,True)[2],"draws")

    def test_holm_floor(self):
        for size in [280,770]:
            p = np.ones(size)
            p[0] = 1/5001
            self.assertGreater(h.r.adjust(p)[0][0],.05)
            p[0] = 1/50001
            self.assertLess(h.r.adjust(p)[0][0],.05)

    @unittest.skipUnless((h.DEST/"reproducibility_inventory.json").exists(),"Local outputs")
    def test_outputs(self):
        h.verify_original()
        meta = h.read(h.DEST/"reproducibility_inventory.json")
        h.r.p.a.validate_files(meta["original"]+meta["outputs"]+[meta["config"],meta["implementation"]])
        for name in h.TABLES:
            frame = pd.read_csv(h.DEST/(name+".csv"))
            self.assertTrue((frame.analysis==h.TAG).all())
        df = pd.read_csv(h.DEST/(h.TABLES[0]+".csv"),float_precision="round_trip")
        self.assertEqual(len(df[df.setting=="primary"]),2450)
        for setting,sub in df.groupby("setting"):
            families = [f for f in h.r.FAMILIES if not h.r.SETTINGS[setting][2] or
                        f.startswith(("conditional","detection"))]
            adj = sub.holm_p.copy()
            np.testing.assert_allclose(h.r.correct(sub.copy(),families).holm_p,adj)
        self.assertTrue((df.loc[df.reason!="ok","family_p"]==1).all())
        self.assertTrue((df.loc[df.reason=="ok","valid_draws"]>=47500).all())
        paired,summary = h.compare(df,h.original())
        self.assertEqual(len(paired),10990)
        self.assertEqual(summary.hypotheses.sum(),10990)

