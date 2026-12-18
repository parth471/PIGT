"""Preregistered families, bootstrap arithmetic and saved estimates."""
import unittest
import numpy as np
import pandas as pd
from src.models import phase6_reliability as r


class Reliability(unittest.TestCase):
    def test_resampling(self):
        for block in (7,14):
            draws = r.counts(block)
            np.testing.assert_array_equal(draws,r.counts(block))
            rng = np.random.default_rng(42)
            for f,n in zip(r.FOLDS,(121,123,122)):
                ix = r.sample_indices(n,block,rng,5000)
                self.assertTrue((ix>=0).all() and (ix<n).all())
                self.assertTrue((np.diff(ix[:,:block],axis=1)==1).all())
                chunk = draws[:,r.e.SLICES[f]]
                np.testing.assert_array_equal(chunk.sum(1),np.full(5000,n))
                np.testing.assert_array_equal(np.bincount(ix[1],minlength=n),chunk[1])

    def test_paired_and_nonlinear(self):
        x = np.ones((2,6,8,3))
        x[0,:,:,0:2] = [3,9]
        x[:,5,:,0] /= 2
        x[:,5,:,1] /= 4
        draws = np.array([[2,0],[0,2],[1,1]])
        m = r.simulate(x,draws,"regional")
        self.assertAlmostEqual(m["regional_RMSE"][0,0,0],np.sqrt(5))
        np.testing.assert_allclose(m["aggregate_skill"][:,5],50)
        np.testing.assert_allclose(m["regional_MAE"][:,1],m["regional_MAE"][:,0])
        np.testing.assert_allclose(m["regional_MAE"][:,0],2*m["regional_MAE"][:,5])
        x[1,5,:,0] = 1
        self.assertAlmostEqual(r.simulate(x,draws,"regional")["aggregate_skill"][0,5,0],37.5)

    def test_csi(self):
        cm = np.array([[1,0,2,0],[0,2,3,1]],float)[:,None,None,:]
        v = r.simulate(cm,np.array([[1,1],[0,2]]),"detection")["detection_CSI"][:,0,0]
        np.testing.assert_allclose(v,[.25,.25,0])
        cm[1,0,0,3] = 0
        self.assertTrue(np.isnan(r.reconstruct(cm,"detection")["detection_CSI"][1,0,0]))

    def test_null_centering(self):
        self.assertEqual(r.infer(np.zeros(5001),True)[5],1)
        self.assertAlmostEqual(r.infer(np.ones(5001),True)[5],1/5001)
        self.assertAlmostEqual(r.infer(np.array([2.,4.,3.,1.,0.]),True)[5],3/5)

    def test_invalid_draws(self):
        v = np.ones(5001)
        v[1:251] = np.nan
        out = r.infer(v,True)
        self.assertEqual(out[:3],(4750,.95,"ok"))
        self.assertAlmostEqual(out[5],1/4751)
        v[251] = np.nan
        out = r.infer(v,True)
        self.assertEqual(out[2],"draws")
        self.assertTrue(np.isnan(out[3]))
        self.assertEqual(out[6],1)
        self.assertEqual(r.infer(v,False)[2],"support")
        self.assertEqual(r.infer(np.full(5001,np.nan),False)[0],0)

    def test_holm_membership(self):
        np.testing.assert_allclose(r.adjust([.04,.01,1,.03])[0],[.09,.04,1,.09])
        keys = r.expected_keys(r.FAMILIES)
        self.assertEqual(len(keys),2450)
        for family,size in r.FAMILIES.items():
            self.assertEqual(sum(k[0]==family for k in keys),size)
        df = pd.DataFrame(list(keys),columns=r.KEY)
        df.iloc[1] = df.iloc[0]
        with self.assertRaises(ValueError):
            r.correct(df,r.FAMILIES)

    def test_circular_stats(self):
        a = np.zeros((2,1,8))
        a[:,:,6] = [[359],[2]]
        y = np.zeros_like(a)
        _,daily = r.s.accumulate(a,y,np.ones_like(a,bool),np.ones((1,1,1)),1)
        m = r.simulate(daily[:,:,0],np.array([[1,1]]),"conditional")
        self.assertAlmostEqual(m["conditional_MAE"][0,0,6],1.5)
        self.assertAlmostEqual(m["conditional_RMSE"][0,0,6],np.sqrt(2.5))

    @unittest.skipUnless((r.e.DATA/"conditional.npy").exists(),"Daily arrays required")
    def test_point_estimates(self):
        self.assertEqual(r.point_checks(r.inputs()),33264)

    @unittest.skipUnless((r.DEST/"statistical_analysis_inventory.json").exists(),"Local results")
    def test_saved_families(self):
        meta = r.read(r.DEST/"statistical_analysis_inventory.json")
        for key in ("inputs","counts","outputs"):
            r.p.a.validate_files(meta[key])
        primary = pd.concat([pd.read_csv(r.DEST/(k+".csv")) for k in r.NAMES
                            if k.endswith("significance")])
        primary = primary[primary.setting=="primary"].copy().reset_index(drop=True)
        self.assertEqual(len(primary),2450)
        withheld = primary[primary.reason!="ok"]
        self.assertTrue((withheld.family_p==1).all() and withheld.lower.isna().all())
        adjusted = primary.holm_p.copy()
        np.testing.assert_allclose(adjusted,r.correct(primary,r.FAMILIES).holm_p,atol=1e-12)

