"""Milestone 4 deterministic and numerical regression checks."""
import unittest
import numpy as np
import pandas as pd
from src.models import phase6_extremes as e


class Extreme(unittest.TestCase):
    def setUp(self):
        self.y = np.ones((3,2,8))
        self.a = self.y.copy()
        self.cut = np.ones((2,2,6))
        self.valid = np.ones_like(self.a,bool)
        self.w = np.array([[[1.,.5]],[[1.,1.]]])

    def classify(self,x):
        return e.p.e.classify(x,self.valid,self.cut)

    def test_forecast_thresholds(self):
        self.a[0,:,4:6] = 2
        self.a[0,0,7] = .5
        self.a[0,0,2:4] = [.6,.8]
        self.a[0,1,2:4] = [.8,.8]
        pred = self.classify(self.a)
        np.testing.assert_array_equal(pred[0,:,3],[0,1])
        np.testing.assert_array_equal(pred[0,:,10],[1,0])
        self.assertFalse(pred[1,0,0])

    def test_errors(self):
        self.y[:,:,2:4] = 0
        self.a[:,:,2:4] = [3,4]
        self.a[:,:,6] = 359
        v = e.errors(self.a,self.y)
        np.testing.assert_array_equal(v[...,3],5)
        np.testing.assert_array_equal(v[...,7:10],2)
        self.assertEqual(v.shape[-1],18)

    def test_confusion(self):
        cm = e.confusion(np.array([1,1,0,0,0,255]),np.array([1,0,1,1,0,1])).sum(0)
        np.testing.assert_array_equal(cm,[1,2,1,1])
        np.testing.assert_allclose(e.scores(cm),[1/3,.5,.4,.25])
        self.assertTrue(np.isnan(e.scores(np.zeros(4))).all())
        with self.assertRaises(ValueError):
            e.confusion(np.array([1]),np.array([255]))

    def test_weighting_and_chunks(self):
        self.y[:,:,0] = 2
        self.a[:,1,0] = 5
        args = e.errors(self.a,self.y),self.classify(self.y),self.classify(self.a)
        total,cm = e.aggregate(*args,self.w)
        np.testing.assert_allclose(total[0,0,0,0,0],[2.5,5.5,1.5])
        np.testing.assert_allclose(cm[0,0,0,0],[.5,0,0,1])
        pieces = [e.aggregate(*(a[ix] for a in args),self.w)
                  for ix in (slice(0,1),slice(1,None))]
        for result,part in zip((total,cm),zip(*pieces)):
            np.testing.assert_allclose(result,np.concatenate(part))

    def test_sparse(self):
        self.assertFalse(e.gate(121,5,121,5,2,True))
        self.assertFalse(e.gate(1000,30,500,5,1,True))
        self.assertTrue(e.gate(100,20,10,4,2,True))
        self.assertTrue(np.isnan(e.s.metrics(np.zeros(3))[0]))

    @unittest.skipUnless((e.DEST/"extreme_analysis_inventory.json").exists(),"Local results")
    def test_inventory(self):
        inv = e.read(e.DEST/"extreme_analysis_inventory.json")
        for k in ("inputs","arrays","outputs"):
            e.p.a.validate_files(inv[k])
        self.assertEqual(len(inv["outputs"]),9)

    @unittest.skipUnless((e.DATA/"conditional.npy").exists(),"Local results")
    def test_pooled_and_alignment(self):
        x = np.load(e.DATA/"conditional.npy",mmap_mode="r")
        cm = np.load(e.DATA/"confusion.npy",mmap_mode="r")
        np.testing.assert_array_equal(x[:,0,0,1,0,10,0,2].sum(),139651)
        self.assertEqual((x[:,0,0,1,0,10,0,2]>0).sum(),52)
        self.assertEqual(x[:,0,0,1,0,8,0,2].sum(),121)
        z = x[:,0,5,0,0,10,0].sum(0)
        table = pd.read_csv(e.DEST/"extreme_regional_performance.csv")
        row = table[(table.region=="domain")&(table.event=="compound")&(table.model=="pigt_v3")]
        pooled = row[row.scope=="pooled"].iloc[0]
        np.testing.assert_allclose(e.s.metrics(z),[pooled.mae_event,pooled.rmse_event])
        self.assertTrue(np.isnan(row[row.scope=="F1"].mae_event.iloc[0]))
        self.assertFalse(row[row.scope=="F3"].both_supported.iloc[0])
        self.assertAlmostEqual(e.scores(cm[:,0,5,0,0,7].sum(0))[3],pooled.csi)
        spatial = np.load(e.s.DATA/"daily.npy",mmap_mode="r")
        for j,k in enumerate(e.CHANNEL):
            if k!=8:
                np.testing.assert_allclose(x[:,0,:,:,0,j].sum(-2),spatial[:,:,:,0,k],
                                           atol=1e-8,rtol=1e-10)

