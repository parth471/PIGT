"""Descriptive spatial regression checks."""
import unittest
import numpy as np
import pandas as pd
from src.models import phase6_spatial as s
from src.models.phase6_maps import grid


class Spatial(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((3,2,8))
        self.y = self.a.copy()
        self.v = np.ones_like(self.y,bool)
        self.w = np.array([[[1.,.5]],[[1.,1.]]])

    def measure(self,n=2):
        return s.accumulate(self.a,self.y,self.v,self.w,n)

    def test_circular_errors_and_bias(self):
        self.a[:,0,6] = [359,1,3]
        self.y[:,0,6] = 1
        self.a[:,1,6] = [179,181,180]
        x,_ = self.measure()
        z = s.node_metrics(x,np.ones((2,8)))
        np.testing.assert_allclose(z[0,6,:3],[4/3,np.sqrt(8/3),0],atol=1e-12)
        self.assertAlmostEqual(abs(z[1,6,2]),180)

    def test_weighted(self):
        self.a[:,0] = -1
        self.a[:,1] = 4
        x,d = self.measure()
        a,b = s.metrics(d.sum(0))
        np.testing.assert_allclose(a[:,0,0],[2,2.5])
        np.testing.assert_allclose(b[:,0,0],np.sqrt([6,8.5]))
        self.assertEqual(s.node_metrics(x,a[0])[0,0,2],-1)

    def test_pooled(self):
        self.a[0] = 3
        _,d = self.measure()
        a,b = s.metrics(d[:1].sum(0)+d[1:].sum(0))
        np.testing.assert_allclose(b,np.sqrt(3))
        np.testing.assert_allclose(s.skill(a,np.full_like(a,2)),50)

    def test_missing(self):
        self.v[:,0] = False
        self.a[:,0] = np.nan
        x,_ = self.measure()
        z = s.node_metrics(x,np.zeros((2,8)))
        self.assertTrue(np.isnan(z[0,:,:4]).all())
        self.assertTrue(np.isnan(z[:,:,3]).all())
        self.assertTrue((z[0,:,4]==0).all())

    def test_chunks(self):
        self.a[:] = np.random.default_rng(42).normal(size=self.a.shape)
        for x,y in zip(self.measure(1),self.measure(3)):
            np.testing.assert_allclose(x,y,atol=1e-14)

    def test_mapping(self):
        image = grid([0,122],[1,2])
        self.assertEqual(image[1,1],2)
        self.assertEqual(np.isfinite(image).sum(),2)

    @unittest.skipUnless((s.DEST/"spatial_analysis_inventory.json").exists(),"Local analysis")
    def test_exports(self):
        inv = s.read(s.DEST/"spatial_analysis_inventory.json")
        for item in inv["arrays"]+inv["outputs"]+inv["inputs"]:
            self.assertEqual(s.sha(s.ROOT/item["path"]),item["sha256"])
        self.assertEqual(len(inv["outputs"]),15)
        daily = np.load(s.DATA/"daily.npy",mmap_mode="r")
        paired = np.load(s.DATA/"paired.npy",mmap_mode="r")
        for j,v in enumerate(s.metrics(daily)):
            np.testing.assert_allclose(paired[...,j],v[:,:-1]-v[:,[-1]])
        for i,j in [(1,2),(3,4),(5,6)]:
            np.testing.assert_allclose(daily[:,:,:,i]+daily[:,:,:,j],daily[:,:,:,0],atol=1e-9)
        old = pd.read_csv(s.OUT/"temporal_model_metrics.csv")
        current = pd.read_csv(s.DEST/"regional_model_metrics.csv")
        match = current[(current.weight=="equal")&(current.region=="domain")].merge(
            old,on=["scope","model","target"])
        self.assertEqual(len(match),192)
        for col in ["mae","rmse","skill_pct"]:
            np.testing.assert_allclose(match[col+"_x"],match[col+"_y"],atol=1e-10)

