"""Adversarial checks independent of local ocean files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from src.models.phase5_preprocessing import causal, eligibility, fit, geometry
from src.models.phase5_dataset import history, transform
from src.models.phase5_raw import align, direction, START, wind


class PreprocessingTests(unittest.TestCase):
    def test_future_perturbation(self):
        raw = np.random.default_rng(7).normal(size=(24,12,8)).astype("f4")
        raw[:16,0,4] = np.nan
        raw[11:13,3,1] = np.nan
        raw[0,2,6] = np.nan
        alt = raw.copy()
        alt[16:] = 1234
        alt[16:,0,4] = np.nan
        ref = np.ones((24,12,2))
        other = ref.copy()
        other[16:] = np.nan
        static = np.arange(36).reshape(12,3)
        ids = eligibility(raw,ref,16)
        np.testing.assert_array_equal(ids,np.arange(1,12))
        np.testing.assert_array_equal(ids,eligibility(alt,other,16))
        stats = fit(raw,static,ids,16,"F1")
        self.assertEqual(stats,fit(alt,static,ids,16,"F1"))
        self.assertEqual(stats["features"]["count"][1],15*11-2)
        self.assertEqual(stats["targets"]["count"][1],9*11-2)
        with TemporaryDirectory() as tmp:
            snapshots = []
            for k, data in enumerate((raw,alt)):
                path = Path(tmp)/str(k)
                path.mkdir()
                age = causal(data,ids,24,path)
                means = np.load(path/"means.npy")
                snapshots.append([history(data,ids,age,means,t)[0]
                                  for t in range(7,17)])
                del age
            np.testing.assert_array_equal(*snapshots)
            self.assertTrue(np.isfinite(snapshots).all())

    def test_bounded_fill_and_cold_start(self):
        a = np.ones((12,3,8),dtype="f4")
        a[1:,0,1] = np.nan
        a[0,:,6] = [np.nan,359,1]
        a[0,:,4] = np.nan
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            code = causal(a,np.arange(3),12,path)
            np.testing.assert_array_equal(code[:9,0,1],[0,1,2,3,4,5,6,7,254])
            means = np.load(path/"means.npy")
            x, flags = history(a,np.arange(3),code,means,7)
            self.assertTrue(np.isnan(x[0,:,4]).all())
            self.assertTrue((flags[0,:,4] == 255).all())
            self.assertAlmostEqual(float(x[0,0,6])%360,0,places=4)
            self.assertEqual(flags[0,0,6],254)
            del code, flags

    def test_vector_interpolation_across_north(self):
        weights = np.array([[[0],[0],[.5]],[[0],[1],[.5]]])
        angles = np.deg2rad([359.,1.])
        u = np.tile(-np.sin(angles),(1,4,1,1))
        v = np.tile(-np.cos(angles),(1,4,1,1))
        speed, angle, legacy, old_angle, n = wind(u,v,weights)
        self.assertAlmostEqual(speed.item(),np.cos(np.deg2rad(1)))
        self.assertAlmostEqual(legacy.item(),1)
        self.assertAlmostEqual(angle.item()%360,0)
        self.assertAlmostEqual(old_angle.item(),180)
        self.assertEqual(n.item(),4)

    def test_reversal_calm_missing_and_units(self):
        u = np.array([3.,-3.,3.,-3.]).reshape(1,4,1,1)
        weights = np.array([[[0],[0],[1]]])
        speed, angle, legacy, _, _ = wind(u,np.zeros_like(u),weights)
        self.assertEqual(speed.item(),3)
        self.assertEqual(legacy.item(),0)
        self.assertTrue(np.isnan(angle.item()))
        self.assertTrue(np.isnan(direction(1e-8,0)))
        self.assertEqual(direction(1,0),270)
        u[0,0] = np.nan
        speed, angle, _, _, n = wind(u,np.zeros_like(u),weights)
        self.assertTrue(np.isnan(speed.item()) and np.isnan(angle.item()))
        self.assertEqual(n.item(),3)
        with self.assertRaises(ValueError):
            wind(u[:,:3],u[:,:3],weights)

    def test_schedule(self):
        with self.assertRaises(ValueError):
            align(np.array([START, START]),24)
        with self.assertRaises(ValueError):
            align(np.array([START+np.timedelta64(1,"h")]),6)
        self.assertEqual(align(np.array([START+1]),24)[0],-1)

    def test_graph_ties_and_reproducibility(self):
        ids = np.arange(16)
        static = np.column_stack([ids+1,ids//4,ids%4])
        g = geometry(static,ids,ids,1)
        h = geometry(static,ids,ids,1)
        for name in g:
            np.testing.assert_array_equal(g[name],h[name])
        src, dst = g["edge_index"]
        self.assertTrue((src != dst).all())
        for i in ids:
            d = np.linalg.norm(static[:,1:]-static[i,1:],axis=1)
            np.testing.assert_array_equal(dst[src==i],np.argsort(d,kind="stable")[1:9])
        with self.assertRaises(ValueError):
            geometry(static,ids,ids[:8],1)

    def test_feature_cutoff_and_inverse(self):
        raw = np.arange(20*10*8,dtype="f4").reshape(20,10,8)
        static = np.ones((10,3))
        stats = fit(raw,static,np.arange(10),16,"F1")
        self.assertEqual(stats["features"]["offset"][0],raw[:15,:,0].mean())
        self.assertEqual(stats["targets"]["offset"][0],raw[7:16,:,0].mean())
        y = transform(raw,stats["targets"])
        np.testing.assert_array_equal(y[:,:,6],raw[:,:,6])
        np.testing.assert_allclose(transform(y,stats["targets"],True),raw,atol=.0001)
