"""Observation-only protocol regressions."""
import unittest
import csv
import numpy as np
from src.models import phase6_protocol as p
from src.models import phase6_regions as r, phase6_events as e


class Protocol(unittest.TestCase):
    def test_partition_boundaries(self):
        static = np.array([[200.,15,85],[201,14,84]])
        area,m = r.regions(static)
        for k in ["shallow","north","east"]:
            np.testing.assert_array_equal(m[k],[True,False])
        self.assertLess(area[0],area[1])

    def test_train_only(self):
        x = np.arange(6*3*8,dtype=float).reshape(6,3,8)
        x[0,0,0] = np.nan
        ix = np.arange(4)
        ids = np.arange(3)
        a,n = e.fit(x,ix,ids,minimum=3,tile=1)
        self.assertEqual(n[0,0],3)
        self.assertAlmostEqual(a[0,1,0,0],69.6)
        x[4:] = -1e6
        b,_ = e.fit(x,ix,ids,minimum=3,tile=3)
        np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            e.fit(x,ix,ids,minimum=4)

    def test_constant_and_ties(self):
        x = np.ones((5,2,8))
        x[:,:,2:4] = [3,4]
        cut,_ = e.fit(x,np.arange(4),np.arange(2),minimum=4)
        self.assertEqual(cut[0,1,0,2],5)
        events = e.classify(x,np.ones_like(x,bool),cut[0])
        self.assertFalse(events[:,:,:7].any())
        self.assertTrue((events[:,:,9]==1).all())

    def test_compound_and_missing(self):
        x = np.ones((1,4,8))
        x[:,:,4:6] = 3
        x[:,:,7] = .2
        v = np.ones_like(x,bool)
        v[0,1,4] = False
        x[0,2,5] = .3
        x[0,3,5] = 0
        m = e.classify(x,v,np.ones((2,4,6)))
        np.testing.assert_array_equal(m[0,:,-1],[1,255,0,0])
        np.testing.assert_array_equal(m[0,:,8],[0,0,1,255])

    def test_episodes(self):
        mask = np.array([[1,0],[0,1],[0,255],[1,0]])
        row = r.summarize(mask,np.array([1.,2.]))
        self.assertEqual(row[:7],[7,3,3,2,3,4,2])
        self.assertEqual(row[-3:],[2,2,1])
        self.assertEqual(r.summarize(mask*0,np.ones(2))[-3:],[0,0,0])

    def test_calendar(self):
        rows = [dict(fold="F",split="train",input_end="2022-11-07",target_date="2022-11-08"),
                dict(fold="F",split="outer_evaluation",target_date="2024-01-01")]
        with self.assertRaises(AssertionError):
            p.selection(rows,"F",np.ones(8,bool),np.array(["2024-01-02"],dtype="datetime64[D]"))

    @unittest.skipUnless((p.DATA/"F3/strict.npy").exists(),"Local masks required")
    def test_products(self):
        inv = p.read(p.DEST/"extreme_threshold_inventory.json")
        self.assertEqual(inv["F3"]["feature_end"],"2024-07-12")
        self.assertEqual(inv["F3"]["target_end"],"2024-07-13")
        with (p.DEST/"event_support_summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows),693)
        for f,info in inv.items():
            for item in info.values():
                if isinstance(item,dict) and "path" in item:
                    self.assertEqual(p.sha(p.ROOT/item["path"]),item["sha256"])
            for model in (*p.a.q.MODELS,p.a.p.MODEL):
                d = p.a.p.BASE/f if model==p.a.p.MODEL else p.folder(f,model)
                for k,digest in info["shared_observations"].items():
                    self.assertEqual(p.sha(d/"outer_evaluation"/(k+".npy")),digest)
            masks = [np.load(p.DATA/f/(level+".npy"),mmap_mode="r")
                     for level in ("strict","primary","broad")]
            for j in [0,1,2,3,4,5,6,7,10]:
                for x,y in zip(masks,masks[1:]):
                    self.assertTrue((x[:,:,j]<=y[:,:,j]).all())
            for row in rows:
                if row["fold"]==f and row["region"]=="domain" and row["level"]=="primary":
                    j = list(e.EVENTS).index(row["event"])
                    self.assertEqual((masks[1][:,:,j]==1).sum(),int(row["event_node_days"]))

