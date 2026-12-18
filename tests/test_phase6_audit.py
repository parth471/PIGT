"""Milestone 1 audit guardrails. No forecast scoring."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from src.models import phase6_audit as a


class Audit(unittest.TestCase):
    def test_leap_calendar(self):
        days = np.arange("2024-01-01","2025-01-01",dtype="datetime64[D]")
        a.calendar([days[:121],days[121:244],days[244:]])
        for bad in (np.delete(days,59),np.insert(days,59,days[59]),days[::-1]):
            with self.assertRaises(AssertionError):
                a.calendar([bad])

    def test_training_only(self):
        rows = [dict(fold=f,split=s,target_date="2022-11-"+d) for f,s,d in
                [("F1","train","08"),("F1","train","09"),("F1","inner_validation","10"),
                 ("F1","outer_evaluation","11"),("F2","train","12")]]
        flag = np.ones(15,dtype=bool)
        flag[7] = False
        np.testing.assert_array_equal(a.training_dates(rows,"F1",flag),[8])

    def test_joint_observations(self):
        x = np.ones((10,3,8))
        x[8,1,2] = np.nan
        x[9] = np.nan
        s = a.support(x,[7,8],[1,2])
        self.assertEqual(s["joint_min"],1)
        self.assertEqual(s["minimum_per_node"][2],1)
        self.assertEqual(s["minimum_per_node"][3],2)

    def test_graph(self):
        edge = np.array(np.where(~np.eye(9,dtype=bool)))
        graph = dict(nodes=np.arange(9),edge_index=edge)
        self.assertEqual(a.graph_check(graph),dict(weak=1,strong=1))
        edge[:,0] = edge[:,1]
        with self.assertRaises(ValueError):
            a.graph_check(graph)

    def test_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"sample"
            file.write_bytes(b"abc")
            row = dict(path=str(file),bytes=3,sha256=a.sha(file))
            a.validate_files([row])
            file.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                a.validate_files([row])

    @unittest.skipUnless((a.CACHE/"sources.npz").exists(),"Local B cache required")
    def test_geography(self):
        graphs,meta = a.geography()
        self.assertEqual(meta["wet"]-meta["excluded"],12225)
        self.assertEqual(meta["strong"],1)
        self.assertEqual(len(graphs),3)
        self.assertGreater(meta["depth_min_m"],0)
