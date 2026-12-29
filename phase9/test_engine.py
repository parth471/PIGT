import unittest
import numpy as np
from .engine import Engine, UNITS, assess, p


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Engine("F1","cpu")
        sample = dict(np.load(cls.e.verify(p.OUT/"sample.npz")))
        cls.data = dict(x=sample["x"], nodes=sample["nodes"], features=cls.e.features,
                        units=UNITS, dates=sample["issues"][:,None]+np.arange(-6,1))

    def test_contract(self):
        self.e.validate(**self.data)
        for key in ("nodes","features","units","dates","x"):
            bad = self.data.copy()
            bad[key] = bad[key][:-1]
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.e.validate(**bad)

    def test_content(self):
        for key in ("features","nodes","units"):
            with self.assertRaises(ValueError):
                self.e.validate(**{**self.data,key:self.data[key][::-1]})
        for index,value in [(0,np.inf),(1,np.nan),(4,-1),(5,-1),(6,360),(9,99),(12,3)]:
            x = self.data["x"].copy()
            x[0,0,0,index] = value
            with self.assertRaises(ValueError):
                self.e.validate(**{**self.data,"x":x})
        with self.assertRaises(ValueError):
            self.e.validate(**{**self.data,"dates":self.data["dates"][:,::-1]})

    def test_policy(self):
        y = np.ones((1,8))
        y[:,2:6] = -1
        result = assess(y)
        np.testing.assert_array_equal(y[:,4:6],-1)
        np.testing.assert_array_equal(result["adjusted"][:,4:6],0)
        self.assertEqual(result["adjusted"][0,2],-1)
        self.assertFalse(any(result["after"].values()))
        for val in (np.nan,np.inf,360,-1):
            y[:,6] = val
            self.assertIsNone(assess(y)["adjusted"])

    def test_scope(self):
        with self.assertRaises(ValueError):
            Engine("production","cpu")
        with self.assertRaises(ValueError):
            self.e.forecast("ridge", leads=(2,), **self.data)

    def test_ridge(self):
        out = self.e.forecast("ridge", **self.data)
        self.assertEqual(out["raw"].shape,(2,4,12225,8))
        self.assertEqual(out["scope"],"historical")
        self.assertEqual(len(out["checkpoints"]),4)
