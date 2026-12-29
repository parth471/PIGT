"""Historical sensitivity only. Never route these results to the dashboard."""
import sys
import numpy as np
from .engine import Engine, p


def compare(path):
    p.seed_all(2)
    e = Engine("F3","cuda")
    batch = e.historical(["2024-10-23"])
    x = np.load(path,allow_pickle=False)
    np.testing.assert_array_equal(x[...,:5],batch["x"][...,:5])
    np.testing.assert_array_equal(x[...,8:],batch["x"][...,8:])
    a = e.forecast("pigt_v3",**batch)["raw"]
    b = e.forecast("pigt_v3",**dict(batch,x=x))["raw"]
    diff = b.astype(float)-a
    diff[...,6] = (diff[...,6]+180)%360-180
    print(p.TARGETS)
    print(np.mean(abs(diff),axis=(0,2)))


if __name__=="__main__":
    compare(sys.argv[1])
