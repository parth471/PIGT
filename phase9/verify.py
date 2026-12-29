"""Run the direct contract against the compact fixture and optional full archive."""
import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .engine import Engine, MODELS, UNITS, p


def verify(device, full=False):
    p.seed_all(2)
    engine = Engine("F1", device)
    sample = dict(np.load(engine.verify(p.OUT / "sample.npz")))
    extra = dict(np.load(engine.verify(p.OUT / "evaluation_7/expected.npz")))
    data = dict(x=sample["x"], nodes=sample["nodes"], features=engine.features,
                units=UNITS, dates=sample["issues"][:,None]+np.arange(-6,1))
    results = []
    for model in MODELS:
        output = engine.forecast(model, **data)
        np.testing.assert_array_equal(output["valid_dates"], sample["valid_dates"])
        for i,h in enumerate(p.H):
            expected = (extra[model+"_direct"][:,i-1] if i else
                        (sample["expected"] if model=="pigt_v3" else extra[model])[:,0])
            err = output["raw"][:,i].astype(float)-expected
            err[...,6] = (err[...,6]+180)%360-180
            results.append(dict(model=model,h=h,max_abs=np.abs(err).max((0,1)).tolist(),
                                passed=bool((np.abs(err)<=p.TOL).all())))
        print(model, output["before"], flush=True)
    print(json.dumps(results), flush=True)
    if full:
        for fold in p.FOLDS:
            e = Engine(fold, device)
            days = np.load(p.OUT/fold/"dates.npy")[:2,0]-1
            batch = e.historical(days)
            if fold=="F1":
                np.testing.assert_array_equal(batch["x"], data["x"])
            for model in MODELS:
                y = e.forecast(model, **batch)["raw"]
                ref = np.load(e.verify(p.OUT/fold/(model+"_direct.npy")), "r")[:2]
                err = y.astype(float)-ref
                err[...,6] = (err[...,6]+180)%360-180
                print(fold, model, np.abs(err).max(), flush=True)
                if not (np.abs(err)<=p.TOL).all():
                    raise AssertionError((fold,model))
    return all(r["passed"] for r in results)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu","cuda"], required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(2):
        raise SystemExit(int(not verify(args.device, args.full)))
