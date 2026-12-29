"""Read-only full outer replay. Compare each raw cell and report physical counts."""
from threadpoolctl import threadpool_limits
import numpy as np
from .engine import Engine, MODELS, screen, p


def run():
    p.seed_all(2)
    for fold in p.FOLDS:
        e = Engine(fold,"cuda")
        issues = np.load(e.verify(p.OUT/fold/"dates.npy"))[:,0]-1
        for model in MODELS:
            expected = np.load(e.verify(p.OUT/fold/(model+"_direct.npy")), "r")
            maximum = np.zeros(8)
            counts = {}
            for i in range(0,len(issues),2):
                data = e.historical(issues[i:i+2])
                raw = e.forecast(model, **data)["raw"]
                for key, n in screen(raw).items():
                    counts[key] = counts.get(key,0)+n
                error = raw.astype(float)-expected[i:i+2]
                error[...,6] = (error[...,6]+180)%360-180
                maximum = np.maximum(maximum, np.abs(error).max((0,1,2)))
            print(fold, model, len(issues), maximum.tolist(), counts, flush=True)
            if not (maximum <= p.TOL).all():
                raise AssertionError((fold,model,maximum))


if __name__=="__main__":
    with threadpool_limits(2):
        run()
