"""Select blends before scoring. Run from the project root after exporting predictions."""
import argparse
import pickle

import numpy as np
import pandas as pd

from pigt_v3 import OUT, SEEDS
from research_audit import DATA, RESULTS, NAMES, fit_ridge, predictions, error, mix, select


def ensemble(members):
    out = np.mean(members, axis=0)
    angles = np.deg2rad(np.stack([m[..., 6] for m in members]))
    s, c = np.sin(angles).mean(0), np.cos(angles).mean(0)
    out[..., 6] = np.where(np.hypot(s, c) < 1e-6, members[0][..., 6],
                           np.degrees(np.arctan2(s, c)) % 360)
    return out


def blend(p, ridge, weights):
    if len(weights) != 8 or not np.all((weights >= 0) & (weights <= 1)):
        raise ValueError("Invalid weights")
    return np.stack([mix(p[..., j], ridge[..., j], w, j)
                     for j, w in enumerate(weights)], axis=-1)


def candidates(split):
    members = {f"v3-{seed}": np.load(OUT / "predictions" / f"{split}_{seed}.npy",
                                      mmap_mode="r") for seed in SEEDS}
    members["v3-ensemble"] = ensemble(list(members.values()))
    return members


def freeze(bundle, ridge):
    y, pred = predictions("val", bundle, ridge, [])
    tables = []
    for name, values in candidates("val").items():
        frame = select({name: values, "Ridge": pred["Ridge"]}, y, model=name)
        frame = frame.rename(columns={"v2": "v3", "v2_weight": "v3_weight"})
        frame.insert(0, "model", name)
        tables.append(frame)
    pd.concat(tables).to_csv(OUT / "weights.csv", index=False, mode="x", float_format="%.9g")


def score(bundle, ridge):
    weights = pd.read_csv(OUT / "weights.csv")
    old = pd.read_csv(RESULTS / "research/weights.csv").set_index("target").loc[NAMES]
    rows, skills, intervals = [], [], []
    for split in ("val", "test"):
        y, pred = predictions(split, bundle, ridge, [42])
        pred["v2-hybrid"] = blend(pred["v2-42"], pred["Ridge"], old.v2_weight.to_numpy())
        for name, values in candidates(split).items():
            w = weights[weights.model == name].set_index("target").loc[NAMES]
            pred[name] = values
            pred[name + "-hybrid"] = blend(values, pred["Ridge"], w.v3_weight.to_numpy())
        np.save(OUT / "predictions" / f"{split}_hybrid.npy", pred["v3-ensemble-hybrid"])
        daily = {}
        for name, p in pred.items():
            if p.shape != y.shape or not np.isfinite(p).all():
                raise ValueError(name)
            errors = []
            for j, target in enumerate(NAMES):
                e = error(p[..., j], y[..., j], j)
                errors.append(e.mean(axis=1, dtype=float))
                rows.append([split, name, target, e.mean(dtype=float),
                             np.sqrt(np.square(e).mean(dtype=float))])
            daily[name] = np.column_stack(errors)
        base = daily["Persistence"].mean(0)
        for name, d in daily.items():
            skills.append([split, name, 100 * (1 - d.mean(0) / base).mean()])
        # Paired moving-block intervals for the difference in mean skill.
        for length in (7, 14):
            n = len(y)
            starts = np.random.default_rng(42).integers(0, n-length+1, (5000, (n+length-1)//length))
            ids = (starts[..., None] + np.arange(length)).reshape(5000, -1)[:, :n]
            sampled = {k: v[ids].mean(1) for k, v in daily.items()
                       if k in ("Persistence", "v2-hybrid", "v3-42-hybrid", "v3-ensemble-hybrid",
                                "v3-42", "v3-ensemble")}
            for name in ("v3-42", "v3-ensemble"):
                for ref in (name, "v2-hybrid"):
                    diff = sampled[ref] - sampled[name + "-hybrid"]
                    gains = 100 * (diff / sampled["Persistence"]).mean(1)
                    intervals.append([split, name + "-hybrid", ref, length,
                                      *np.quantile(gains, [.025, .975])])
        del pred
    for filename, data, cols in [
        ("scores", rows, "split model target mae rmse"),
        ("skill", skills, "split model skill_pct"),
        ("intervals", intervals, "split model reference block_days low_pp high_pp")]:
        pd.DataFrame(data, columns=cols.split()).to_csv(OUT / f"{filename}.csv",
                                                       index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "score"])
    args = parser.parse_args()
    with (DATA / "feature_scaler.pkl").open("rb") as f:
        bundle = pickle.load(f)
    (freeze if args.action == "freeze" else score)(bundle, fit_ridge(bundle))
