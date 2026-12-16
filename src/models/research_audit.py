"""Fixed-split PIGTv2 research audit. Run after exporting each seed's predictions."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from reconstructed_train import ReconstructedTrainX
from predict_ridge import transform_input, NAMES, LINEAR

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/final"
RESULTS = ROOT / "results"
OUT = RESULTS / "research"
STEMS = {7: "pigt_v2_seed7", 21: "pigt_v2_seed21", 42: "pigt_v2_best"}
GRID = np.linspace(0, 1, 11)


def read(name):
    return np.load(DATA / (name + ".npy"), mmap_mode="r")


def physical(z, scales):
    return np.stack([z[..., j] * float(scales[n].scale_[0]) + float(scales[n].mean_[0])
                     for j, n in enumerate(NAMES)], axis=-1)


def fit_ridge(bundle):
    """Sample node-days without materializing the 2.4 GB window array."""
    windows = ReconstructedTrainX(DATA)
    y = windows.corresponding_y()
    sample = np.random.default_rng(42).choice(len(y) * y.shape[1], 80000, replace=False)
    days, nodes = divmod(sample, y.shape[1])
    x = np.empty((len(days), 98), np.float32)
    for d in np.unique(days):
        idx = np.flatnonzero(days == d)
        x[idx] = transform_input(windows[d][:, nodes[idx]], bundle["features"])
    targets = y[days, nodes]
    a = np.deg2rad(physical(targets, bundle["targets"])[:, 6])
    return Ridge(alpha=1.).fit(x, np.column_stack([targets[:, LINEAR], np.sin(a), np.cos(a)]))


def predictions(split, bundle, ridge, seeds):
    x, y = read("X_" + split), read("Y_" + split)
    truth = physical(y, bundle["targets"])
    pred = {"Persistence": physical(x[:, -1], bundle["features"])}
    out = np.empty_like(truth)
    for i, history in enumerate(x):
        z = ridge.predict(transform_input(history, bundle["features"]))
        out[i][:, LINEAR] = z[:, :7]
        out[i, :, 6] = np.degrees(np.arctan2(z[:, 7], z[:, 8])) % 360
    angle = out[..., 6].copy()
    pred["Ridge"] = physical(out, bundle["targets"])
    pred["Ridge"][..., 6] = angle
    for seed in seeds:
        path = RESULTS / "diagnostics" / f"{STEMS[seed]}_{split}_predictions.npz"
        with np.load(path) as f:
            if not np.array_equal(y, f["truth"]):
                raise ValueError(f"Target mismatch in {path}")
            pred[f"v2-{seed}"] = physical(f["predictions"], bundle["targets"])
    return truth, pred


def mix(a, b, w, j):
    if j != 6:
        return w * a + (1 - w) * b
    u, v = np.deg2rad(a), np.deg2rad(b)
    s = w * np.sin(u) + (1 - w) * np.sin(v)
    c = w * np.cos(u) + (1 - w) * np.cos(v)
    return np.where(np.hypot(s, c) < 1e-6, b, np.degrees(np.arctan2(s, c)) % 360)


def error(p, y, j):
    diff = p - y
    return np.abs((diff + 180) % 360 - 180 if j == 6 else diff)


def select(pred, truth, model="v2-42"):
    # Require gains over both endpoints in both validation halves.
    rows = []
    for j, target in enumerate(NAMES):
        a, b = pred[model][..., j], pred["Ridge"][..., j]
        losses = np.array([error(mix(a, b, w, j), truth[..., j], j).mean(axis=1)
                           for w in GRID])
        k = losses.mean(axis=1).argmin()
        halves = np.stack([part.mean(axis=1) for part in np.split(losses, 2, axis=1)])
        keep = (halves[:, k] < halves[:, [0, -1]].min(axis=1)).all()
        chosen = k if keep else (0 if losses[0].mean() <= losses[-1].mean() else -1)
        rows.append(dict(target=target, ridge=losses[0].mean(), v2=losses[-1].mean(),
                         candidate_weight=GRID[k], candidate_mae=losses[k].mean(),
                         v2_weight=GRID[chosen], selected_mae=losses[chosen].mean()))
    return pd.DataFrame(rows)


def audit_inputs():
    meta = json.loads((DATA / "metadata.json").read_text())
    dates = pd.date_range(**meta["time_range"])[7:]
    if meta["target_order"] != NAMES or len(dates) != 785:
        raise ValueError("Unexpected calendar or channels")
    previous = read("Y_train")
    if previous.shape != (549, 12204, 8) or not np.isfinite(previous).all():
        raise ValueError("Invalid training targets")
    offset = len(previous)
    periods = {}
    for split in ("val", "test"):
        x, y = read("X_" + split), read("Y_" + split)
        if x.shape != (118, 7, 12204, 13) or y.shape != (118, 12204, 8):
            raise ValueError(split)
        timeline = np.concatenate([previous[-7:], y])
        for i, window in enumerate(x):
            if not np.isfinite(window).all() or not np.array_equal(window[..., :8], timeline[i:i+7]):
                raise ValueError(f"Broken history at {split} {i}")
        if not np.isfinite(y).all():
            raise ValueError(split)
        periods[split] = dates[offset:offset+len(y)]
        offset += len(y)
        previous = y
    return periods


def intervals(daily, split):
    rows = []
    for length in (7, 14):
        n = len(next(iter(daily.values())))
        rng = np.random.default_rng(42)
        starts = rng.integers(0, n-length+1, (5000, (n+length-1)//length))
        ids = (starts[..., None] + np.arange(length)).reshape(5000, -1)[:, :n]
        for name, values in daily.items():
            for base in ("Persistence", "Ridge", "v2-42"):
                if name == base:
                    continue
                delta = values - daily[base]
                lo, hi = np.quantile(delta[ids].mean(axis=1), [.025, .975], axis=0)
                for j, target in enumerate(NAMES):
                    rows.append([split, name, base, target, length, delta[:, j].mean(), lo[j], hi[j]])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Select weights from validation only")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    periods = audit_inputs()
    with (DATA / "feature_scaler.pkl").open("rb") as f:
        bundle = pickle.load(f)
    lat = read("node_lat")
    regions = {"south": lat < 14, "central": (lat >= 14) & (lat <= 16), "north": lat > 16}
    ridge = fit_ridge(bundle)
    path = OUT / "weights.csv"
    if args.freeze:
        truth, pred = predictions("val", bundle, ridge, [42])
        select(pred, truth).to_csv(path, index=False, mode="x")
        return
    weights = pd.read_csv(path)
    if weights.target.tolist() != NAMES or not weights.v2_weight.between(0, 1).all():
        raise ValueError("Invalid blend configuration")
    scores, bounds, runs = [], [], []
    for seed, stem in STEMS.items():
        log = json.loads((RESULTS / "training" / f"{stem}_history.json").read_text())
        hist = log["history"]
        best = min(hist, key=lambda r: r["validation"]["loss"])
        if log["seed"] != seed:
            raise ValueError(stem)
        runs.append([seed, stem, log["device"], len(hist), best["epoch"],
                     best["validation"]["loss"], sum(r["seconds"] for r in hist)])
    for split, dates in periods.items():
        truth, pred = predictions(split, bundle, ridge, STEMS)
        pred["Blend"] = np.stack([mix(pred["v2-42"][..., j], pred["Ridge"][..., j], w, j)
                                  for j, w in enumerate(weights.v2_weight)], axis=-1)
        daily = {}
        for name, p in pred.items():
            if not np.isfinite(p).all():
                raise ValueError(name)
            err = np.stack([error(p[..., j], truth[..., j], j) for j in range(8)], axis=-1)
            daily[name] = err.mean(axis=1, dtype=float)
            def record(group, e):
                mae = e.mean(axis=(0, 1), dtype=float)
                rmse = np.sqrt(np.square(e).mean(axis=(0, 1), dtype=float))
                for j, target in enumerate(NAMES):
                    scores.append([split, name, group, target, *e.shape[:2], mae[j], rmse[j]])
            record("all", err)
            for month in dates.month.unique():
                record(f"2024-{month:02}", err[dates.month == month])
            for region, mask in regions.items():
                record(region, err[:, mask])
        bounds.extend(intervals(daily, split))
    for filename, rows, cols in [
        ("runs", runs, "seed checkpoint device epochs best_epoch validation_loss seconds"),
        ("intervals", bounds, "split model baseline target block_days delta_mae low high"),
        ("scores", scores, "split model group target days nodes mae rmse")]:
        df = pd.DataFrame(rows, columns=cols.split())
        df.to_csv(OUT / f"{filename}.csv", index=False, float_format="%.8f")
    seeds = df[(df.group == "all") & df.model.str.startswith("v2-")]
    summary = seeds.groupby(["split", "target"])[["mae", "rmse"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT / "seed_summary.csv", float_format="%.8f")


if __name__ == "__main__":
    main()
