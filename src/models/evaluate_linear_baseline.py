"""Fit a training-only multi-output Ridge baseline and score val/test."""
from __future__ import annotations
import json, os, pickle
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "final"
OUT = ROOT / "results" / "diagnostics"
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
LINEAR = [0, 1, 2, 3, 4, 5, 7]
MAX_ROWS = int(os.environ.get("PIGT_RIDGE_TRAIN_ROWS", "80000"))
SEED = int(os.environ.get("PIGT_SEED", "42"))

def circular_x(x, fs):
    angle = np.deg2rad(x[..., 6] * float(fs["wind_direction"].scale_[0]) + float(fs["wind_direction"].mean_[0]))
    return np.concatenate([x[..., :6], np.sin(angle)[..., None], np.cos(angle)[..., None], x[..., 7:]], axis=-1)

def metrics(pred, truth, scalers):
    results = {}
    for j, name in enumerate(NAMES):
        s = scalers[name]
        if name == "wind_direction":
            p = np.mod(np.arctan2(pred[..., 7], pred[..., 8]) * 180 / np.pi, 360)
            y = np.mod(truth[..., j] * float(s.scale_[0]) + float(s.mean_[0]), 360)
            err = (p - y + 180) % 360 - 180
            pr, yr = np.deg2rad(p.reshape(-1)), np.deg2rad(y.reshape(-1))
            pc, yc = np.angle(np.mean(np.exp(1j * pr))), np.angle(np.mean(np.exp(1j * yr)))
            ps, ys = np.sin(pr - pc), np.sin(yr - yc)
            corr = float(np.mean(ps * ys) / np.sqrt(np.mean(ps * ps) * np.mean(ys * ys)))
            r2 = None
        else:
            k = LINEAR.index(j)
            p = pred[..., k] * float(s.scale_[0]) + float(s.mean_[0])
            y = truth[..., j] * float(s.scale_[0]) + float(s.mean_[0])
            err = p - y
            corr = float(np.corrcoef(p.reshape(-1), y.reshape(-1))[0, 1])
            r2 = float(1.0 - np.mean(err ** 2) / np.var(y))
        results[name] = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "r2": r2, "correlation": corr}
    return results

def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(DATA / "feature_scaler.pkl", "rb") as f: b = pickle.load(f)
    Xtr, Ytr = np.load(DATA / "X_train.npy", mmap_mode="r"), np.load(DATA / "Y_train.npy", mmap_mode="r")
    Xv, Yv = np.load(DATA / "X_val.npy", mmap_mode="r"), np.load(DATA / "Y_val.npy", mmap_mode="r")
    Xt, Yt = np.load(DATA / "X_test.npy", mmap_mode="r"), np.load(DATA / "Y_test.npy", mmap_mode="r")
    model_path = ROOT / "results/checkpoints" / os.environ.get("PIGT_RIDGE_CHECKPOINT", "ridge_baseline.pkl")
    sample_path = ROOT / "results/diagnostics" / os.environ.get("PIGT_RIDGE_SAMPLE_INDICES", "ridge_training_rows.npy")
    if model_path.exists():
        if not sample_path.exists():
            raise FileNotFoundError(f"Missing sample-index record for {model_path}: {sample_path}")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        sample = np.load(sample_path)
    else:
        total = len(Xtr) * Xtr.shape[2]
        sample = rng.choice(total, size=min(MAX_ROWS, total), replace=False)
        days, nodes = sample // Xtr.shape[2], sample % Xtr.shape[2]
        xb = np.stack([Xtr[d, :, n, :] for d, n in zip(days, nodes)])
        xb = circular_x(xb, b["features"]).reshape(len(sample), -1)
        yb = np.stack([Ytr[d, n] for d, n in zip(days, nodes)])
        angle = np.deg2rad(yb[:, 6] * float(b["targets"]["wind_direction"].scale_[0]) + float(b["targets"]["wind_direction"].mean_[0]))
        y_fit = np.column_stack([yb[:, LINEAR], np.sin(angle), np.cos(angle)])
        model = Ridge(alpha=1.0)
        model.fit(xb, y_fit)
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        np.save(sample_path, sample)

    def predict(X):
        pred = np.empty((len(X), X.shape[2], 9), dtype=np.float32)
        for i in range(len(X)):
            f = circular_x(np.array(X[i], copy=True), b["features"]).transpose(1, 0, 2).reshape(X.shape[2], -1)
            pred[i] = model.predict(f)
        return pred
    pv, pt = predict(Xv), predict(Xt)
    val_daily = np.asarray([[metrics(pv[i:i+1], Yv[i:i+1], b["targets"])[name]["mae"] for name in NAMES] for i in range(len(pv))], dtype=np.float32)
    test_daily = np.asarray([[metrics(pt[i:i+1], Yt[i:i+1], b["targets"])[name]["mae"] for name in NAMES] for i in range(len(pt))], dtype=np.float32)
    np.save(OUT / "ridge_val_daily_mae.npy", val_daily)
    np.save(OUT / "ridge_test_daily_mae.npy", test_daily)
    report = {"model": "Ridge(alpha=1)", "model_artifact": str(model_path.relative_to(ROOT)), "training_sample_indices": str(sample_path.relative_to(ROOT)), "seed": SEED, "training_rows": len(sample), "validation": metrics(pv, Yv, b["targets"]), "test": metrics(pt, Yt, b["targets"]), "selection": "fixed alpha; test is reporting only"}
    np.savez_compressed(OUT / "ridge_test_predictions.npz", val_predictions=pv, val_truth=np.asarray(Yv), predictions=pt, truth=np.asarray(Yt))
    with open(OUT / "ridge_metrics.json", "w", encoding="utf-8") as f: json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
