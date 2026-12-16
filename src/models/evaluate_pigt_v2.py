"""Evaluate a PIGTv2 checkpoint on validation or test data."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from pigt_v2 import PIGTv2, build_edge_geometry
from train_improved_pigt import NAMES, make_persistence, prepare_x

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "final"
GRAPH = ROOT / "data" / "graph" / "graph.pt"
CHECKPOINT = ROOT / "results" / "checkpoints" / os.environ.get("PIGT_V2_CHECKPOINT", "pigt_v2_best.pt")
SPLIT = os.environ.get("PIGT_EVAL_SPLIT", "test")
OUT = ROOT / "results" / "evaluation" / f"{CHECKPOINT.stem}_{SPLIT}_metrics.json"
UNITS = ["degrees_C", "1e-3", "m s-1", "m s-1", "m", "m s-1", "degrees", "hPa"]


def predict_normalized(model, ckpt, X, bundle):
    device = next(model.parameters()).device
    graph = torch.load(GRAPH, map_location=device, weights_only=True)
    edge_index = graph["edge_index"].to(device)
    node_lat = np.load(DATA / "node_lat.npy")
    node_lon = np.load(DATA / "node_lon.npy")
    bathy_z = np.array(X[0, 0, :, 8], dtype=np.float32)
    edge_attr, grad_weights = build_edge_geometry(node_lat, node_lon, bathy_z, edge_index)
    edge_attr = edge_attr.to(device)
    grad_weights = grad_weights.to(device)

    mean, std = ckpt["linear_target_mean"], ckpt["linear_target_std"]
    pred = np.empty((len(X), X.shape[2], 8), np.float32)

    with torch.inference_mode():
        for i in range(len(X)):
            xb = torch.from_numpy(np.array(X[i : i + 1], copy=True)).to(device)
            linear, direction = model(
                prepare_x(xb, bundle["features"]),
                edge_index,
                edge_attr,
                grad_weights,
                make_persistence(xb, bundle["features"], mean, std),
            )
            linear = linear[0].cpu().numpy()
            direction = direction[0].cpu().numpy()
            for k, j in enumerate([0, 1, 2, 3, 4, 5, 7]):
                physical = linear[:, k] * float(std[k]) + float(mean[k])
                s = bundle["targets"][NAMES[j]]
                pred[i, :, j] = (physical - float(s.mean_[0])) / float(s.scale_[0])
            degrees = np.mod(np.rad2deg(np.arctan2(direction[:, 0], direction[:, 1])), 360.0)
            s = bundle["targets"]["wind_direction"]
            pred[i, :, 6] = (degrees - float(s.mean_[0])) / float(s.scale_[0])

    return pred


def forecast_metrics(pred, Y, bundle):
    metrics = {}
    for j, name in enumerate(NAMES):
        s = bundle["targets"][name]
        p = pred[..., j] * float(s.scale_[0]) + float(s.mean_[0])
        y = Y[..., j] * float(s.scale_[0]) + float(s.mean_[0])
        if name == "wind_direction":
            p, y = p % 360.0, y % 360.0
            err = (p - y + 180.0) % 360.0 - 180.0
            pr, yr = np.deg2rad(p.reshape(-1)), np.deg2rad(y.reshape(-1))
            pc, yc = np.angle(np.mean(np.exp(1j * pr))), np.angle(np.mean(np.exp(1j * yr)))
            a, b = np.sin(pr - pc), np.sin(yr - yc)
            corr = float(np.mean(a * b) / np.sqrt(np.mean(a * a) * np.mean(b * b)))
            r2 = None
        else:
            err = p - y
            corr = float(np.corrcoef(p.reshape(-1), y.reshape(-1))[0, 1])
            r2 = float(1.0 - np.mean(err ** 2) / np.var(y))
        metrics[name] = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": r2,
            "correlation": corr,
            "units": UNITS[j],
        }

    return metrics


def main() -> None:
    if SPLIT not in {"val", "test"}:
        raise ValueError("PIGT_EVAL_SPLIT must be 'val' or 'test'")
    device = torch.device("cpu")
    with open(DATA / "feature_scaler.pkl", "rb") as f:
        bundle = pickle.load(f)
    X = np.load(DATA / f"X_{SPLIT}.npy", mmap_mode="r")
    Y = np.load(DATA / f"Y_{SPLIT}.npy", mmap_mode="r")

    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    exp = ckpt.get("experiment_config", {})
    model = PIGTv2(
        hidden=int(exp.get("hidden", 32)),
        transformer_layers=int(exp.get("transformer_layers", 1)),
        use_graph=bool(exp.get("use_graph", True)),
        use_gradients=bool(exp.get("use_gradients", True)),
        use_skip=bool(exp.get("use_skip", True)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pred = predict_normalized(model, ckpt, X, bundle)

    metrics = forecast_metrics(pred, Y, bundle)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": SPLIT,
                "checkpoint": str(CHECKPOINT.resolve().relative_to(ROOT)),
                "epoch": ckpt["epoch"],
                "n_samples": len(X),
                "per_target_metrics": metrics,
            },
            f,
            indent=2,
        )
    if os.environ.get("PIGT_METRICS_ONLY") == "1":
        print(f"Saved {OUT}")
        return
    np.savez_compressed(
        ROOT / "results/diagnostics" / f"{CHECKPOINT.stem}_{SPLIT}_predictions.npz",
        predictions=pred,
        truth=np.asarray(Y),
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
