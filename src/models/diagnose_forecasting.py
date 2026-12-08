"""Evaluate persistence, seven-day mean, and a saved PIGT checkpoint.

All metrics are computed on the existing untouched test split in physical
units. The script writes reproducible summaries and arrays for map/plot work.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from pigt_model import PIGTModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "final"
GRAPH = ROOT / "data" / "graph" / "graph.pt"
CHECKPOINT = ROOT / "results" / "checkpoints" / os.environ.get(
    "PIGT_DIAG_CHECKPOINT", "pigt_8target_rapid5.pt"
)
SPLIT = os.environ.get("PIGT_DIAG_SPLIT", "test")
if SPLIT not in {"val", "test"}:
    raise ValueError("PIGT_DIAG_SPLIT must be 'val' or 'test'")
OUT = ROOT / "results" / "diagnostics" / ("validation" if SPLIT == "val" else "")
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
UNITS = ["degrees_C", "1e-3", "m s-1", "m s-1", "m", "m s-1", "degrees", "hPa"]
PLAUSIBLE = {"sst": (-5, 45), "salinity": (0, 50), "u_current": (-5, 5), "v_current": (-5, 5), "swh": (0, 30), "wind_speed": (0, 100), "wind_direction": (0, 360), "pressure": (800, 1100)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def as_physical(a: np.ndarray, scaler, circular=False) -> np.ndarray:
    if circular:
        return np.mod(a * float(scaler.scale_[0]) + float(scaler.mean_[0]), 360.0)
    return a * float(scaler.scale_[0]) + float(scaler.mean_[0])


def metrics(pred: np.ndarray, truth: np.ndarray, scalers) -> tuple[dict, np.ndarray]:
    """Return per-target metrics and node-mean absolute errors."""
    result, spatial = {}, np.zeros((truth.shape[1], truth.shape[2]), dtype=np.float64)
    for j, name in enumerate(NAMES):
        circ = name == "wind_direction"
        p = as_physical(pred[..., j], scalers[name], circ)
        y = as_physical(truth[..., j], scalers[name], circ)
        e = (p - y + 180.0) % 360.0 - 180.0 if circ else p - y
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e * e)))
        if circ:
            pr, yr = np.deg2rad(p.reshape(-1)), np.deg2rad(y.reshape(-1))
            pc = np.angle(np.mean(np.exp(1j * pr)))
            yc = np.angle(np.mean(np.exp(1j * yr)))
            ps, ys = np.sin(pr - pc), np.sin(yr - yc)
            corr = float(np.mean(ps * ys) / np.sqrt(np.mean(ps * ps) * np.mean(ys * ys)))
        else:
            corr = float(np.corrcoef(p.reshape(-1), y.reshape(-1))[0, 1])
        var = float(np.var(y))
        r2 = None if circ or var == 0 else float(1.0 - np.mean(e * e) / var)
        result[name] = {"mae": mae, "rmse": rmse, "r2": r2, "correlation": corr, "units": UNITS[j]}
        spatial[:, j] = np.mean(np.abs(e), axis=(0,))
    return result, spatial


def main() -> None:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(DATA / "feature_scaler.pkl", "rb") as f:
        bundle = pickle.load(f)
    scalers = bundle["targets"]
    x = np.load(DATA / f"X_{SPLIT}.npy", mmap_mode="r")
    y = np.load(DATA / f"Y_{SPLIT}.npy", mmap_mode="r")
    n, nodes, channels = y.shape

    # Feature and target standardization is shared for these seven fields.
    # Wind direction is evaluated with wrapped degree error.
    persistence = np.asarray(x[:, -1, :, :8], dtype=np.float32)
    seven_day_mean = np.asarray(x[:, :, :, :8].mean(axis=1), dtype=np.float32)
    y_train = np.load(DATA / "Y_train.npy", mmap_mode="r")
    train_climatology = np.empty((nodes, channels), dtype=np.float32)
    for j, name in enumerate(NAMES):
        if name == "wind_direction":
            scaler = scalers[name]
            degrees = y_train[..., j] * float(scaler.scale_[0]) + float(scaler.mean_[0])
            radians = np.deg2rad(degrees)
            angle = np.mod(np.rad2deg(np.arctan2(np.mean(np.sin(radians), axis=0), np.mean(np.cos(radians), axis=0))), 360)
            train_climatology[:, j] = (angle - float(scaler.mean_[0])) / float(scaler.scale_[0])
        else:
            train_climatology[:, j] = np.mean(y_train[..., j], axis=0, dtype=np.float64)
    training_mean = np.broadcast_to(train_climatology[None, ...], (n, nodes, channels))

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if os.environ.get("PIGT_DIAG_REUSE_PREDICTIONS", "0") == "1" and (OUT / f"{SPLIT}_predictions.npz").exists():
        pred = np.load(OUT / f"{SPLIT}_predictions.npz")["pigt"]
    else:
        graph = torch.load(GRAPH, map_location="cpu", weights_only=True)
        if graph["num_nodes"] != nodes:
            raise ValueError(f"Graph has {graph['num_nodes']} nodes, arrays have {nodes}")
        model = PIGTModel(in_features=13, hidden_dim=64, num_heads=4, num_transformer_layers=2, dropout=0.1).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        edge_index = graph["edge_index"].to(DEVICE)
        pred = np.empty((n, nodes, channels), dtype=np.float32)
        for i in range(n):
            xb = torch.from_numpy(np.array(x[i:i + 1], copy=True)).to(DEVICE)
            with torch.inference_mode():
                pred[i] = model(xb, edge_index)[0].cpu().numpy()
            print(f"\rCheckpoint inference {i + 1}/{n}", end="")
        print()

    report = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_training_samples": checkpoint.get("config", {}).get("training_samples"),
        "split": SPLIT,
        "samples": n,
        "targets": {},
        "diagnostic_note": "Checkpoint was trained on only the subset recorded above; its metrics are preliminary, not a full-data baseline.",
    }
    arrays = {"pigt": pred, "persistence": persistence, "seven_day_mean": seven_day_mean, "training_climatology": training_mean}
    for label, forecast in arrays.items():
        per_target, spatial = metrics(forecast, y, scalers)
        report["targets"][label] = per_target
        plausibility = {}
        for j, name in enumerate(NAMES):
            values = as_physical(forecast[..., j], scalers[name], name == "wind_direction")
            lo, hi = PLAUSIBLE[name]
            plausibility[name] = {"fraction_outside_broad_physical_bounds": float(np.mean((values < lo) | (values > hi))), "prediction_min": float(np.min(values)), "prediction_max": float(np.max(values))}
        report.setdefault("physical_plausibility", {})[label] = plausibility
        np.savez_compressed(OUT / f"{label}_errors.npz", node_mae=spatial)
        daily = np.zeros((n, channels), dtype=np.float32)
        for t in range(n):
            one, _ = metrics(forecast[t:t + 1], y[t:t + 1], scalers)
            daily[t] = [one[name]["mae"] for name in NAMES]
        np.save(OUT / f"{label}_daily_mae.npy", daily)
    # Save predictions in normalized units together with truth for plotting.
    np.savez_compressed(OUT / f"{SPLIT}_predictions.npz", **arrays, truth=np.asarray(y))
    with open(OUT / f"{SPLIT}_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
    print(f"Saved diagnostics to {OUT}")


if __name__ == "__main__":
    main()
