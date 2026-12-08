"""Evaluate an improved PIGT checkpoint on validation or test data."""
from __future__ import annotations
import json, os, pickle
from pathlib import Path
import numpy as np
import torch
from improved_pigt import ImprovedPIGT
from train_improved_pigt import make_persistence, prepare_x

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/final"
GRAPH = ROOT / "data/graph/graph.pt"
CHECKPOINT = ROOT / "results/checkpoints" / os.environ.get("PIGT_IMPROVED_CHECKPOINT", "pigt_improved_best.pt")
SPLIT = os.environ.get("PIGT_EVAL_SPLIT", "test")
OUT = ROOT / "results/evaluation" / f"{CHECKPOINT.stem}_{SPLIT}_metrics.json"
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
UNITS = ["degrees_C", "1e-3", "m s-1", "m s-1", "m", "m s-1", "degrees", "hPa"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    with open(DATA / "feature_scaler.pkl", "rb") as f: bundle = pickle.load(f)
    X = np.load(DATA / f"X_{SPLIT}.npy", mmap_mode="r")
    Y = np.load(DATA / f"Y_{SPLIT}.npy", mmap_mode="r")
    ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    exp = ckpt.get("experiment_config", {})
    state_dict = ckpt["model_state_dict"]
    temporal_type = exp.get("temporal_type", "tcn" if "temporal_transformer.layers.0.self_attn.in_proj_weight" not in state_dict else "transformer")
    model = ImprovedPIGT(temporal_type=temporal_type, use_graph=exp.get("use_graph", True), use_temporal=exp.get("use_temporal", True)).to(DEVICE)
    model.load_state_dict(state_dict, strict=("temporal_transformer.layers.0.self_attn.in_proj_weight" in state_dict))
    graph = torch.load(GRAPH, map_location="cpu", weights_only=True)
    edge = graph["edge_index"].to(DEVICE)
    mean, std = ckpt["linear_target_mean"], ckpt["linear_target_std"]
    pred = np.empty((len(X), X.shape[2], 8), np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(len(X)):
            xb = torch.from_numpy(np.array(X[i:i+1], copy=True)).to(DEVICE)
            linear, direction = model(prepare_x(xb, bundle["features"]), edge,
                                      make_persistence(xb, bundle["features"], mean, std))
            linear = linear[0].cpu().numpy()
            direction = direction[0].cpu().numpy()
            for k, j in enumerate([0, 1, 2, 3, 4, 5, 7]):
                physical = linear[:, k] * float(std[k]) + float(mean[k])
                s = bundle["targets"][NAMES[j]]
                pred[i, :, j] = (physical - float(s.mean_[0])) / float(s.scale_[0])
            degrees = np.mod(np.rad2deg(np.arctan2(direction[:, 0], direction[:, 1])), 360.0)
            s = bundle["targets"]["wind_direction"]
            pred[i, :, 6] = (degrees - float(s.mean_[0])) / float(s.scale_[0])
            print(f"\rImproved PIGT {SPLIT}: {i+1}/{len(X)}", end="")
    print()
    metrics = {}
    for j, name in enumerate(NAMES):
        s = bundle["targets"][name]
        p = pred[..., j] * float(s.scale_[0]) + float(s.mean_[0])
        y = Y[..., j] * float(s.scale_[0]) + float(s.mean_[0])
        if name == "wind_direction":
            p, y = p % 360, y % 360
            err = (p - y + 180) % 360 - 180
            pr, yr = np.deg2rad(p.reshape(-1)), np.deg2rad(y.reshape(-1))
            pc, yc = np.angle(np.mean(np.exp(1j*pr))), np.angle(np.mean(np.exp(1j*yr)))
            a, b = np.sin(pr-pc), np.sin(yr-yc)
            corr = float(np.mean(a*b)/np.sqrt(np.mean(a*a)*np.mean(b*b)))
            r2 = None
        else:
            err = p-y
            corr = float(np.corrcoef(p.reshape(-1), y.reshape(-1))[0,1])
            r2 = float(1-np.mean(err**2)/np.var(y))
        metrics[name] = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))), "r2": r2, "correlation": corr, "units": UNITS[j]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"split": SPLIT, "checkpoint": str(CHECKPOINT.relative_to(ROOT)), "epoch": ckpt["epoch"], "n_samples": len(X), "per_target_metrics": metrics}, f, indent=2)
    np.savez_compressed(ROOT / "results/diagnostics" / f"{CHECKPOINT.stem}_{SPLIT}_predictions.npz", predictions=pred, truth=np.asarray(Y))
    print(json.dumps(metrics, indent=2)); print(f"Saved {OUT}")

if __name__ == "__main__": main()
