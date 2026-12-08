"""Reproducible inference with the selected Ridge baseline and saved scalers."""
import os, pickle
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/final"
MODEL = ROOT / "results/checkpoints/ridge_baseline.pkl"
SPLIT = os.environ.get("PIGT_EVAL_SPLIT", "test")
OUT = ROOT / "results/predictions"
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
LINEAR = [0, 1, 2, 3, 4, 5, 7]

def transform_input(x, feature_scalers):
    # Input [T,N,F] -> [N,T*14], replacing linear angle with sin/cos.
    angle_scaler = feature_scalers["wind_direction"]
    angle = np.deg2rad(x[..., 6] * float(angle_scaler.scale_[0]) + float(angle_scaler.mean_[0]))
    encoded = np.concatenate([x[..., :6], np.sin(angle)[..., None], np.cos(angle)[..., None], x[..., 7:]], axis=-1)
    return encoded.transpose(1, 0, 2).reshape(encoded.shape[1], -1)

def main():
    if SPLIT not in {"val", "test"}:
        raise ValueError("PIGT_EVAL_SPLIT must be val or test")
    with open(MODEL, "rb") as f: model = pickle.load(f)
    with open(DATA / "feature_scaler.pkl", "rb") as f: scalers = pickle.load(f)
    X = np.load(DATA / f"X_{SPLIT}.npy", mmap_mode="r")
    output = np.empty((len(X), X.shape[2], 8), dtype=np.float32)
    for i in range(len(X)):
        z = model.predict(transform_input(np.array(X[i], copy=True), scalers["features"]))
        output[i][:, LINEAR] = z[:, :7]
        degrees = np.mod(np.rad2deg(np.arctan2(z[:, 7], z[:, 8])), 360)
        angle_scaler = scalers["targets"]["wind_direction"]
        output[i, :, 6] = (degrees - float(angle_scaler.mean_[0])) / float(angle_scaler.scale_[0])
        print(f"\rRidge inference {SPLIT}: {i+1}/{len(X)}", end="")
    print()
    # Keep the model-native normalized output for compatibility; write an
    # additional physical-unit array for downstream users.
    physical = np.empty_like(output)
    for j, name in enumerate(NAMES):
        scaler = scalers["targets"][name]
        physical[..., j] = output[..., j] * float(scaler.scale_[0]) + float(scaler.mean_[0])
    physical[..., 6] %= 360.0
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"ridge_{SPLIT}_predictions_physical.npy", physical)
    np.save(OUT / f"ridge_{SPLIT}_predictions_normalized.npy", output)
    print(f"Saved predictions in target order {NAMES} to {OUT}")

if __name__ == "__main__": main()
