"""Create comparison, actual-vs-predicted, and spatial-error figures."""
import json, pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "diagnostics"
NAMES = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed", "wind_direction", "pressure"]
UNITS = ["°C", "1e-3", "m/s", "m/s", "m", "m/s", "degrees", "hPa"]

def physical(z, s, circular=False):
    a = z * float(s.scale_[0]) + float(s.mean_[0])
    return np.mod(a, 360) if circular else a

def main():
    with open(ROOT / "data/final/feature_scaler.pkl", "rb") as f: scalers = pickle.load(f)["targets"]
    lat = np.load(ROOT / "data/final/node_lat.npy")
    lon = np.load(ROOT / "data/final/node_lon.npy")
    arrays = np.load(OUT / "test_predictions.npz")
    comparison = json.load(open(OUT / "test_comparison.json", encoding="utf-8"))
    model_names = ["training_climatology", "persistence", "seven_day_mean", "ridge", "pigt"]
    metrics = comparison["targets"]
    ridge = json.load(open(OUT / "ridge_metrics.json", encoding="utf-8"))["test"]
    metric_values = {**metrics, "ridge": ridge}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(NAMES)); width = 0.25
    for idx, model in enumerate(model_names):
        axes[0].bar(x + (idx - 1.5) * width, [metric_values[model][n]["mae"] for n in NAMES], width, label=model)
        axes[1].bar(x + (idx - 1.5) * width, [metric_values[model][n]["rmse"] for n in NAMES], width, label=model)
    for ax, title in zip(axes, ["Test MAE", "Test RMSE"]):
        ax.set_xticks(x, NAMES, rotation=35, ha="right")
        ax.set_title(title); ax.grid(axis="y", alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "baseline_comparison.png", dpi=160); plt.close(fig)

    truth = arrays["truth"]
    pigt = arrays["pigt"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    rng = np.random.default_rng(42)
    ids = rng.choice(truth.shape[0] * truth.shape[1], min(12000, truth.shape[0] * truth.shape[1]), replace=False)
    for j, ax in enumerate(axes.flat):
        circ = j == 6
        t = physical(truth[..., j], scalers[NAMES[j]], circ).reshape(-1)[ids]
        p = physical(pigt[..., j], scalers[NAMES[j]], circ).reshape(-1)[ids]
        ax.scatter(t, p, s=2, alpha=.2, rasterized=True)
        lo, hi = np.nanpercentile(np.concatenate([t, p]), [1, 99])
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(NAMES[j]); ax.set_xlabel("Observed"); ax.set_ylabel("PIGT")
    fig.tight_layout(); fig.savefig(OUT / "pigt_actual_vs_predicted.png", dpi=160); plt.close(fig)

    ridge = np.load(OUT / "ridge_test_predictions.npz")["predictions"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for j, ax in enumerate(axes.flat):
        circ = j == 6
        t = physical(truth[..., j], scalers[NAMES[j]], circ).reshape(-1)[ids]
        if circ:
            p = np.mod(np.rad2deg(np.arctan2(ridge[..., 7], ridge[..., 8])), 360).reshape(-1)[ids]
        else:
            k = [0, 1, 2, 3, 4, 5, 7].index(j)
            p = physical(ridge[..., k], scalers[NAMES[j]]).reshape(-1)[ids]
        ax.scatter(t, p, s=2, alpha=.2, rasterized=True)
        lo, hi = np.nanpercentile(np.concatenate([t, p]), [1, 99])
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(NAMES[j]); ax.set_xlabel("Observed"); ax.set_ylabel("Ridge")
    fig.tight_layout(); fig.savefig(OUT / "ridge_actual_vs_predicted.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for j, ax in enumerate(axes.flat):
        e = np.load(OUT / "pigt_errors.npz")["node_mae"][:, j]
        sc = ax.scatter(lon, lat, c=e, s=4, cmap="magma", rasterized=True)
        ax.set_title(f"{NAMES[j]} MAE ({UNITS[j]})"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        fig.colorbar(sc, ax=ax, shrink=.75)
    fig.savefig(OUT / "pigt_spatial_error.png", dpi=160); plt.close(fig)

    ridge_spatial_targets = [0, 4, 5, 7]
    ridge_full = np.load(OUT / "ridge_test_predictions.npz")["predictions"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for col, j in enumerate(ridge_spatial_targets):
        circ = j == 6
        if circ:
            rp = np.mod(np.rad2deg(np.arctan2(ridge_full[..., 7], ridge_full[..., 8])), 360)
        else:
            k = [0, 1, 2, 3, 4, 5, 7].index(j)
            rp = physical(ridge_full[..., k], scalers[NAMES[j]])
        truth_phys = physical(truth[..., j], scalers[NAMES[j]], circ)
        re = rp - truth_phys
        if circ: re = (re + 180) % 360 - 180
        errors = [np.load(OUT / "pigt_errors.npz")["node_mae"][:, j], np.mean(np.abs(re), axis=0)]
        vmax = max(float(np.percentile(errors[0], 98)), float(np.percentile(errors[1], 98)))
        for row, (label, error) in enumerate(zip(["PIGT", "Ridge"], errors)):
            sc = axes[row, col].scatter(lon, lat, c=error, s=5, cmap="magma", vmin=0, vmax=vmax, rasterized=True)
            axes[row, col].set_title(f"{label} {NAMES[j]} MAE"); axes[row, col].set_xlabel("Longitude"); axes[row, col].set_ylabel("Latitude")
            fig.colorbar(sc, ax=axes[row, col], shrink=.75)
    fig.savefig(OUT / "spatial_error_model_comparison.png", dpi=160); plt.close(fig)

    # Show one held-out date as node maps in physical units.
    fields = [(0, "sst", "°C"), (4, "swh", "m"), (5, "wind_speed", "m/s")]
    sample = truth.shape[0] - 1
    fig, axes = plt.subplots(len(fields), 3, figsize=(15, 12), constrained_layout=True)
    for row, (j, name, unit) in enumerate(fields):
        common = []
        for model in ["truth", "persistence", "pigt"]:
            z = arrays[model][sample, :, j]
            common.append(physical(z, scalers[name]))
        lo, hi = np.percentile(common[0], [2, 98])
        for col, (model, values) in enumerate(zip(["truth", "persistence", "pigt"], common)):
            sc = axes[row, col].scatter(lon, lat, c=values, s=5, cmap="turbo", vmin=lo, vmax=hi, rasterized=True)
            axes[row, col].set_title(f"{name}: {model}"); axes[row, col].set_xlabel("Longitude"); axes[row, col].set_ylabel("Latitude")
            fig.colorbar(sc, ax=axes[row, col], label=unit, shrink=.75)
    fig.suptitle("Held-out final test date: observed and forecast fields")
    fig.savefig(OUT / "bay_of_bengal_prediction_maps.png", dpi=160); plt.close(fig)

    daily_names = ["training_climatology", "persistence", "seven_day_mean", "ridge", "pigt"]
    daily = {name: (np.load(OUT / "ridge_test_daily_mae.npy") if name == "ridge" else np.load(OUT / f"{name}_daily_mae.npy")) for name in daily_names}
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True)
    for j, ax in enumerate(axes.flat):
        for model in daily_names:
            ax.plot(daily[model][:, j], label=model, linewidth=1)
        ax.set_title(NAMES[j]); ax.set_ylabel(f"Daily MAE ({UNITS[j]})"); ax.grid(alpha=.25)
    axes.flat[0].legend()
    for ax in axes[-1, :]: ax.set_xlabel("Test day index")
    fig.tight_layout(); fig.savefig(OUT / "temporal_error_distribution.png", dpi=160); plt.close(fig)

    history_paths = list((ROOT / "results/training").glob("*_history.json"))
    history_path = max(history_paths, key=lambda p: p.stat().st_mtime) if history_paths else None
    if history_path is not None:
        hist = json.load(open(history_path, encoding="utf-8"))["history"]
        fig, ax = plt.subplots(figsize=(7, 4))
        if hist and "train" in hist[0]:
            train_loss = [r["train"]["loss"] for r in hist]
            val_loss = [r["validation"]["loss"] for r in hist]
        else:
            train_loss = [r["train_loss"] for r in hist]
            val_loss = [r["val_loss"] for r in hist]
        ax.plot([r["epoch"] for r in hist], train_loss, label="train")
        ax.plot([r["epoch"] for r in hist], val_loss, label="validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Standardized objective"); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(OUT / "improved_smoke_loss_curve.png", dpi=160); plt.close(fig)

if __name__ == "__main__": main()
