"""
Dashboard Data Exporter  (Person 3 — Step 8 helper)
===================================================
Aggregates pipeline outputs (predictions, features, classification,
recommendations, model metrics, training history) into a single
self-contained JSON file for the dashboard.

Run:
    python3 src/dashboard_export.py          # real data (default when available)
    python3 src/dashboard_export.py --demo   # synthetic fallback

Output:  dashboard/dashboard_data.json
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "final"
FEATURE_DIR = ROOT / "data" / "features"
CLASS_DIR = ROOT / "data" / "classification"
REC_DIR = ROOT / "data" / "recommendations"
EVAL_DIR = ROOT / "results" / "evaluation"
DIAG_DIR = ROOT / "results" / "diagnostics"
TRAIN_DIR = ROOT / "results" / "training"
DASHBOARD_DIR = ROOT / "dashboard"
DASHBOARD_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["CALM", "MODERATE", "ROUGH_SEAS", "HEAT_STRESS", "STORM"]
TIER_NAMES = ["GREEN", "AMBER", "RED", "BLACK"]
TIER_COLOURS = ["#22c55e", "#f59e0b", "#ef4444", "#111827"]

TARGET_ORDER = [
    "sst", "salinity", "u_current", "v_current",
    "swh", "wind_speed", "wind_direction", "pressure",
]
TARGET_UNITS = {
    "sst": "°C", "salinity": "PSU", "u_current": "m/s",
    "v_current": "m/s", "swh": "m", "wind_speed": "m/s",
    "wind_direction": "°", "pressure": "hPa",
}

BOB_LAT = [10, 20]
BOB_LON = [80, 90]

RAPID5_METRICS = {
    "sst": {"mae": 0.6963, "rmse": 0.8564, "r2": -0.006, "units": "°C"},
    "salinity": {"mae": 0.5031, "rmse": 0.7229, "r2": 0.8778, "units": "PSU"},
    "u_current": {"mae": 0.1181, "rmse": 0.1553, "r2": 0.6845, "units": "m/s"},
    "v_current": {"mae": 0.1254, "rmse": 0.1710, "r2": 0.7211, "units": "m/s"},
    "swh": {"mae": 0.3431, "rmse": 0.4814, "r2": 0.2783, "units": "m"},
    "wind_speed": {"mae": 1.7475, "rmse": 2.2543, "r2": 0.2198, "units": "m/s"},
    "wind_direction": {"circular_mae": 51.33, "circular_rmse": 70.67, "units": "°"},
    "pressure": {"mae": 2.0358, "rmse": 2.8810, "r2": 0.0860, "units": "hPa"},
}


def _node_coord_grid(n_nodes: int = 12204) -> tuple[list, list]:
    lat_p = DATA_DIR / "node_lat.npy"
    lon_p = DATA_DIR / "node_lon.npy"
    if lat_p.exists() and lon_p.exists():
        return np.load(lat_p).astype(float).tolist(), np.load(lon_p).astype(float).tolist()

    lats = np.linspace(BOB_LAT[0], BOB_LAT[1], 121)
    lons = np.linspace(BOB_LON[0], BOB_LON[1], 121)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    all_lats = lat_grid.ravel()
    all_lons = lon_grid.ravel()
    ocean_mask = ~(
        ((all_lats > 17) & (all_lons < 83))
        | ((all_lats > 18) & (all_lons < 85))
    )
    idx = np.where(ocean_mask)[0][:n_nodes]
    return all_lats[idx].tolist(), all_lons[idx].tolist()


def make_demo_predictions(n_samples: int = 30) -> list[dict]:
    rng = np.random.default_rng(42)
    phys_mean = np.array([28.5, 34.0, 0.05, 0.05, 1.2, 5.0, 180.0, 1010.0])
    phys_std = np.array([1.5, 0.8, 0.25, 0.25, 0.7, 2.5, 90.0, 5.0])
    start = date(2024, 9, 5)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n_samples)]
    samples = []
    for s in range(n_samples):
        pred = phys_mean + phys_std * rng.standard_normal(8) * 0.3
        obs = pred + rng.standard_normal(8) * np.array([0.70, 0.50, 0.12, 0.13, 0.34, 1.75, 51.0, 2.04])
        per_var = {}
        for i, name in enumerate(TARGET_ORDER):
            per_var[name] = {
                "predicted": round(float(pred[i]), 3),
                "observed": round(float(obs[i]), 3),
                "error": round(float(abs(pred[i] - obs[i])), 3),
                "units": TARGET_UNITS[name],
            }
        samples.append({"date": dates[s], "variables": per_var})
    return samples


def build_real_predictions(predictions: np.ndarray, targets: np.ndarray) -> list[dict]:
    n_samples = predictions.shape[0]
    start = date(2024, 9, 5)
    samples = []
    for s in range(n_samples):
        d_str = (start + timedelta(days=s)).isoformat()
        per_var = {}
        for j, name in enumerate(TARGET_ORDER):
            p = predictions[s, :, j]
            y = targets[s, :, j]
            if name == "wind_direction":
                p_rad, y_rad = np.deg2rad(p), np.deg2rad(y)
                p_mean = float(np.mod(np.rad2deg(np.arctan2(np.mean(np.sin(p_rad)), np.mean(np.cos(p_rad)))), 360.0))
                y_mean = float(np.mod(np.rad2deg(np.arctan2(np.mean(np.sin(y_rad)), np.mean(np.cos(y_rad)))), 360.0))
                err = float(np.mean(np.abs(((p - y + 180.0) % 360.0) - 180.0)))
            else:
                p_mean = float(np.mean(p))
                y_mean = float(np.mean(y))
                err = float(np.mean(np.abs(p - y)))
            per_var[name] = {
                "predicted": round(p_mean, 3),
                "observed": round(y_mean, 3),
                "error": round(err, 3),
                "units": TARGET_UNITS[name],
            }
        samples.append({"date": d_str, "variables": per_var})
    return samples


def load_metrics_and_history(primary_model_name: str, eval_path: Path | None, history_path: Path | None) -> tuple[dict, list[dict], dict]:
    primary_metrics = {}
    if eval_path is not None and eval_path.exists():
        raw = json.load(open(eval_path, encoding="utf-8"))["per_target_metrics"]
        for name in TARGET_ORDER:
            m = raw[name]
            if name == "wind_direction":
                primary_metrics[name] = {
                    "circular_mae": round(float(m["mae"]), 4),
                    "circular_rmse": round(float(m["rmse"]), 4),
                    "correlation": round(float(m["correlation"]), 4),
                    "units": TARGET_UNITS[name],
                }
            else:
                primary_metrics[name] = {
                    "mae": round(float(m["mae"]), 4),
                    "rmse": round(float(m["rmse"]), 4),
                    "r2": round(float(m["r2"]), 4) if m.get("r2") is not None else None,
                    "correlation": round(float(m["correlation"]), 4),
                    "units": TARGET_UNITS[name],
                }
    else:
        primary_metrics = RAPID5_METRICS

    model_comparison = []
    comp_path = DIAG_DIR / "consolidated_ablation_comparison.json"
    if comp_path.exists():
        comp = json.load(open(comp_path, encoding="utf-8"))["models"]
        for mname, splits in comp.items():
            for target in TARGET_ORDER:
                tm = splits["test"][target]
                model_comparison.append(
                    {
                        "model": mname,
                        "target": target,
                        "mae": round(float(tm["mae"]), 4),
                        "rmse": round(float(tm["rmse"]), 4),
                        "r2": round(float(tm["r2"]), 4) if tm.get("r2") is not None else None,
                        "correlation": round(float(tm["correlation"]), 4) if tm.get("correlation") is not None else None,
                        "units": TARGET_UNITS[target],
                    }
                )

    training_history = {"label": primary_model_name, "epochs": [], "train_loss": [], "val_loss": [], "best_epoch": None}
    if history_path is not None and history_path.exists():
        hist = json.load(open(history_path, encoding="utf-8")).get("history", [])
        training_history["epochs"] = [r["epoch"] for r in hist]
        training_history["train_loss"] = [round(float(r["train"].get("std_loss", r["train"]["loss"])), 6) for r in hist]
        training_history["val_loss"] = [round(float(r["validation"].get("std_loss", r["validation"]["loss"])), 6) for r in hist]
        if training_history["val_loss"]:
            best_idx = int(np.argmin(training_history["val_loss"]))
            training_history["best_epoch"] = training_history["epochs"][best_idx]

    return primary_metrics, model_comparison, training_history


def export(
    demo: bool = False,
    model_label: str = "PIGT",
    eval_path: Path | None = None,
    history_path: Path | None = None,
) -> None:
    print("=" * 60)
    print("Dashboard Data Exporter")
    print("=" * 60)

    node_lats, node_lons = _node_coord_grid()
    print(f"Loaded {len(node_lats)} node coordinates")

    feat_meta = {}
    feat_meta_path = FEATURE_DIR / "feature_meta.json"
    if feat_meta_path.exists():
        feat_meta = json.load(open(feat_meta_path, encoding="utf-8"))

    clf_report = {}
    clf_report_path = CLASS_DIR / "classification_report.json"
    if clf_report_path.exists():
        clf_report = json.load(open(clf_report_path, encoding="utf-8"))

    rec_summary: list = []
    rec_path = REC_DIR / "recommendations.json"
    if rec_path.exists():
        rec_summary = json.load(open(rec_path, encoding="utf-8")).get("per_sample", [])

    phys_summary_path = FEATURE_DIR / "physical_summary.npz"
    features_path = FEATURE_DIR / "features.npy"
    use_real = (not demo) and phys_summary_path.exists() and features_path.exists()

    if use_real:
        phys_npz = np.load(phys_summary_path)
        predictions_samples = build_real_predictions(phys_npz["predictions"], phys_npz["targets"])
    else:
        demo = True
        predictions_samples = make_demo_predictions(n_samples=30)

    max_map_samples = len(predictions_samples)
    features = np.load(features_path, mmap_mode="r") if features_path.exists() else None
    feat_names = feat_meta.get("feature_names", [])

    # Indices for map layers inside features.npy
    f_idx = {name: i for i, name in enumerate(feat_names)}

    class_dist_samples: list = []
    labels_path = CLASS_DIR / "classification_labels.npy"
    proba_path = CLASS_DIR / "classification_proba.npy"
    if labels_path.exists():
        labels = np.load(labels_path, mmap_mode="r")
        proba = np.load(proba_path, mmap_mode="r")
        stride = 5
        for s in range(min(labels.shape[0], max_map_samples)):
            entry = {
                "sample_index": s,
                "node_labels": labels[s, ::stride].tolist(),
                "node_proba": np.round(proba[s, ::stride, :], 3).tolist(),
            }
            if features is not None and s < features.shape[0]:
                if "storm_index" in f_idx:
                    entry["storm_index"] = np.round(features[s, ::stride, f_idx["storm_index"]], 3).tolist()
                if "sst_spatial_anomaly" in f_idx:
                    entry["sst_anomaly"] = np.round(features[s, ::stride, f_idx["sst_spatial_anomaly"]], 3).tolist()
                if "swh_pred" in f_idx:
                    entry["swh"] = np.round(features[s, ::stride, f_idx["swh_pred"]], 3).tolist()
                if "wind_speed_pred" in f_idx:
                    entry["wind_speed"] = np.round(features[s, ::stride, f_idx["wind_speed_pred"]], 3).tolist()
            class_dist_samples.append(entry)

    feature_time_series: list = []
    if features is not None:
        for s in range(features.shape[0]):
            feature_time_series.append(
                {
                    "sample_index": s,
                    "spatial_mean": {
                        name: round(float(features[s, :, i].mean()), 4)
                        for i, name in enumerate(feat_names)
                    },
                }
            )

    primary_metrics, model_comparison, training_history = load_metrics_and_history(
        model_label, eval_path, history_path
    )

    # Default eval summary metric for Overview KPI
    sst_r2 = primary_metrics.get("sst", {}).get("r2")
    payload = {
        "meta": {
            "project": "PIGT — Bay of Bengal Ocean Forecasting",
            "region": {"lat": BOB_LAT, "lon": BOB_LON},
            "n_nodes": len(node_lats),
            "target_order": TARGET_ORDER,
            "class_names": CLASS_NAMES,
            "tier_names": TIER_NAMES,
            "tier_colours": TIER_COLOURS,
            "is_demo": demo,
            "model_label": "RAPID5 PRELIMINARY" if demo else model_label,
            "sst_r2": sst_r2,
            "rapid5_note": (
                "RAPID5 metrics are PRELIMINARY (40/549 sequences, 5 epochs)."
                if demo
                else f"Evaluated on 118-day held-out test split ({model_label})."
            ),
        },
        "node_coords": {"lat": node_lats, "lon": node_lons},
        "rapid5_metrics": primary_metrics,
        "model_comparison": model_comparison,
        "training_history": training_history,
        "feature_meta": feat_meta,
        "feature_importance": clf_report.get("feature_importance", {}),
        "classification_report": clf_report,
        "recommendations_summary": rec_summary,
        "predictions_samples": predictions_samples,
        "class_dist_samples": class_dist_samples,
        "feature_time_series": feature_time_series,
    }

    out_path = DASHBOARD_DIR / "dashboard_data.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_kb = out_path.stat().st_size / 1024
    print(f"\nExported → {out_path}  ({size_kb:.1f} KB) [is_demo={demo}, samples={len(predictions_samples)}]")


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Force synthetic demo export")
    parser.add_argument("--model-label", default="Full PIGT", help="Model label shown in dashboard")
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=EVAL_DIR / "pigt_transformer_full_best_test_metrics.json",
    )
    parser.add_argument(
        "--history-json",
        type=Path,
        default=TRAIN_DIR / "pigt_transformer_full_history.json",
    )
    cfg = parser.parse_args(args)
    export(
        demo=cfg.demo,
        model_label=cfg.model_label,
        eval_path=cfg.eval_json,
        history_path=cfg.history_json,
    )


if __name__ == "__main__":
    main()
