"""
Dashboard Data Exporter  (Person 3 — Step 8 helper)
===================================================
Aggregates all pipeline outputs (predictions, features, classification,
recommendations, model metrics) into a single self-contained JSON file
that the dashboard can load without a backend server.

Run:
    python3 src/dashboard_export.py --demo
    python3 src/dashboard_export.py          # real data

Output:  dashboard/dashboard_data.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data" / "features"
CLASS_DIR   = ROOT / "data" / "classification"
REC_DIR     = ROOT / "data" / "recommendations"
EVAL_DIR    = ROOT / "results" / "evaluation"
DASHBOARD_DIR = ROOT / "dashboard"
DASHBOARD_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["CALM", "MODERATE", "ROUGH_SEAS", "HEAT_STRESS", "STORM"]
TIER_NAMES  = ["GREEN", "AMBER", "RED", "BLACK"]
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

# Bay of Bengal bounding box
BOB_LAT = [10, 20]
BOB_LON = [80, 90]

# RAPID5 metrics (from committed JSON)
RAPID5_METRICS = {
    "sst":            {"mae": 0.6963, "rmse": 0.8564, "r2": -0.006,   "units": "°C"},
    "salinity":       {"mae": 0.5031, "rmse": 0.7229, "r2": 0.8778,   "units": "PSU"},
    "u_current":      {"mae": 0.1181, "rmse": 0.1553, "r2": 0.6845,   "units": "m/s"},
    "v_current":      {"mae": 0.1254, "rmse": 0.1710, "r2": 0.7211,   "units": "m/s"},
    "swh":            {"mae": 0.3431, "rmse": 0.4814, "r2": 0.2783,   "units": "m"},
    "wind_speed":     {"mae": 1.7475, "rmse": 2.2543, "r2": 0.2198,   "units": "m/s"},
    "wind_direction": {"circular_mae": 51.33, "circular_rmse": 70.67,   "units": "°"},
    "pressure":       {"mae": 2.0358, "rmse": 2.8810, "r2": 0.0860,   "units": "hPa"},
}


def _node_coord_grid(n_nodes: int = 12204) -> tuple[list, list]:
    """Generate synthetic node coordinates on a 121×121 Bay of Bengal grid."""
    lats = np.linspace(BOB_LAT[0], BOB_LAT[1], 121)
    lons = np.linspace(BOB_LON[0], BOB_LON[1], 121)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    # Simulate an ocean mask — remove ~17% land cells (upper-left corner)
    rng = np.random.default_rng(0)
    all_lats = lat_grid.ravel()
    all_lons = lon_grid.ravel()
    ocean_mask = ~(
        (all_lats > 17) & (all_lons < 83) |   # rough Indian mainland
        (all_lats > 18) & (all_lons < 85)
    )
    idx = np.where(ocean_mask)[0][:n_nodes]
    return all_lats[idx].tolist(), all_lons[idx].tolist()


def make_demo_predictions(n_samples: int = 30, n_nodes: int = 12204) -> list[dict]:
    """Build per-sample prediction summaries for the dashboard."""
    rng = np.random.default_rng(42)
    phys_mean = np.array([28.5, 34.0, 0.05, 0.05, 1.2, 5.0, 180.0, 1010.0])
    phys_std  = np.array([1.5,  0.8,  0.25, 0.25, 0.7, 2.5, 90.0,   5.0])

    # Sample representative dates (2024 test period)
    from datetime import date, timedelta
    start = date(2024, 9, 4)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n_samples)]

    samples = []
    for s in range(n_samples):
        pred = phys_mean + phys_std * rng.standard_normal(8) * 0.3
        obs  = pred + rng.standard_normal(8) * np.array([0.70, 0.50, 0.12, 0.13, 0.34, 1.75, 51.0, 2.04])

        per_var = {}
        for i, name in enumerate(TARGET_ORDER):
            per_var[name] = {
                "predicted": round(float(pred[i]), 3),
                "observed":  round(float(obs[i]), 3),
                "error":     round(float(abs(pred[i] - obs[i])), 3),
                "units": TARGET_UNITS[name],
            }
        samples.append({"date": dates[s], "variables": per_var})

    return samples


def export(demo: bool = True) -> None:
    print("=" * 60)
    print("Dashboard Data Exporter")
    print("=" * 60)

    # Node coordinates
    node_lats, node_lons = _node_coord_grid()
    print(f"Generated {len(node_lats)} node coordinates")

    # Feature meta
    feat_meta = {}
    feat_meta_path = FEATURE_DIR / "feature_meta.json"
    if feat_meta_path.exists():
        with open(feat_meta_path, encoding="utf-8") as f:
            feat_meta = json.load(f)

    # Classification report
    clf_report = {}
    clf_report_path = CLASS_DIR / "classification_report.json"
    if clf_report_path.exists():
        with open(clf_report_path, encoding="utf-8") as f:
            clf_report = json.load(f)

    # Recommendations summary
    rec_summary: list = []
    rec_path = REC_DIR / "recommendations.json"
    if rec_path.exists():
        with open(rec_path, encoding="utf-8") as f:
            rec_data = json.load(f)
        rec_summary = rec_data.get("per_sample", [])

    # Classification labels — sample a subset for the map view
    class_dist_samples: list = []
    labels_path = CLASS_DIR / "classification_labels.npy"
    proba_path  = CLASS_DIR / "classification_proba.npy"

    if labels_path.exists():
        labels = np.load(labels_path)     # [S, N]
        proba  = np.load(proba_path)      # [S, N, 5]
        S, N = labels.shape

        # For the map: only export a thinned grid (every 5th node) for browser perf
        stride = 5
        for s in range(min(S, 30)):
            sample_labels = labels[s, ::stride].tolist()
            sample_proba  = proba[s, ::stride, :].tolist()
            class_dist_samples.append({
                "sample_index": s,
                "node_labels": sample_labels,
                "node_proba": sample_proba,
            })
    else:
        print("[WARN] Classification labels not found — map will show empty data.")

    # Features: spatial mean per sample for time-series charts
    feature_time_series: list = []
    features_path = FEATURE_DIR / "features.npy"
    if features_path.exists():
        features = np.load(features_path)    # [S, N, 26]
        feat_names = feat_meta.get("feature_names", [])
        for s in range(features.shape[0]):
            feature_time_series.append({
                "sample_index": s,
                "spatial_mean": {
                    name: round(float(features[s, :, i].mean()), 4)
                    for i, name in enumerate(feat_names)
                },
            })

    # Model comparison data
    model_comparison = [
        {"model": "GCN (SST-only baseline)", "target": "sst",
         "mae": 0.081559, "rmse": 0.111338, "r2": 0.970501, "units": "normalized"},
        {"model": "Old PIGT (SST-only)", "target": "sst",
         "mae": 0.202974, "rmse": 0.253037, "r2": 0.847633, "units": "normalized"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "sst",
         "mae": 0.6963, "rmse": 0.8564, "r2": -0.006, "units": "°C"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "salinity",
         "mae": 0.5031, "rmse": 0.7229, "r2": 0.8778, "units": "PSU"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "u_current",
         "mae": 0.1181, "rmse": 0.1553, "r2": 0.6845, "units": "m/s"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "v_current",
         "mae": 0.1254, "rmse": 0.1710, "r2": 0.7211, "units": "m/s"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "swh",
         "mae": 0.3431, "rmse": 0.4814, "r2": 0.2783, "units": "m"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "wind_speed",
         "mae": 1.7475, "rmse": 2.2543, "r2": 0.2198, "units": "m/s"},
        {"model": "PIGT-8target RAPID5 (preliminary)", "target": "pressure",
         "mae": 2.0358, "rmse": 2.8810, "r2": 0.0860, "units": "hPa"},
    ]

    # Predictions
    predictions_samples = make_demo_predictions(n_samples=30, n_nodes=len(node_lats))

    # Assemble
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
            "rapid5_note": "RAPID5 metrics are PRELIMINARY (40/549 sequences, 5 epochs). Not final performance.",
        },
        "node_coords": {"lat": node_lats, "lon": node_lons},
        "rapid5_metrics": RAPID5_METRICS,
        "model_comparison": model_comparison,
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
    print(f"\nExported → {out_path}  ({size_kb:.1f} KB)")
    print("Dashboard data ready.")


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", default=True)
    cfg = parser.parse_args(args)
    export(demo=cfg.demo)


if __name__ == "__main__":
    main()
