"""
Feature Engineering Pipeline  (Person 3 — Step 2)
===================================================
Derives ocean-state indicators from the 8-variable PIGT next-day predictions
and the corresponding observed/target arrays.

INPUT
-----
Either:
  (a) Real PIGT prediction arrays written by a custom save step in
      evaluate_models.py  (add ``np.save`` calls there once ready), or
  (b) The demo mode flag  ``--demo``  which synthesises realistic Bay-of-Bengal
      data from the verified dataset statistics and the RAPID5 metrics so the
      full downstream pipeline can be validated now.

OUTPUT (data/features/)
------------------------
  features.npy          float32 [S, N, F]  engineered feature matrix
  feature_names.json    ordered list of F feature names
  feature_meta.json     provenance, thresholds, statistics

where S = number of test samples, N = 12 204 ocean nodes, F = number of
derived features (currently 26).

ENGINEERED FEATURES (per node per sample)
------------------------------------------
Ocean dynamics
  0  current_magnitude   sqrt(u² + v²)
  1  current_direction   atan2(v, u) in degrees, [−180, 180]
  2  sst_trend           sst_pred − sst_yesterday  (finite-diff proxy)
  3  salinity_change     sal_pred − sal_yesterday
  4  pressure_change     pres_pred − pres_yesterday

Wind
  5  wind_speed_pred     raw predicted wind speed (copy)
  6  wind_direction_pred raw predicted wind direction (copy)
  7  wind_speed_change   wind_pred − wind_yesterday
  8  wind_gust_proxy     wind_speed_pred × 1.3  (simple proxy)

Waves
  9  swh_pred            significant wave height (copy)
  10 wave_steepness      swh / max(swh_spatial_mean, 0.01)  (normalised SWH)
  11 wave_energy_proxy   0.5 × 1025 × 9.81 × swh²  (J m⁻²)

SST spatial anomaly (per sample, relative to spatial mean)
  12 sst_spatial_anomaly sst_pred − spatial_mean(sst_pred)

Rolling statistics over the 7-day history window  (per node)
  13 sst_7d_mean
  14 sst_7d_std
  15 sst_7d_range        max − min over 7 days
  16 sal_7d_mean
  17 sal_7d_std
  18 wind_7d_mean
  19 wind_7d_std
  20 pressure_7d_mean
  21 swh_7d_mean
  22 swh_7d_max

Composite indices
  23 marine_heat_stress  sst_spatial_anomaly × swh_pred  (thermal × mechanical)
  24 storm_index         (wind_speed_pred / 10) + (swh_pred / 3)
  25 upwelling_proxy     −v_current_pred  (positive = upwelling-favourable)
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "final"
FEATURE_DIR = ROOT / "data" / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

# Target order (must match train_pigt.py)
TARGET_ORDER = [
    "sst", "salinity", "u_current", "v_current",
    "swh", "wind_speed", "wind_direction", "pressure",
]

FEATURE_NAMES = [
    # Ocean dynamics
    "current_magnitude",
    "current_direction",
    "sst_trend",
    "salinity_change",
    "pressure_change",
    # Wind
    "wind_speed_pred",
    "wind_direction_pred",
    "wind_speed_change",
    "wind_gust_proxy",
    # Waves
    "swh_pred",
    "wave_steepness",
    "wave_energy_proxy",
    # SST anomaly
    "sst_spatial_anomaly",
    # Rolling stats
    "sst_7d_mean",
    "sst_7d_std",
    "sst_7d_range",
    "sal_7d_mean",
    "sal_7d_std",
    "wind_7d_mean",
    "wind_7d_std",
    "pressure_7d_mean",
    "swh_7d_mean",
    "swh_7d_max",
    # Composite indices
    "marine_heat_stress",
    "storm_index",
    "upwelling_proxy",
]


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

def _inverse_scale_8ch(arr: np.ndarray, scalers: dict) -> np.ndarray:
    """Inverse-transform an [..., 8] standardized array into physical units."""
    out = np.empty_like(arr, dtype=np.float32)
    for j, name in enumerate(TARGET_ORDER):
        s = scalers[name]
        vals = arr[..., j] * float(s.scale_[0]) + float(s.mean_[0])
        if name == "wind_direction":
            vals = np.mod(vals, 360.0)
        out[..., j] = vals
    return out


def engineer_features(
    predictions: np.ndarray,          # [S, N, 8]  predicted values (standardised or physical)
    targets:     np.ndarray,          # [S, N, 8]  observed next-day values
    X_history:   np.ndarray,          # [S, 7, N, 13] historical input windows
    target_scalers: dict | None = None,
    feature_scalers: dict | None = None,
) -> np.ndarray:
    """
    Build the feature matrix.

    Parameters
    ----------
    predictions : [S, N, 8]  PIGT predicted next-day values
    targets     : [S, N, 8]  actual next-day values
    X_history   : [S, 7, N, 13] historical input
    target_scalers : optional dict of sklearn scalers for inverse-transforming
                     standardised predictions/targets; if None arrays are assumed
                     to be in physical units already.
    feature_scalers : optional dict of sklearn scalers for inverse-transforming
                      X_history[..., :8] (defaults to target_scalers if omitted).

    Returns
    -------
    features : [S, N, 26]  float32
    """
    if target_scalers is not None:
        predictions = _inverse_scale_8ch(np.asarray(predictions, dtype=np.float32), target_scalers)
        targets = _inverse_scale_8ch(np.asarray(targets, dtype=np.float32), target_scalers)
        hist_scalers = feature_scalers if feature_scalers is not None else target_scalers
        X_hist_phys = np.array(X_history, dtype=np.float32, copy=True)
        X_hist_phys[..., :8] = _inverse_scale_8ch(X_hist_phys[..., :8], hist_scalers)
        X_history = X_hist_phys

    S, N, _ = predictions.shape
    F = len(FEATURE_NAMES)
    features = np.zeros((S, N, F), dtype=np.float32)

    # Column indices in X_history  (from config.py FEATURE_ORDER)
    # 0:sst  1:sal  2:u  3:v  4:swh  5:wspd  6:wdir  7:pres  8:bathy  9:lat  10:lon  11:sin  12:cos
    H_SST  = 0; H_SAL = 1; H_U = 2; H_V = 3
    H_SWH  = 4; H_WS  = 5; H_WD = 6; H_PR = 7

    for s in range(S):
        pred  = predictions[s]          # [N, 8]
        _tgt  = targets[s]              # [N, 8]  (unused currently, kept for extensibility)
        hist  = X_history[s]            # [7, N, 13]

        sst  = pred[:, 0]
        sal  = pred[:, 1]
        u    = pred[:, 2]
        v    = pred[:, 3]
        swh  = pred[:, 4]
        ws   = pred[:, 5]
        wd   = pred[:, 6]
        pres = pred[:, 7]

        # Yesterday's values = last historical step (day 6, index 6)
        sst_y  = hist[6, :, H_SST]
        sal_y  = hist[6, :, H_SAL]
        ws_y   = hist[6, :, H_WS]
        pres_y = hist[6, :, H_PR]

        # Ocean dynamics
        features[s, :, 0] = np.sqrt(u**2 + v**2)                        # current_magnitude
        features[s, :, 1] = np.degrees(np.arctan2(v, u))                 # current_direction
        features[s, :, 2] = sst  - sst_y                                 # sst_trend
        features[s, :, 3] = sal  - sal_y                                 # salinity_change
        features[s, :, 4] = pres - pres_y                                # pressure_change

        # Wind
        features[s, :, 5] = ws                                           # wind_speed_pred
        features[s, :, 6] = wd                                           # wind_direction_pred
        features[s, :, 7] = ws - ws_y                                    # wind_speed_change
        features[s, :, 8] = ws * 1.3                                     # wind_gust_proxy

        # Waves
        features[s, :, 9]  = swh                                         # swh_pred
        swh_mean = float(swh.mean()) or 0.01
        features[s, :, 10] = swh / max(swh_mean, 0.01)                  # wave_steepness
        features[s, :, 11] = 0.5 * 1025.0 * 9.81 * swh**2              # wave_energy_proxy

        # SST spatial anomaly
        features[s, :, 12] = sst - float(sst.mean())                    # sst_spatial_anomaly

        # Rolling stats over 7-day history
        h_sst  = hist[:, :, H_SST]   # [7, N]
        h_sal  = hist[:, :, H_SAL]
        h_ws   = hist[:, :, H_WS]
        h_pr   = hist[:, :, H_PR]
        h_swh  = hist[:, :, H_SWH]

        features[s, :, 13] = h_sst.mean(axis=0)                         # sst_7d_mean
        features[s, :, 14] = h_sst.std(axis=0)                          # sst_7d_std
        features[s, :, 15] = h_sst.max(axis=0) - h_sst.min(axis=0)     # sst_7d_range
        features[s, :, 16] = h_sal.mean(axis=0)                         # sal_7d_mean
        features[s, :, 17] = h_sal.std(axis=0)                          # sal_7d_std
        features[s, :, 18] = h_ws.mean(axis=0)                          # wind_7d_mean
        features[s, :, 19] = h_ws.std(axis=0)                           # wind_7d_std
        features[s, :, 20] = h_pr.mean(axis=0)                          # pressure_7d_mean
        features[s, :, 21] = h_swh.mean(axis=0)                         # swh_7d_mean
        features[s, :, 22] = h_swh.max(axis=0)                          # swh_7d_max

        # Composite indices
        features[s, :, 23] = features[s, :, 12] * swh                   # marine_heat_stress
        features[s, :, 24] = (ws / 10.0) + (swh / 3.0)                 # storm_index
        features[s, :, 25] = -v                                          # upwelling_proxy

        print(f"\rFeature engineering: {s + 1}/{S}", end="", flush=True)

    print()
    return features


# ---------------------------------------------------------------------------
# Demo data synthesiser
# ---------------------------------------------------------------------------

def _make_demo_data(
    n_samples: int = 20,
    n_nodes: int = 12204,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesise realistic Bay of Bengal data based on RAPID5 metric statistics.
    Used when real predictions are not yet available.

    Returns
    -------
    predictions : [S, N, 8]
    targets     : [S, N, 8]
    X_history   : [S, 7, N, 13]
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Physical-unit means and stds inferred from Bay of Bengal domain knowledge
    # and RAPID5 error magnitudes
    phys_mean = np.array([
        28.5,   # sst  °C
        34.0,   # salinity PSU
        0.05,   # u_current m/s
        0.05,   # v_current m/s
        1.2,    # swh m
        5.0,    # wind_speed m/s
        180.0,  # wind_direction degrees
        1010.0, # pressure hPa
    ], dtype=np.float32)

    phys_std = np.array([
        1.5, 0.8, 0.25, 0.25, 0.7, 2.5, 90.0, 5.0
    ], dtype=np.float32)

    # Predictions: add noise roughly matching RAPID5 errors
    rapid5_mae = np.array([
        0.70, 0.50, 0.12, 0.13, 0.34, 1.75, 51.0, 2.04
    ], dtype=np.float32)

    # True targets
    targets = (
        phys_mean[None, None, :] +
        phys_std[None, None, :] * rng.standard_normal((n_samples, n_nodes, 8)).astype(np.float32)
    )

    # Predictions = targets + noise proportional to RAPID5 MAE
    noise = rapid5_mae[None, None, :] * rng.standard_normal((n_samples, n_nodes, 8)).astype(np.float32)
    predictions = (targets + noise).astype(np.float32)

    # Wind direction: wrap to [0, 360]
    targets[:, :, 6]     = targets[:, :, 6] % 360
    predictions[:, :, 6] = predictions[:, :, 6] % 360

    # History: [S, 7, N, 13]  — features 0-7 match physical variables above
    # features 8-12 are static/temporal (simulated simply)
    X_history = np.zeros((n_samples, 7, n_nodes, 13), dtype=np.float32)
    for t in range(7):
        # Ocean + atmospheric channels (0-7)
        X_history[:, t, :, :8] = (
            phys_mean[None, None, :] +
            0.8 * phys_std[None, None, :] *
            rng.standard_normal((n_samples, n_nodes, 8)).astype(np.float32)
        )
    # Static channels (bathymetry, lat, lon) — fixed per node
    X_history[:, :, :, 8]  = rng.uniform(0, 5000, n_nodes).astype(np.float32)
    X_history[:, :, :, 9]  = rng.uniform(10, 20, n_nodes).astype(np.float32)
    X_history[:, :, :, 10] = rng.uniform(80, 90, n_nodes).astype(np.float32)
    # Temporal (sin/cos doy) — same for all nodes
    doy = rng.integers(1, 366, n_samples)
    X_history[:, :, :, 11] = np.sin(2 * np.pi * doy[:, None, None] / 365)
    X_history[:, :, :, 12] = np.cos(2 * np.pi * doy[:, None, None] / 365)

    return predictions, targets, X_history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="PIGT feature engineering pipeline (Person 3 Step 2)"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run in demo mode with synthesised data (no real predictions needed)"
    )
    parser.add_argument(
        "--pred-npz", type=Path, default=None,
        help="Optional compressed .npz with standardized 'predictions' and 'truth' arrays"
    )
    parser.add_argument(
        "--scaler", type=Path,
        default=ROOT / "data" / "final" / "feature_scaler.pkl",
        help="Path to feature_scaler.pkl for standardized inputs (pass 'none' if already physical)"
    )
    parser.add_argument(
        "--predictions", type=Path,
        default=ROOT / "data" / "final" / "pigt_predictions_test.npy",
        help="Path to PIGT predicted values [S, N, 8]"
    )
    parser.add_argument(
        "--targets", type=Path,
        default=ROOT / "data" / "final" / "Y_test.npy",
        help="Path to observed test targets [S, N, 8]"
    )
    parser.add_argument(
        "--history", type=Path,
        default=ROOT / "data" / "final" / "X_test.npy",
        help="Path to test history windows [S, 7, N, 13]"
    )
    parser.add_argument(
        "--n-demo-samples", type=int, default=20,
        help="Number of samples to synthesise in demo mode"
    )
    cfg = parser.parse_args(args)

    print("=" * 70)
    print("PIGT — Feature Engineering Pipeline")
    print("=" * 70)

    target_scalers = None
    feature_scalers = None
    if cfg.demo:
        print("\n[DEMO MODE] Synthesising Bay of Bengal data...")
        predictions, targets, X_history = _make_demo_data(
            n_samples=cfg.n_demo_samples
        )
        mode_label = "demo"
    else:
        if cfg.pred_npz is not None:
            if not cfg.pred_npz.exists() or not cfg.history.exists():
                print(f"\n[ERROR] Missing pred-npz or history file: {cfg.pred_npz}, {cfg.history}")
                sys.exit(1)
            print(f"\nLoading standardized predictions from {cfg.pred_npz}...")
            npz = np.load(cfg.pred_npz)
            predictions = np.asarray(npz["predictions"], dtype=np.float32)
            targets = np.asarray(npz["truth"], dtype=np.float32)
            X_history = np.asarray(np.load(cfg.history, mmap_mode="r"), dtype=np.float32)
        else:
            for p, name in [(cfg.predictions, "predictions"),
                            (cfg.targets, "targets"),
                            (cfg.history, "history")]:
                if not p.exists():
                    print(f"\n[ERROR] {name} file not found: {p}")
                    print("Run with --demo to use synthesised data, or supply real paths.")
                    sys.exit(1)

            print("\nLoading arrays...")
            predictions = np.load(cfg.predictions, mmap_mode="r").astype(np.float32)
            targets     = np.load(cfg.targets,     mmap_mode="r").astype(np.float32)
            X_history   = np.load(cfg.history,     mmap_mode="r").astype(np.float32)

        if str(cfg.scaler).lower() != "none" and cfg.scaler.exists():
            with open(cfg.scaler, "rb") as f:
                bundle = pickle.load(f)
            target_scalers = bundle["targets"]
            feature_scalers = bundle["features"]
        mode_label = "real"

    print(f"predictions : {predictions.shape}")
    print(f"targets     : {targets.shape}")
    print(f"X_history   : {X_history.shape}")

    if target_scalers is not None:
        predictions_phys = _inverse_scale_8ch(predictions, target_scalers)
        targets_phys = _inverse_scale_8ch(targets, target_scalers)
        X_hist_phys = np.array(X_history, dtype=np.float32, copy=True)
        X_hist_phys[..., :8] = _inverse_scale_8ch(X_hist_phys[..., :8], feature_scalers or target_scalers)
    else:
        predictions_phys = predictions
        targets_phys = targets
        X_hist_phys = X_history

    print(f"\nEngineering {len(FEATURE_NAMES)} features...")
    features = engineer_features(predictions_phys, targets_phys, X_hist_phys)

    # Also compute observed target-based features for ground-truth hazard validation
    obs_features = engineer_features(targets_phys, targets_phys, X_hist_phys)
    np.savez_compressed(
        FEATURE_DIR / "physical_summary.npz",
        predictions=predictions_phys,
        targets=targets_phys,
        obs_features=obs_features,
    )

    # -----------------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------------
    out_features = FEATURE_DIR / "features.npy"
    out_names    = FEATURE_DIR / "feature_names.json"
    out_meta     = FEATURE_DIR / "feature_meta.json"

    np.save(out_features, features)
    with open(out_names, "w", encoding="utf-8") as f:
        json.dump(FEATURE_NAMES, f, indent=2)

    # Per-feature statistics for downstream use (scaling, inspection)
    flat = features.reshape(-1, features.shape[-1])
    stats = {}
    for i, name in enumerate(FEATURE_NAMES):
        col = flat[:, i]
        stats[name] = {
            "mean":  float(np.nanmean(col)),
            "std":   float(np.nanstd(col)),
            "min":   float(np.nanmin(col)),
            "max":   float(np.nanmax(col)),
            "p5":    float(np.nanpercentile(col, 5)),
            "p95":   float(np.nanpercentile(col, 95)),
        }

    meta = {
        "mode":           mode_label,
        "shape":          list(features.shape),
        "n_features":     len(FEATURE_NAMES),
        "feature_names":  FEATURE_NAMES,
        "target_order":   TARGET_ORDER,
        "feature_stats":  stats,
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved features : {out_features}  {features.shape}")
    print(f"Saved names    : {out_names}")
    print(f"Saved meta     : {out_meta}")

    # Quick sanity check
    nan_count = int(np.isnan(features).sum())
    inf_count = int(np.isinf(features).sum())
    print(f"\nNaN count  : {nan_count}")
    print(f"Inf count  : {inf_count}")
    if nan_count + inf_count == 0:
        print("[OK] Feature matrix is clean.")
    else:
        print("[WARN] Feature matrix has non-finite values — inspect before training classifier.")

    print("\n" + "=" * 70)
    print("Feature engineering complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
