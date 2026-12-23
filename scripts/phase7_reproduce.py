from __future__ import annotations

import csv
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase7_reproducibility"
FOLDS = ("F1", "F2", "F3")
MODELS = {
    "PIGT_v3": lambda f: ROOT / "data/phase5/pigt_v3/B/seed42" / f / "outer_evaluation",
    "STGCN": lambda f: ROOT / "data/phase5/full_fold/B/seed42" / f / "stgcn/outer_evaluation",
    "Persistence": lambda f: ROOT / "data/phase5/full_fold/B/seed42" / f / "persistence/outer_evaluation",
}
REGIONS = {
    "Domain": 0, "Shallow": 1, "Deeper": 2,
    "South": 3, "North": 4, "West": 5, "East": 6,
}
TARGETS = {
    "SST": 0, "Salinity": 1, "U_current": 2, "V_current": 3,
    "SWH": 4, "Wind_speed": 5, "Wind_direction": 6, "Pressure": 7,
}

def load_forecast(folder: Path):
    required = [folder / "predictions.npy", folder / "truth.npy", folder / "dates.npy"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing forecast file(s): " + ", ".join(missing))
    pred, truth, dates = [np.load(p, allow_pickle=False) for p in required]
    if pred.shape != truth.shape or pred.ndim != 3 or pred.shape[-1] != 8:
        raise ValueError(f"Unexpected prediction/truth shapes in {folder}: {pred.shape}, {truth.shape}")
    if len(dates) != pred.shape[0]:
        raise ValueError(f"Date count does not match forecast rows in {folder}")
    return pred.astype(np.float64), truth.astype(np.float64), dates

def as_dates(values):
    arr = np.asarray(values)
    # Handles NumPy datetime64 and ISO-like strings.
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[D]")
    out = []
    for v in arr:
        s = str(v)
        if "T" in s:
            s = s.split("T")[0]
        out.append(np.datetime64(s[:10], "D"))
    return np.asarray(out, dtype="datetime64[D]")

def weighted_daily_error(err, valid, weights):
    w = np.asarray(weights, dtype=np.float64)
    result = np.full(err.shape[0], np.nan)
    for d in range(err.shape[0]):
        ok = valid[d] & np.isfinite(err[d]) & np.isfinite(w) & (w > 0)
        if np.any(ok):
            result[d] = np.sum(err[d, ok] * w[ok]) / np.sum(w[ok])
    return result

def weighted_daily_rmse(err, valid, weights):
    w = np.asarray(weights, dtype=np.float64)
    result = np.full(err.shape[0], np.nan)
    for d in range(err.shape[0]):
        ok = valid[d] & np.isfinite(err[d]) & np.isfinite(w) & (w > 0)
        if np.any(ok):
            result[d] = np.sqrt(np.sum((err[d, ok] ** 2) * w[ok]) / np.sum(w[ok]))
    return result

def circular_error(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)

def monthly_rows(dates, daily_values, model, variable, metric, region):
    rows = []
    months = dates.astype("datetime64[M]")
    for month in np.unique(months):
        vals = daily_values[months == month]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            rows.append({
                "month": str(month),
                "model": model,
                "variable": variable,
                "metric": metric,
                "region": region,
                "value": float(np.mean(vals)),
                "valid_days": int(vals.size),
            })
    return rows

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def event_scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else float("nan")
    return precision, recall, f1

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spatial_path = ROOT / "data/phase6/spatial/weights.npy"
    if not spatial_path.exists():
        raise FileNotFoundError(spatial_path)
    spatial = np.load(spatial_path, allow_pickle=False)
    if spatial.ndim != 3 or spatial.shape[0] < 2 or spatial.shape[1] < 7:
        raise ValueError(f"Unexpected spatial weights shape: {spatial.shape}")
    if spatial.shape[2] != 12225:
        raise ValueError(f"Expected 12,225 nodes, got {spatial.shape[2]}")
    cosine = spatial[0]
    binary = spatial[1]

    # Load and align all model/fold arrays.
    data = {m: [] for m in MODELS}
    fold_meta = []
    all_dates = None
    thresholds = []
    for fold in FOLDS:
        fold_arrays = {}
        for model, path_fn in MODELS.items():
            pred, truth, raw_dates = load_forecast(path_fn(fold))
            dates = as_dates(raw_dates)
            fold_arrays[model] = (pred, truth, dates)
            fold_meta.append({
                "fold": fold, "model": model, "shape": list(pred.shape),
                "start": str(dates.min()), "end": str(dates.max()),
                "date_count": int(len(dates)),
            })
        ref_dates = fold_arrays["PIGT_v3"][2]
        for model, (_, truth, dates) in fold_arrays.items():
            if not np.array_equal(dates, ref_dates):
                raise ValueError(f"Date mismatch in {fold} for {model}")
            if truth.shape != fold_arrays["PIGT_v3"][1].shape:
                raise ValueError(f"Truth shape mismatch in {fold} for {model}")
        for model in MODELS:
            data[model].append(fold_arrays[model])
        tpath = ROOT / "data/phase6" / fold / "thresholds.npy"
        if not tpath.exists():
            raise FileNotFoundError(tpath)
        t = np.load(tpath, allow_pickle=False)
        if t.shape != (3, 2, 12225, 6):
            raise ValueError(f"Unexpected threshold shape in {fold}: {t.shape}")
        thresholds.append(t)

    dates_by_model = {}
    for model in MODELS:
        dates_by_model[model] = np.concatenate([x[2] for x in data[model]])
    dates = dates_by_model["PIGT_v3"]
    for model, d in dates_by_model.items():
        if not np.array_equal(d, dates):
            raise ValueError(f"Combined dates differ for {model}")
    if len(np.unique(dates)) != 366:
        raise ValueError(f"Expected 366 unique evaluation dates; got {len(np.unique(dates))}")

    # Combine arrays fold-wise without changing source files.
    combined = {}
    for model in MODELS:
        combined[model] = (
            np.concatenate([x[0] for x in data[model]], axis=0),
            np.concatenate([x[1] for x in data[model]], axis=0),
        )

    monthly = []
    # Daily spatially weighted MAE/RMSE by variable and region.
    for model, (pred, truth) in combined.items():
        # Scalar variables.
        for variable, idx in [("SST", 0), ("Salinity", 1), ("SWH", 4),
                              ("Wind_speed", 5), ("Pressure", 7)]:
            err = np.abs(pred[:, :, idx] - truth[:, :, idx])
            valid = np.isfinite(pred[:, :, idx]) & np.isfinite(truth[:, :, idx])
            for region, ridx in REGIONS.items():
                w = np.ones(12225) if region == "Domain" else cosine[ridx]
                daily_mae = weighted_daily_error(err, valid, w)
                daily_rmse = weighted_daily_rmse(err, valid, w)
                monthly += monthly_rows(dates, daily_mae, model, variable, "MAE", region)
                monthly += monthly_rows(dates, daily_rmse, model, variable, "RMSE", region)

        # Wind direction: circular difference in degrees.
        werr = circular_error(pred[:, :, 6], truth[:, :, 6])
        wvalid = np.isfinite(pred[:, :, 6]) & np.isfinite(truth[:, :, 6])
        for region, ridx in REGIONS.items():
            daily = weighted_daily_error(werr, wvalid, np.ones(12225) if region == "Domain" else cosine[ridx])
            monthly += monthly_rows(dates, daily, model, "Wind_direction", "Circular_MAE_deg", region)

        # Current speed and direction derived from u/v components.
        pu, pv = pred[:, :, 2], pred[:, :, 3]
        tu, tv = truth[:, :, 2], truth[:, :, 3]
        ps = np.sqrt(pu * pu + pv * pv)
        ts = np.sqrt(tu * tu + tv * tv)
        cerr = np.abs(ps - ts)
        cvalid = np.isfinite(ps) & np.isfinite(ts)
        for region, ridx in REGIONS.items():
            daily = weighted_daily_error(cerr, cvalid, np.ones(12225) if region == "Domain" else cosine[ridx])
            monthly += monthly_rows(dates, daily, model, "Current_speed", "MAE", region)

        # Direction only where observed current speed >= 0.5.
        pdir = (np.degrees(np.arctan2(pv, pu)) + 360.0) % 360.0
        tdir = (np.degrees(np.arctan2(tv, tu)) + 360.0) % 360.0
        derr = circular_error(pdir, tdir)
        dvalid = np.isfinite(derr) & np.isfinite(ts) & (ts >= 0.5)
        for region, ridx in REGIONS.items():
            daily = weighted_daily_error(derr, dvalid, np.ones(12225) if region == "Domain" else cosine[ridx])
            monthly += monthly_rows(dates, daily, model, "Current_direction", "Circular_MAE_deg", region)

    write_csv(OUT / "tables" / "monthly_regional_metrics.csv", monthly)

    # SST primary event metrics, pooled across folds and node-days.
    # Threshold level index 0 is the primary level in the Phase 6 threshold files.
    event_rows = []
    for model, (pred, truth) in combined.items():
        offset = 0
        totals = {}
        for region, ridx in REGIONS.items():
            totals[region] = {"high": [0, 0, 0], "low": [0, 0, 0]}
        for fi, fold in enumerate(FOLDS):
            n = data[model][fi][0].shape[0]
            p = pred[offset:offset+n, :, 0]
            y = truth[offset:offset+n, :, 0]
            th = thresholds[fi][0]  # primary level; [lower/upper, node, field]
            lower = th[0, :, 0][None, :]
            upper = th[1, :, 0][None, :]
            valid = np.isfinite(p) & np.isfinite(y)
            actual_high, predicted_high = y > upper, p > upper
            actual_low, predicted_low = y < lower, p < lower
            for region, ridx in REGIONS.items():
                if region == "Domain":
                    mask = np.ones(12225, dtype=bool)
                else:
                    mask = binary[ridx] > 0
                v = valid & mask[None, :]
                for key, actual, predicted in [
                    ("high", actual_high, predicted_high),
                    ("low", actual_low, predicted_low),
                ]:
                    tp = int(np.sum(v & actual & predicted))
                    fp = int(np.sum(v & ~actual & predicted))
                    fn = int(np.sum(v & actual & ~predicted))
                    totals[region][key][0] += tp
                    totals[region][key][1] += fp
                    totals[region][key][2] += fn
            offset += n
        for region, events in totals.items():
            for event, (tp, fp, fn) in events.items():
                precision, recall, f1 = event_scores(tp, fp, fn)
                event_rows.append({
                    "model": model, "event": "High_SST" if event == "high" else "Low_SST",
                    "region": region, "threshold_level": "primary_95",
                    "precision": precision, "recall": recall, "f1": f1,
                    "tp": tp, "fp": fp, "fn": fn,
                })
    write_csv(OUT / "tables" / "sst_primary_event_metrics.csv", event_rows)

    # Simple plots for the domain monthly MAE series.
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    plot_specs = [
        ("Pressure", "MAE", "Monthly pressure MAE (hPa)", "monthly_pressure_mae.png"),
        ("Wind_speed", "MAE", "Monthly wind-speed MAE", "monthly_wind_speed_mae.png"),
        ("SWH", "MAE", "Monthly significant wave-height MAE", "monthly_swh_mae.png"),
        ("Current_speed", "MAE", "Monthly current-speed MAE", "monthly_current_speed_mae.png"),
    ]
    month_order = [f"2024-{m:02d}" for m in range(1, 13)]
    for variable, metric, title, filename in plot_specs:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for model in MODELS:
            rows = [r for r in monthly if r["model"] == model and r["variable"] == variable
                    and r["metric"] == metric and r["region"] == "Domain"]
            lookup = {r["month"]: r["value"] for r in rows}
            vals = [lookup.get(m, np.nan) for m in month_order]
            ax.plot(range(1, 13), vals, marker="o", label=model)
        ax.set_xticks(range(1, 13), ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "figures" / filename, dpi=180)
        plt.close(fig)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(ROOT),
        "models": list(MODELS),
        "folds": list(FOLDS),
        "fold_inputs": fold_meta,
        "spatial_weights": {"path": str(spatial_path.relative_to(ROOT)), "shape": list(spatial.shape)},
        "threshold_inputs": [str((ROOT / "data/phase6" / f / "thresholds.npy").relative_to(ROOT)) for f in FOLDS],
        "dates": {"count": int(len(dates)), "unique": int(len(np.unique(dates))),
                  "start": str(dates.min()), "end": str(dates.max())},
        "calculation_notes": [
            "Monthly continuous metrics: calculate weighted spatial daily metric, then average valid daily metrics within month.",
            "Primary regional area weights are spatial[0, region_index].",
            "SST event thresholds use thresholds[0] (primary level), lower/upper axis 0/1, SST field index 0.",
            "SST regional membership uses spatial[1, region_index] > 0.",
            "Valid samples are finite prediction/truth pairs; no additional mask was applied.",
            "Wind direction circular error is absolute wrapped angular difference.",
            "Current speed and direction are derived from u/v components; current direction is evaluated at observed speed >= 0.5.",
            "No model training or modification is performed."
        ],
        "outputs": [
            "tables/monthly_regional_metrics.csv",
            "tables/sst_primary_event_metrics.csv",
            "figures/monthly_pressure_mae.png",
            "figures/monthly_wind_speed_mae.png",
            "figures/monthly_swh_mae.png",
            "figures/monthly_current_speed_mae.png"
        ]
    }
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Phase 7 reproduction completed.")
    print(f"Output directory: {OUT}")
    print(f"Monthly metric rows: {len(monthly)}")
    print(f"SST event metric rows: {len(event_rows)}")
    print("Check the CSV values against the Phase 7 report before submission.")

if __name__ == "__main__":
    main()
