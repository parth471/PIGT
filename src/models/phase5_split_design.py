"""Write only the Phase 5 retrospective design metadata. No model imports."""
import csv
from datetime import date, timedelta
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/phase5_temporal_generalization"
START = date(2022, 11, 1)
END = date(2024, 12, 31)
DAY = timedelta(days=1)
HISTORY = 7
VALIDATION = 49
FEATURES = ("sst salinity u_current v_current swh wind_speed wind_direction "
            "pressure bathymetry latitude longitude sin_day_of_year cos_day_of_year").split()
NEURAL = ["gru", "dlinear", "stgcn", "pigt_v3"]
BASE = ["persistence", "ridge"] + NEURAL
FULL = BASE + ["pigt_v3_ensemble", "pigt_v3_ensemble_ridge"]


def folds():
    for i, month in enumerate((1, 5, 9), 1):
        outer = date(2024, month, 1)
        stop = date(2024, month + 4, 1) if month < 9 else END + DAY
        inner = outer - VALIDATION * DAY
        row = dict(fold=f"F{i}", scaler_cutoff=inner - DAY,
                   target_statistics_cutoff=inner - DAY)
        for split, left, right in [
            ("train", START + HISTORY * DAY, inner),
            ("inner_validation", inner, outer),
            ("outer_evaluation", outer, stop),
        ]:
            row[split + "_start"] = left
            row[split + "_end"] = right - DAY
            row[split + "_windows"] = (right - left).days
        yield row


def windows():
    for fold in folds():
        for split in ("train", "inner_validation", "outer_evaluation"):
            for offset in range(fold[split + "_windows"]):
                target = fold[split + "_start"] + offset * DAY
                yield dict(fold=fold["fold"], split=split, input_start=target - HISTORY * DAY,
                           input_end=target - DAY, target_date=target)


def config():
    ids = [f["fold"] for f in folds()]
    return dict(
        scope="retrospective valid-time", source_commit="fd38dbc8abe85bf4e12b06a7a03ebf6bc5aa1146",
        start=str(START), end=str(END), observations=(END - START).days + 1,
        available_windows=(END - START).days + 1 - HISTORY, history_days=HISTORY,
        horizon_days=1, historical_nodes=12204, features=FEATURES, targets=FEATURES[:8],
        wind_versions={"A": "legacy_resultant_scalar_angle_v1",
                       "B": "interpolate_uv_then_mean_speed_v1"}, primary_wind="B",
        folds=list(folds()), neural_models=NEURAL,
        ridge=dict(alpha=1.0, intercept=True, rows="all valid training node-days"),
        neural=dict(optimizer="AdamW", lr=0.0015, weight_decay=0.0001, clip_norm=1,
                    batch_size=4, precision="float32", patience=6, direction_weight=1,
                    balanced=True, physics_weight=0.05, selection="minimum inner loss, earliest tie",
                    plateau=dict(factor=0.5, patience=2, min_lr=1e-5)),
        ensemble="equal forecast mean, circular for direction",
        hybrid=dict(grid_steps=100, objective="inner MAE per target", tie="largest ensemble share"),
        bootstrap=dict(draws=5000, seed=42, block_days=[7, 14], confidence=0.95),
        tiers={
            "A": dict(folds=ids[:1], seeds=[42], models=BASE, epochs=1,
                      first_windows=dict(train=8, inner_validation=2, outer_evaluation=2)),
            "B": dict(folds=ids, seeds=[42], models=BASE, epochs=30),
            "C": dict(folds=ids, seeds=[7, 21, 42], models=FULL, epochs=30),
        })


def budget(plan):
    # Per wind version, serial execution. See temporal_protocol.md for assumptions.
    for name, tier in plan["tiers"].items():
        n = len(tier["folds"])
        neural = n * len(tier["seeds"]) * len(NEURAL)
        yield dict(tier=name, folds=n, neural_fits=neural, ridge_fits=n,
                   total_training_fits=neural + n, hybrid_calibrations=n if name == "C" else 0,
                   epoch_cap=tier["epochs"], mps_reference_hours={"A": "", "B": 2.24, "C": 7.40}[name],
                   serial_planning_hours={"A": "0.08-0.5", "B": "3-24", "C": "9-75"}[name],
                   host_ram_GiB="8-16", optional_cuda_GiB="4-8",
                   incremental_disk_GiB={"A": "0.1-1", "B": "2-4", "C": "4-8"}[name])


def write_metadata(directory=OUT):
    plan = config()
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in [("fold_boundaries", folds()), ("fold_windows", windows()),
                       ("compute_budget", budget(plan))]:
        first = next(rows)
        with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
    with (directory / "experiment_config.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(plan, stream, indent=2, default=str)
        stream.write("\n")


if __name__ == "__main__":
    write_metadata()
