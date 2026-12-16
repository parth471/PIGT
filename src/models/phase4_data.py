"""Standardize audited daily spatial MAE without running any model."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
SOURCE = RESULTS / "phase4_handoff/PIGT_daily.zip"
OUTPUT = RESULTS / "phase4_reliability"
AUDITED_SHA = "c919acb468c72689a40b35cbe30455e2f3799b7e02ccb800e69c01b10dc671ad"
TARGETS = ["sst", "salinity", "u_current", "v_current", "swh", "wind_speed",
           "wind_direction", "pressure"]
UNITS = ["degrees_C", "1e-3", "m s-1", "m s-1", "m", "m s-1", "degrees", "hPa"]
SEEDS = (7, 21, 42)
SEEDED = {"gru": "gru", "dlinear": "dlinear", "stgcn": "stgcn", "pigt_v3": "v3"}
DIRECT = {"persistence": "Persistence", "ridge": "Ridge",
          "pigt_v3_ensemble": "v3-ensemble",
          "pigt_v3_ensemble_ridge": "v3-ensemble-hybrid"}
HISTORICAL = {"persistence": 0., "ridge": 9.16, "gru": 9.60, "dlinear": 7.70,
              "stgcn": 10.04, "pigt_v3": 13.06, "pigt_v3_ensemble": 16.33,
              "pigt_v3_ensemble_ridge": 16.89}
RANGES = {"validation": ["2024-05-10", "2024-09-04"], "test": ["2024-09-05", "2024-12-31"]}
MAE_ATOL = 2e-6


def validate_errors(a, name):
    if a.shape != (118, 8):
        raise ValueError(f"{name}: expected (118, 8), got {a.shape}")
    if not np.isfinite(a).all() or (a < 0).any() or (a[:, 6] > 180).any():
        raise ValueError(f"{name}: invalid MAE or circular distance")


def validate_dates(actual, expected, name):
    if list(actual) != list(expected):
        raise ValueError(f"{name}: target dates missing, reordered or misaligned")


def seed_mean(members):
    if set(members) != set(SEEDS):
        raise ValueError(f"Expected seeds {SEEDS}, got {list(members)}")
    for seed, a in members.items():
        validate_errors(a, seed)
    return np.mean([members[s] for s in SEEDS], axis=0, dtype=float)


def skill(mean, persistence):
    """Return percentage reductions separately for each target."""
    if not np.isfinite(persistence).all() or (persistence <= 0).any():
        raise ValueError("Persistence means must be positive and finite")
    return 100 * (1 - mean / persistence)


def load_daily(source=SOURCE):
    """Return split -> (dates, model arrays, nested seed arrays), plus source hashes."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != AUDITED_SHA:
        raise ValueError("ZIP differs from audited archive. Review before use.")
    hashes = {}
    splits = {}
    with ZipFile(io.BytesIO(raw)) as archive:
        def read(path):
            data = archive.read("PIGT_daily/" + path)
            hashes[path] = hashlib.sha256(data).hexdigest()
            return io.BytesIO(data)

        targets = pd.read_csv(read("metadata/targets.csv"))
        meta = json.load(read("metadata/metadata.json"))
        if (targets.target.tolist() != TARGETS or targets.unit.tolist() != UNITS
                or targets.target_index.tolist() != list(range(8))
                or meta["target_order"] != TARGETS):
            raise ValueError("Unexpected target order or units")

        for split, bounds in RANGES.items():
            key = "val" if split == "validation" else "test"
            calendar = pd.date_range(*bounds)
            dates = calendar.strftime("%Y-%m-%d").tolist()
            table = pd.read_csv(read(f"metadata/{key}_dates.csv"))
            validate_dates(table.target_date, dates, split)
            validate_dates(table.issue_date, (calendar - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), split)

            def series(name):
                path = f"daily_mae/{key}/{name}"
                a = np.load(read(path + ".npy"), allow_pickle=False)
                validate_errors(a, path)
                frame = pd.read_csv(read(path + ".csv"))
                if list(frame) != ["target_date", *TARGETS]:
                    raise ValueError(f"{path}: unexpected columns")
                validate_dates(frame.target_date, dates, path)
                values = frame[TARGETS].to_numpy()
                validate_errors(values, path)
                if not np.allclose(a, values, atol=1e-13, rtol=0):
                    raise ValueError(f"{path}: CSV and NPY disagree")
                return a

            models = {m: series(name) for m, name in DIRECT.items()}
            seeds = {m: {s: series(f"{prefix}-{s}") for s in SEEDS}
                     for m, prefix in SEEDED.items()}
            models.update({m: seed_mean(group) for m, group in seeds.items()})
            splits[split] = dates, models, seeds
    return splits, hashes


def summarize(split, models, catalog):
    if catalog.target.tolist() != TARGETS or catalog.units.tolist() != UNITS:
        raise ValueError(f"{split}: catalog target or unit mismatch")
    baseline = models["persistence"].mean(axis=0)
    rows = []
    for model, expected in HISTORICAL.items():
        a = models[model]
        validate_errors(a, model)
        mean = a.mean(axis=0)
        matches = np.isclose(mean, catalog[model].to_numpy(), atol=MAE_ATOL, rtol=0)
        if not matches.all():
            raise ValueError(f"{split}/{model}: catalog mismatch for {np.array(TARGETS)[~matches]}")
        pct = skill(mean, baseline)
        aggregate = pct.mean()
        if split == "test" and abs(aggregate - expected) > 0.005:
            raise ValueError(f"{model}: historical skill {aggregate} differs from {expected}")
        q1, median, q3 = np.percentile(a, [25, 50, 75], axis=0)
        rows.append(pd.DataFrame(dict(
            split=split, model=model, target=TARGETS, unit=UNITS, mean_mae=mean,
            median_mae=median, std_mae=a.std(axis=0, ddof=1), iqr_mae=q3-q1,
            min_mae=a.min(axis=0), max_mae=a.max(axis=0), skill_pct=pct,
            aggregate_skill_pct=aggregate)))
    return pd.concat(rows, ignore_index=True)


def tidy(split, dates, model, a, seed=None):
    columns = dict(split=split, date=np.repeat(dates, 8), model=model)
    if seed is not None:
        columns["seed"] = seed
    return pd.DataFrame(dict(**columns, target=np.tile(TARGETS, len(dates)),
                                       unit=np.tile(UNITS, len(dates)), mae=a.ravel()))


def run(output=OUTPUT):
    """Validate both splits before writing any outputs."""
    splits, hashes = load_daily()
    files, catalogs, individual, summaries = {}, {}, [], []
    for split, (dates, models, seeds) in splits.items():
        name = "historical_test" if split == "test" else split
        path = RESULTS / f"catalog/comparisons/{name}_mae.csv"
        raw = path.read_bytes()
        catalogs[path.relative_to(RESULTS.parent).as_posix()] = hashlib.sha256(raw).hexdigest()
        summaries.append(summarize(split, models, pd.read_csv(io.BytesIO(raw))))
        files[f"daily_errors/{split}_daily_mae.csv"] = pd.concat(
            [tidy(split, dates, m, models[m]) for m in HISTORICAL])
        individual.extend(tidy(split, dates, m, a, s)
                          for m, group in seeds.items() for s, a in group.items())
    files["daily_errors/per_seed_daily_mae.csv"] = pd.concat(individual)
    files["comparisons/descriptive_summary.csv"] = pd.concat(summaries)
    metadata = dict(
        source="results/phase4_handoff/PIGT_daily.zip", sha256=AUDITED_SHA,
        member_root="PIGT_daily/", member_sha256=hashes, catalog_sha256=catalogs,
        date_ranges_inclusive=RANGES, target_order=TARGETS, units=dict(zip(TARGETS, UNITS)),
        direct_series=DIRECT, seeded_prefixes=SEEDED, seeds=SEEDS,
        aggregation="Equal arithmetic mean of seed MAEs per date and target. Ensemble and frozen hybrid use their own supplied losses.",
        metric="Daily unweighted spatial MAE over 12204 nodes in physical units. Preserve audited shortest angular distances for wind direction (0 to 180 degrees).",
        skill="100 * (1 - mean MAE / persistence mean MAE) per target within split. Aggregate is the equal mean of eight percentages, repeated per model within split.",
        dispersion="Sample standard deviation (ddof=1), IQR = linear percentile 75 minus 25.",
        catalog_absolute_tolerance=MAE_ATOL, historical_skill_tolerance_pp=0.005,
        audit="results/phase4_reliability/data_audit.md",
        limitations=[
            "Retrospective historical test previously examined. Validation used for checkpoint and blend selection.",
            "Calendar inferred and audited. Rolling histories overlap, seeds share dates and nodes. Limited seasonal coverage and multiple comparisons.",
            "Full-period completeness mask can bias spatial coverage. Frozen blend endpoints cause structural ties.",
            "Ridge and baseline node forecasts absent. Mixed blend components and checkpoint provenance cannot be independently reconstructed from MAE.",
            "Original Phase 1 source checkpoints and local Phase 2 hybrid missing. Local seed forecasts differ slightly. Use handoff only.",
            "542 reconstructed training histories versus 549 windows. Saved scaler spans 554 days versus current builder's 556. Exporter reported sklearn version warning.",
            "Daily MAE cannot recover spatial subgroups, RMSE, correlation or R squared."
        ])
    for relative, frame in files.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, lineterminator="\n")
        print(relative, frame.shape)
    (output / "daily_errors/metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
