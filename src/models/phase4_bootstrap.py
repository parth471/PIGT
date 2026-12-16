"""Paired moving-block intervals for fixed Phase 4 daily losses."""
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

if __package__:
    from . import phase4_data as data
else:
    import phase4_data as data

V3 = "pigt_v3"
ENS = "pigt_v3_ensemble"
HYB = "pigt_v3_ensemble_ridge"
PAIRS = [(V3, m) for m in ("stgcn", "gru", "dlinear", "ridge")] + [
    (ENS, V3), (HYB, ENS), (HYB, "stgcn")]
BLOCKS = (7, 14)
SEED = 42
REPS = 5000
TIE_TOL = 1e-9


def frozen_endpoints():
    with ZipFile(data.SOURCE) as archive:
        with archive.open("PIGT_daily/metadata/v3_weights.csv") as stream:
            table = pd.read_csv(stream)
    weights = table[table.model == "v3-ensemble"].set_index("target").loc[data.TARGETS]
    return weights.v3_weight.to_numpy() == 1


def verify_endpoints(split, endpoints, models):
    folder = data.SOURCE.parent / "predictions" / ("val" if split == "validation" else "test")
    a, h = [np.load(folder / name, mmap_mode="r", allow_pickle=False)
            for name in ("v3-ensemble.npy", "v3-ensemble-hybrid.npy")]
    for j in np.flatnonzero(endpoints):
        if not np.array_equal(a[:, :, j], h[:, :, j]):
            raise ValueError(f"Frozen forecasts differ for {split}/{data.TARGETS[j]}")
        if np.any(np.abs(models[HYB][:, j] - models[ENS][:, j]) > TIE_TOL):
            raise ValueError("Frozen daily losses exceed tolerance")


def sample_indices(n, block, rng, reps=REPS):
    """Rows are paired date draws. Only the final block can be partial."""
    if not 1 <= block <= n or reps < 2:
        raise ValueError("Invalid block length or replicate count")
    starts = rng.integers(0, n - block + 1, (reps, (n + block - 1) // block))
    return (starts[..., None] + np.arange(block)).reshape(reps, -1)[:, :n]


def paired_means(models, indices):
    """Use date multiplicities to avoid a replicate x day x model x target tensor."""
    reps, n = indices.shape
    counts = np.zeros((reps, n), dtype=float)
    np.add.at(counts, (np.arange(reps)[:, None], indices), 1)
    # Row zero holds the original estimate, followed by the bootstrap means.
    return {name: np.vstack((a.mean(axis=0), counts @ a / n))
            for name, a in models.items()}


def effects(candidate, reference, persistence):
    if not np.isfinite(reference).all() or (reference <= 0).any():
        raise ValueError("Reference MAE must be positive and finite in every draw")
    if not np.isfinite(candidate).all() or (candidate < 0).any():
        raise ValueError("Invalid candidate MAE")
    delta = reference - candidate
    relative = 100 * delta / reference
    c_skill = data.skill(candidate, persistence).mean(axis=-1)
    r_skill = data.skill(reference, persistence).mean(axis=-1)
    return delta, relative, c_skill, r_skill


def interval(values, prefix):
    draws = values[1:]
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {prefix: values[0], prefix + "_se": draws.std(axis=0, ddof=1),
            prefix + "_lower": lo, prefix + "_upper": hi,
            prefix + "_excludes_zero": (lo > 0) | (hi < 0)}


def analyze(splits, reps=REPS):
    endpoints = frozen_endpoints()
    rng = np.random.default_rng(SEED)
    targets, aggregates = [], []
    for split, bounds in data.RANGES.items():
        dates, models, _ = splits[split]
        data.validate_dates(dates, pd.date_range(*bounds).strftime("%Y-%m-%d"), split)
        verify_endpoints(split, endpoints, models)
        for name, a in models.items():
            data.validate_errors(a, name)
        for block in BLOCKS:
            draws = sample_indices(len(dates), block, rng, reps)
            means = paired_means(models, draws)
            for candidate, reference in PAIRS:
                key = dict(split=split, candidate=candidate, reference=reference, block_days=block)
                c, r = means[candidate], means[reference]
                absolute, relative, cs, rs = effects(c, r, means["persistence"])
                if (candidate, reference) == (HYB, ENS):
                    absolute[:, endpoints] = 0
                    relative[:, endpoints] = 0
                targets.append(pd.DataFrame(dict(
                    **key, target=data.TARGETS, unit=data.UNITS,
                    candidate_mae=c[0], reference_mae=r[0],
                    **interval(absolute, "absolute"), **interval(relative, "relative_pct"))))
                aggregates.append(dict(**key, candidate_skill_pct=cs[0],
                                       reference_skill_pct=rs[0], **interval(cs-rs, "difference_pp")))
    return pd.concat(targets, ignore_index=True), pd.DataFrame(aggregates)


def sensitivity(targets, aggregates):
    rows = []
    for table, metric in [(targets, "absolute"), (targets, "relative_pct"),
                          (aggregates, "difference_pp")]:
        keys = ["split", "candidate", "reference"]
        if metric != "difference_pp":
            keys.append("target")
        bounds = [metric + "_lower", metric + "_upper"]
        paired = table.pivot(index=keys, columns="block_days", values=bounds)
        if paired.isna().any().any():
            raise ValueError("Missing sensitivity interval")
        frame = paired.index.to_frame(index=False)
        frame["metric"] = metric
        for days in BLOCKS:
            lo, hi = [paired[col, days].to_numpy() for col in bounds]
            frame[f"lower_{days}"] = lo
            frame[f"upper_{days}"] = hi
            frame[f"direction_{days}"] = np.select(
                [lo > 0, hi < 0], ["positive", "negative"], default="includes_zero")
        frame["interpretation"] = np.where(frame.direction_7 == frame.direction_14,
                                           frame.direction_7, "changed")
        if "target" not in frame:
            frame["target"] = "aggregate"
        else:
            frozen = np.array(data.TARGETS)[frozen_endpoints()]
            ties = (frame.candidate == HYB) & (frame.reference == ENS) & frame.target.isin(frozen)
            frame.loc[ties, ["direction_7", "direction_14", "interpretation"]] = "structural_tie"
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def report(aggregates, changes):
    lines = ["# Paired moving-block bootstrap", "",
             "Positive values favor the candidate. All intervals are unadjusted 95% percentile intervals.",
             "Each split uses 5,000 paired draws per length. Overlapping blocks start uniformly with replacement, "
             "never wrap and are truncated after 118 dates. All models and targets share the draws. "
             "Seven days is primary and fourteen days checks sensitivity.", "",
             "Target effects are reference minus candidate MAE in physical units and as a percentage of reference MAE. "
             "Wind errors retain the audited shortest angular distance. Aggregate differences are candidate minus "
             "reference skill in percentage points, averaging eight target skills equally with persistence recomputed "
             "on every draw. Standard errors use the sample standard deviation of replicates.", ""]
    for split in data.RANGES:
        lines.extend([f"## {split.title()} aggregate skill differences (pp)", "",
                      "| Candidate | Reference | Estimate | 7-day CI | 14-day CI | Interpretation |",
                      "|---|---|---:|---:|---:|---|"])
        part = changes[changes.split == split]
        for row in part[part.target == "aggregate"].itertuples():
            estimate = aggregates.loc[(aggregates.split == split) &
                                      (aggregates.candidate == row.candidate) &
                                      (aggregates.reference == row.reference), "difference_pp"].iloc[0]
            lines.append(f"| {row.candidate} | {row.reference} | {estimate:+.3f} | "
                         f"[{row.lower_7:+.3f}, {row.upper_7:+.3f}] | "
                         f"[{row.lower_14:+.3f}, {row.upper_14:+.3f}] | {row.interpretation} |")
        lines.extend(["", "### Target intervals across both lengths", ""])
        for metric in ("absolute", "relative_pct"):
            subset = part[part.metric == metric]
            counts = subset.interpretation.value_counts()
            lines.append(f"- {metric} across 56 pairs and targets has " + ", ".join(
                f"{counts.get(k, 0)} {k}" for k in ("positive", "negative", "includes_zero", "structural_tie", "changed")) + ".")
            for row in subset[subset.interpretation == "changed"].itertuples():
                lines.append(f"  - {row.candidate} vs {row.reference}, {row.target} moves from "
                             f"{row.direction_7} to {row.direction_14}.")
        lines.append("")
    lines.extend(["## Milestone 5 correction", "",
                  "For hybrid versus ensemble, both splits and both lengths now use zero absolute and relative "
                  "effects, SEs and limits for SST, salinity, V current and wind speed. The frozen ensemble share "
                  "is one and node forecasts match exactly. Export residuals below 1e-9 caused a spurious negative "
                  "validation V-current interval and positive historical wind-speed interval at both lengths. "
                  "Sensitivity rows explicitly label all four structural ties. Milestone 4 already assigns p = 1. "
                  "Source losses, reported raw means and aggregate estimates remain unchanged.", "",
                  "## Interpretation limits", "",
                  "Historical test dates were previously examined. This retrospective analysis provides no "
                  "independent prospective confirmation. Validation informed checkpoint and blend selection. "
                  "Intervals condition on the available trained models and evaluated dates. Averaging daily errors "
                  "over seeds 7, 21 and 42 does not quantify uncertainty across future training runs. Ensemble and "
                  "hybrid losses come from their separate forecasts. Frozen blend endpoints can create exact ties.",
                  "", "Each split covers only 118 consecutive days. Nonstationarity and seasonal changes can weaken "
                  "block bootstrap assumptions. Non-circular blocks give boundary dates less representation. "
                  "No multiplicity adjustment or formal tests were performed. Interval directions are descriptive. "
                  "See [the audit](data_audit.md) for spatial coverage and provenance limitations.", ""])
    return "\n".join(lines)


def run(output=data.OUTPUT):
    start = perf_counter()
    splits, _ = data.load_daily()
    targets, aggregates = analyze(splits)
    changes = sensitivity(targets, aggregates)
    directory = output / "confidence_intervals"
    directory.mkdir(parents=True, exist_ok=True)
    (output / "comparisons").mkdir(parents=True, exist_ok=True)
    config = dict(source="results/phase4_handoff/PIGT_daily.zip", sha256=data.AUDITED_SHA,
                  loader="phase4_data.load_daily", comparisons=PAIRS, seed=SEED, replicates=REPS,
                  rng="numpy default_rng PCG64, one stream in split order then block order",
                  split_order=list(data.RANGES), ranges=data.RANGES, block_days=BLOCKS,
                  primary_days=7, confidence=0.95, method="unadjusted linear percentile",
                  sampling="Paired non-circular overlapping blocks with replacement, truncated to 118 days",
                  se_ddof=1, invalid_denominator="abort", numpy=np.__version__, pandas=pd.__version__)
    for path, frame in [(directory / "target_bootstrap_intervals.csv", targets),
                        (directory / "aggregate_bootstrap_intervals.csv", aggregates),
                        (output / "comparisons/block_length_sensitivity.csv", changes)]:
        frame.to_csv(path, index=False, lineterminator="\n")
        print(path.name, frame.shape)
    (directory / "bootstrap_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    (output / "bootstrap_summary.md").write_text(report(aggregates, changes), encoding="utf-8")
    print(f"Elapsed {perf_counter()-start:.3f} seconds")


if __name__ == "__main__":
    run()
