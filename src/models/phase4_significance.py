"""Phase 4 paired daily wins and centered moving-block tests."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

if __package__:
    from . import phase4_bootstrap as b
else:
    import phase4_bootstrap as b

data = b.data
TOL = b.TIE_TOL
ALPHA = 0.05
FAMILIES = {"aggregate": 7, "target": 56}
KEY = ["split", "candidate", "reference", "target"]
LABELS = data.TARGETS + ["aggregate"]
UNITS = data.UNITS + ["pp"]


def win_scores(delta, tol=TOL):
    if not np.isfinite(delta).all() or tol < 0:
        raise ValueError("Invalid daily difference or tolerance")
    wins = (delta > tol).astype(float)
    ties = (np.abs(delta) <= tol).astype(float)
    return wins, ties, wins + ties / 2


def centered_p(values):
    """First row is observed. Remaining rows are paired replicates."""
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite observed and bootstrap statistics")
    exceed = np.abs(values[1:] - values[0]) >= np.abs(values[0])
    return (1 + exceed.sum(axis=0)) / len(values)


def adjust(p):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability")
    order = np.argsort(p)
    ranked = p[order]
    n = len(p)
    holm = np.maximum.accumulate(ranked * np.arange(n, 0, -1))
    bh = np.minimum.accumulate((ranked * n / np.arange(1, n+1))[::-1])[::-1]
    inverse = np.argsort(order)
    return holm[inverse].clip(max=1), bh[inverse].clip(max=1)


def correct(frame):
    groups = []
    for (split, days, level), group in frame.groupby(["split", "block_days", "level"]):
        if len(group) != FAMILIES[level] or group.duplicated(KEY).any():
            raise ValueError("Incomplete or duplicated hypothesis family")
        g = group.copy()
        g["family"] = f"{split}_{days}_{level}"
        g["family_size"] = len(g)
        role = "exploratory_validation" if split == "validation" else (
            "primary" if level == "aggregate" else "secondary")
        g["role"] = role + ("_sensitivity" if days == 14 else "")
        g["holm_p"], g["exploratory_bh_p"] = adjust(g.raw_p)
        g["exploratory_bh_reject"] = g.exploratory_bh_p <= ALPHA
        g["holm_reject"] = g.holm_p <= ALPHA
        g["conclusion"] = np.select(
            [g.structural_tie, g.holm_reject & (g.effect > 0), g.holm_reject & (g.effect < 0)],
            ["Structural tie", "Adjusted evidence favoring candidate",
             "Adjusted evidence favoring reference"],
            default="Insufficient adjusted evidence of a difference")
        groups.append(g)
    return pd.concat(groups, ignore_index=True)


def daily_stats(key, delta, structural):
    wins, ties, adjusted = win_scores(delta)
    if np.any(np.abs(delta[:, structural]) > TOL):
        raise ValueError("Frozen endpoint differs from ensemble")
    losses = 1 - wins - ties
    frame = pd.DataFrame(dict(**key, days=len(delta), candidate_wins=wins.sum(0).astype(int),
        reference_wins=losses.sum(0).astype(int), ties=ties.sum(0).astype(int),
        candidate_win_pct=100*wins.mean(0), reference_win_pct=100*losses.mean(0),
        tie_pct=100*ties.mean(0), tie_adjusted_win_pct=100*adjusted.mean(0),
        median_improvement=np.median(delta, axis=0), mean_improvement=delta.mean(0),
        exact_ties=(delta == 0).sum(0), ties_at_1e_12=(np.abs(delta) <= 1e-12).sum(0),
        max_abs_difference=np.abs(delta).max(0)))
    return frame, {"candidate": wins, "reference": losses, "tie_adjusted": adjusted}


def analyze():
    splits, _ = data.load_daily()
    endpoints = np.r_[b.frozen_endpoints(), False]
    rng = np.random.default_rng(b.SEED)
    daily, rates, tests = [], [], []
    for split, (dates, models, _) in splits.items():
        b.verify_endpoints(split, endpoints[:-1], models)
        persistence = models["persistence"].mean(0)
        if np.any(persistence <= 0):
            raise ValueError("Invalid persistence denominator")
        pairs = []
        for c, r in b.PAIRS:
            diff = models[r] - models[c]
            delta = np.column_stack((diff, 100*(diff/persistence).mean(1)))
            structural = endpoints & ((c, r) == (b.HYB, b.ENS))
            key = dict(split=split, candidate=c, reference=r, target=LABELS,
                       unit=UNITS, structural_tie=structural)
            summary, scores = daily_stats(key, delta, structural)
            daily.append(summary)
            pairs.append((key, scores))
        for days in b.BLOCKS:
            indices = b.sample_indices(len(dates), days, rng)
            # Build the date counts only once for all losses and daily win scores.
            arrays = dict(models)
            for i, (_, scores) in enumerate(pairs):
                arrays.update({(i, name): a for name, a in scores.items()})
            means = b.paired_means(arrays, indices)
            for i, (key, scores) in enumerate(pairs):
                bounds = {}
                for name in scores:
                    ci = b.interval(100*means[i, name], name)
                    for suffix in ("", "_lower", "_upper"):
                        bounds[name+"_win_pct"+suffix] = ci[name+suffix]
                rates.append(pd.DataFrame(dict(**key, block_days=days, **bounds)))
                absolute, _, cs, rs = b.effects(means[key["candidate"]],
                                               means[key["reference"]], means["persistence"])
                values = np.column_stack((absolute, cs-rs))
                values[:, key["structural_tie"]] = 0
                p = centered_p(values)
                p[key["structural_tie"]] = 1
                tests.append(pd.DataFrame(dict(**key, block_days=days, effect=values[0],
                    raw_p=p, level=["target"]*8+["aggregate"])))
    results = correct(pd.concat(tests, ignore_index=True))
    cols = KEY + ["unit", "effect", "raw_p", "holm_p", "conclusion"]
    short, long = [results.loc[results.block_days == n, cols] for n in b.BLOCKS]
    sensitivity = short.merge(long.drop(columns=["unit", "effect"]), on=KEY,
                              suffixes=("_7", "_14"), validate="one_to_one")
    sensitivity["consistent"] = sensitivity.conclusion_7 == sensitivity.conclusion_14
    return (pd.concat(daily, ignore_index=True), pd.concat(rates, ignore_index=True),
            results[results.level == "target"], results[results.level == "aggregate"], sensitivity)


def report(daily, rates, targets, aggregates, sensitivity):
    lines = ["# Daily wins and paired tests", "",
        "Positive effects favor the candidate. Daily wins use lower MAE with absolute tie tolerance "
        "1e-9 in target units or percentage points (pp). All 118 days count. Adjusted wins give ties "
        "half credit. Aggregate daily improvements average eight percentage differences scaled by fixed "
        "split persistence means. This avoids mixing physical units. Frequency and magnitude answer different questions.",
        "", "Unadjusted 95% percentile win intervals use the same paired draws as Milestone 3. "
        "The effect test uses mean reference minus candidate MAE per target, preserving circular wind errors. "
        "Aggregate skill differences recompute persistence on every draw. For each statistic T the two-sided "
        "approximate p-value is (1 + count of |T* − T| ≥ |T|) / 5001. Resolution is 1/5001. "
        "Each draw samples overlapping non-circular blocks with replacement and truncates to 118 dates.",
        "", "Holm controls each family at 0.05. Seven historical 7-day aggregate tests are primary and "
        "56 target tests secondary. Validation is exploratory. Each split, level and block length has "
        "its own correction. Fourteen days checks sensitivity. BH columns are exploratory only. "
        "Intervals are marginal. Insufficient evidence does not establish equivalence.", ""]
    for split in data.RANGES:
        lines += [f"## {split.title()} aggregate results", "",
                  "| Candidate | Reference | Effect pp | Win % [7-day CI] | Raw / Holm 7 | Raw / Holm 14 |",
                  "|---|---|---:|---:|---:|---:|"]
        subset = sensitivity[sensitivity.split == split]
        for x in subset[subset.target == "aggregate"].itertuples():
            w = rates[(rates.split == split) & (rates.block_days == 7) &
                      (rates.candidate == x.candidate) & (rates.reference == x.reference) &
                      (rates.target == "aggregate")].iloc[0]
            lines.append(f"| {x.candidate} | {x.reference} | {x.effect:+.3f} | "
                         f"{w.candidate_win_pct:.1f} [{w.candidate_win_pct_lower:.1f}, "
                         f"{w.candidate_win_pct_upper:.1f}] | {x.raw_p_7:.6f} / {x.holm_p_7:.6f} | "
                         f"{x.raw_p_14:.6f} / {x.holm_p_14:.6f} |")
        lines += ["", "### Target conclusions by block length", ""]
        for n in b.BLOCKS:
            part = targets[(targets.split == split) & (targets.block_days == n)]
            lines.append(f"**{n} days**")
            lines.append("")
            for conclusion, group in part.groupby("conclusion"):
                lines.append(f"- {conclusion} ({len(group)})")
                for (c, r), rows in group.groupby(["candidate", "reference"]):
                    lines.append(f"  - {c} vs {r} — {', '.join(rows.target)}")
            lines.append("")
        lines.append(f"{sum(~subset.consistent)} of 63 Holm conclusions changed with block length.")
        for x in subset[~subset.consistent].itertuples():
            lines.append(f"- {x.candidate} vs {x.reference}, {x.target} moved from "
                         f"{x.conclusion_7} (Holm p = {x.holm_p_7:.6f}) to "
                         f"{x.conclusion_14} (Holm p = {x.holm_p_14:.6f}).")
        for days in b.BLOCKS:
            agg = aggregates[(aggregates.split == split) & (aggregates.block_days == days)]
            target = targets[(targets.split == split) & (targets.block_days == days)]
            lines.append(f"- At {days} days Holm rejects {agg.holm_reject.sum()} of 7 aggregate nulls. "
                         f"Exploratory BH rejects {target.exploratory_bh_reject.sum()} of 56 target nulls.")
            for x in agg[~agg.holm_reject].itertuples():
                lines.append(f"  - {x.candidate} vs {x.reference} has insufficient adjusted evidence.")
        lines.append("")
    changed = (daily.exact_ties != daily.ties).sum()
    lines += [f"Exact equality and 1e-9 tolerance differed in {changed} daily summary rows. "
              "Hybrid versus ensemble structural ties require both a frozen ensemble share of one and exact "
              "node forecast equality. Exported V-current and wind-speed daily MAEs differ by up to "
              "5.48e-10 despite identical forecasts. This motivated the tolerance. Raw daily summaries retain "
              "those residuals. Verified target effects are set to zero with p = 1 in every family.", "",
              "## Limits", "",
              "Historical results are retrospective. Correction cannot remove selection bias. Validation "
              "informed model selection. No independent prospective confirmation has been performed. "
              "Inference conditions on these trained models and dates. Seed averaging does not measure "
              "future training variability. Only 118 consecutive days per split are available. Approximate "
              "block inference assumes blocks capture dependence and that the series is sufficiently stable. "
              "Seasonality, nonstationarity and underrepresentation of boundary dates may affect results. "
              "The [audit](data_audit.md) and [bootstrap limitations](bootstrap_summary.md) still apply.", ""]
    return "\n".join(lines)


def run(output=data.OUTPUT):
    start = perf_counter()
    frames = analyze()
    comp = output / "comparisons"
    ci = output / "confidence_intervals"
    for folder in (comp, ci):
        folder.mkdir(parents=True, exist_ok=True)
    paths = [comp/"daily_win_rates.csv", ci/"win_rate_intervals.csv", comp/"target_significance.csv",
             comp/"aggregate_significance.csv", comp/"significance_sensitivity.csv"]
    for path, frame in zip(paths, frames):
        frame.to_csv(path, index=False, lineterminator="\n")
        print(path.name, frame.shape)
    config = dict(comparisons=b.PAIRS, seed=b.SEED, replicates=b.REPS, blocks=b.BLOCKS,
        split_order=list(data.RANGES), alpha=ALPHA, tie_atol=TOL, sensitivity_atol=[0, 1e-12],
        structural_check="Exact ensemble and hybrid node equality at weight one, daily residual <= 1e-9",
        source_sha256=data.AUDITED_SHA, weights="PIGT_daily/metadata/v3_weights.csv",
        family_sizes_per_split_and_length=FAMILIES, correction="Holm", exploratory="BH",
        bootstrap="confidence_intervals/bootstrap_config.json", win_ci="95% marginal percentile",
        test="two-sided centered paired moving-block, (1 + exceedances)/(B + 1)",
        primary="test 7-day aggregate", secondary="test 7-day targets",
        validation="exploratory", sensitivity="14-day separately corrected")
    (comp/"significance_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    (output/"significance_summary.md").write_text(report(*frames), encoding="utf-8")
    print(f"Elapsed {perf_counter()-start:.3f} seconds")


if __name__ == "__main__":
    run()
