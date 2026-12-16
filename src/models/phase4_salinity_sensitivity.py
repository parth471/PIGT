"""Evaluation-only salinity sensitivity using the original paired draws."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

if __package__:
    from . import phase4_significance as sig
else:
    import phase4_significance as sig

b = sig.b
data = b.data
KEEP = np.array(data.TARGETS) != "salinity"
SAL = data.TARGETS.index("salinity")
KEY = ["split", "candidate", "reference"]


def retained(original, reduced):
    """A fraction of a positive gain is undefined for zero or negative baselines."""
    return 100 * reduced / original if original > 0 else np.nan


def model_skills(split, models):
    base = models["persistence"].mean(0)
    rows = []
    for name in data.HISTORICAL:
        skills = data.skill(models[name].mean(0), base)
        rows.append(dict(split=split, model=name, skill_8_pct=skills.mean(),
                         skill_7_pct=skills[KEEP].mean(), salinity_skill_pct=skills[SAL],
                         salinity_contribution_pp=skills[SAL]/len(skills)))
    table = pd.DataFrame(rows)
    table["change_pp"] = table.skill_7_pct - table.skill_8_pct
    for n in (8, 7):
        table[f"rank_{n}"] = table[f"skill_{n}_pct"].rank(ascending=False, method="min").astype(int)
    return table


def paired_effects(means, c, r):
    """Both configurations slice the same full-sample and resampled mean rows."""
    def difference(mask):
        _, _, cs, rs = b.effects(means[c][:, mask], means[r][:, mask],
                                 means["persistence"][:, mask])
        return cs - rs
    return difference(slice(None)), difference(KEEP)


def daily_scores(models, c, r):
    scale = models["persistence"].mean(0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid split-level persistence")
    daily = 100 * (models[r] - models[c]) / scale
    return sig.win_scores(daily.mean(1)), sig.win_scores(daily[:, KEEP].mean(1))


def win_summary(key, scores, boot):
    (old, _, old_adj), (wins, ties, adj) = scores
    row = dict(**key, days=len(wins), wins=int(wins.sum()), ties=int(ties.sum()),
               losses=int(len(wins)-wins.sum()-ties.sum()), original_win_pct=100*old.mean(),
               original_adjusted_pct=100*old_adj.mean(), win_change_pp=100*(wins-old).mean(),
               adjusted_change_pp=100*(adj-old_adj).mean())
    for j, metric in enumerate(("win_pct", "tie_adjusted_pct")):
        ci = b.interval(100*boot[:, j], metric)
        for suffix in ("", "_lower", "_upper"):
            row[metric+suffix] = ci[metric+suffix]
    return row


def analyze():
    splits, _ = data.load_daily()
    rng = np.random.default_rng(b.SEED)
    skills, comparisons, intervals, tests, wins = [], [], [], [], []
    for split in data.RANGES:
        dates, models, _ = splits[split]
        table = model_skills(split, models)
        skills.append(table)
        sal = table.set_index("model").salinity_contribution_pp
        scores = {pair: daily_scores(models, *pair) for pair in b.PAIRS}
        arrays = dict(models)
        for pair, (_, (w, _, adj)) in scores.items():
            arrays[pair] = np.column_stack((w, adj))
        for days in b.BLOCKS:
            indices = b.sample_indices(len(dates), days, rng)
            means = b.paired_means(arrays, indices)
            for c, r in b.PAIRS:
                pair = dict(split=split, candidate=c, reference=r)
                key = dict(**pair, block_days=days)
                full, reduced = paired_effects(means, c, r)
                change = reduced - full
                if days == b.BLOCKS[0]:
                    contribution = sal[c] - sal[r]
                    comparisons.append(dict(**pair, effect_8_pp=full[0], effect_7_pp=reduced[0],
                        change_pp=change[0], salinity_contribution_pp=contribution,
                        salinity_share_pct=retained(full[0], contribution),
                        retained_pct=retained(full[0], reduced[0]),
                        direction_changed=np.sign(full[0]) != np.sign(reduced[0])))
                intervals.append(dict(**key, **b.interval(full, "effect_8_pp"),
                    **b.interval(reduced, "effect_7_pp"), **b.interval(change, "change_pp")))
                tests.append(dict(**key, target="aggregate", level="aggregate", unit="pp",
                                  structural_tie=False, effect=reduced[0], raw_p=sig.centered_p(reduced)))
                wins.append(win_summary(key, scores[c, r], means[c, r]))
    results = sig.correct(pd.DataFrame(tests))
    results["family"] = "without_salinity_" + results.family
    results["role"] = np.where(results.split == "test", "retrospective_sensitivity",
                               "exploratory_validation_sensitivity")
    results["consistent_across_blocks"] = results.groupby(KEY).conclusion.transform("nunique") == 1
    return (pd.concat(skills, ignore_index=True), pd.DataFrame(comparisons), results,
            pd.DataFrame(wins), pd.DataFrame(intervals))


def report(skills, comparisons, results, wins, intervals):
    lines = ["# Salinity sensitivity", "",
        "These are evaluation-only comparisons. Positive effects favor the candidate. All changes are seven "
        "minus eight targets in percentage points (pp). Salinity contributes its persistence-relative skill "
        "divided by eight. For a pair, the full effect equals this contribution difference plus 7/8 of the "
        "reduced effect. Removing salinity therefore also reweights the remaining targets. Retention and "
        "salinity share are undefined for nonpositive original gains.", "",
        "Both configurations share 5,000 paired non-circular moving-block draws per split and length, seed 42. "
        "Each draw recomputes persistence means. Daily wins instead use fixed split persistence means, tolerance "
        "1e-9 pp and half credit for ties in adjusted rates. All 95% percentile intervals are marginal. "
        "Change intervals are descriptive. Two-sided centered tests use (1 + exceedances)/5001. Holm at 0.05 "
        "covers seven reduced effects separately per split and length. These are sensitivity families. "
        "BH results are exploratory.", ""]
    combined = results.merge(intervals, on=KEY+["block_days"], validate="one_to_one")
    for split in data.RANGES:
        models = skills[skills.split == split]
        part = comparisons[comparisons.split == split]
        rows = combined[combined.split == split]
        lines += [f"## {split.title()}", ""]
        standalone = part[part.candidate == b.V3]
        supported = rows[(rows.candidate == b.V3) & rows.holm_reject & (rows.effect > 0)]
        lines += [f"Salinity accounts for {standalone.salinity_share_pct.min():.1f}% to "
                  f"{standalone.salinity_share_pct.max():.1f}% of standalone v3's original baseline gaps. "
                  f"Without it, {supported.reference.nunique()} of four baseline comparisons favor standalone "
                  "v3 after Holm correction at one or both lengths.", ""]
        for c, r in b.PAIRS[4:]:
            pair_rows = rows[(rows.candidate == c) & (rows.reference == r)]
            lines.append(f"- {c} vs {r} retains {pair_rows.effect.iloc[0]:+.3f} pp. "
                         f"Holm favors the candidate at {sum(pair_rows.holm_reject & (pair_rows.effect > 0))} "
                         "of two block lengths.")
        lines += ["", "A retained percentage above 100 can arise from reweighting alone. "
                  "The hybrid and ensemble have identical salinity forecasts, so the gap between them "
                  "scales by 8/7 when salinity is excluded.", ""]
        for n in (8, 7):
            lines.append(f"- {n} targets in descending descriptive skill order — " +
                         ", ".join(models.sort_values(f"rank_{n}").model))
        lines += ["", "| Candidate | Reference | 8 pp | 7 pp | Salinity pp | Retained % | Wins % (8 to 7) |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for x in part.itertuples():
            w = wins[(wins.split == split) & (wins.candidate == x.candidate) &
                     (wins.reference == x.reference)].iloc[0]
            lines.append(f"| {x.candidate} | {x.reference} | {x.effect_8_pp:+.3f} | {x.effect_7_pp:+.3f} | "
                         f"{x.salinity_contribution_pp:+.3f} | {x.retained_pct:.1f} | "
                         f"{w.original_win_pct:.1f} to {w.win_pct:.1f} |")
        lines += ["", "| Candidate | Reference | Days | Reduced CI | Change CI | Raw p | Holm p | Conclusion |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for x in rows.itertuples():
            lines.append(f"| {x.candidate} | {x.reference} | {x.block_days} | "
                         f"[{x.effect_7_pp_lower:+.3f}, {x.effect_7_pp_upper:+.3f}] | "
                         f"[{x.change_pp_lower:+.3f}, {x.change_pp_upper:+.3f}] | "
                         f"{x.raw_p:.6f} | {x.holm_p:.6f} | {x.conclusion} |")
        lines += ["", f"{sum(~rows.consistent_across_blocks)//2} of seven adjusted conclusions changed "
                  "between 7-day and 14-day blocks.", ""]
    lines += ["## Prior corrections and limitations", "",
              "The [bootstrap correction](bootstrap_summary.md) verifies frozen hybrid endpoints against node "
              "forecasts. Only derived target contrasts and sensitivity labels were corrected. Original daily "
              "losses and aggregate definitions were preserved.", "",
              "Historical results are retrospective. Validation informed selection. Adjustment cannot remove "
              "selection bias or provide independent prospective confirmation. Inference conditions on existing "
              "models and 118 consecutive dates per split. Seed averages do not quantify future training variation. "
              "Block inference is approximate and sensitive to temporal dependence, seasonality, nonstationarity "
              "and boundary representation. A non-rejection does not establish equivalence. Rankings are descriptive "
              "only. All [audit limitations](data_audit.md) and [testing limitations](significance_summary.md) apply.", ""]
    return "\n".join(lines)


def run(output=data.OUTPUT):
    start = perf_counter()
    frames = analyze()
    comp = output/"comparisons"
    ci = output/"confidence_intervals"
    for folder in (comp, ci):
        folder.mkdir(parents=True, exist_ok=True)
    names = ["model_skill", "sensitivity_comparisons", "significance", "daily_win_rates"]
    paths = [comp/f"salinity_{name}.csv" for name in names] + [ci/"salinity_bootstrap_intervals.csv"]
    for path, frame in zip(paths, frames):
        frame.to_csv(path, index=False, lineterminator="\n", na_rep="undefined")
        print(path.name, frame.shape)
    config = dict(source_sha256=data.AUDITED_SHA, original=data.TARGETS,
        retained=np.array(data.TARGETS)[KEEP].tolist(), weights=[1/8, 1/7], comparisons=b.PAIRS,
        split_order=list(data.RANGES), blocks=b.BLOCKS, replicates=b.REPS, seed=b.SEED,
        primary_block=7, alpha=sig.ALPHA, tie_tolerance_pp=sig.TOL,
        draws="Shared paired date indices across configurations, models, targets and persistence",
        intervals="95% percentile, descriptive paired changes (seven minus eight)",
        tests="Two-sided null-centered bootstrap with plus-one correction, Holm across 7 per split and block",
        role="Retrospective sensitivity only. Validation exploratory. BH exploratory.",
        retention="100 * reduced / original if original > 0, otherwise undefined")
    (comp/"salinity_sensitivity_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    (output/"salinity_sensitivity_summary.md").write_text(report(*frames), encoding="utf-8")
    print(f"Elapsed {perf_counter()-start:.3f} seconds")


if __name__ == "__main__":
    run()
