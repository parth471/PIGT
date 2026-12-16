"""Render historical Phase 4 exhibits from saved statistics only."""
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

if __package__:
    from . import phase4_bootstrap as b
else:
    import phase4_bootstrap as b

ROOT = b.data.OUTPUT
MODELS = list(b.data.HISTORICAL)
TARGETS = b.data.TARGETS
NAMES = ["Persistence", "Ridge", "GRU", "DLinear", "STGCN", "PIGT v3", "Ensemble", "Hybrid"]
LABEL = dict(zip(MODELS, NAMES))
PAIRS = [f"{LABEL[c]} vs {LABEL[r]}" for c, r in b.PAIRS]
T = ["SST", "Salinity", "U current", "V current", "Wave height", "Wind speed", "Wind direction", "Pressure"]
UNITS = ["°C", "1e-3", "m/s", "m/s", "m", "m/s", "degrees", "hPa"]
BLUE, GOLD, INK, GREY = "#00689D", "#B85200", "#172E42", "#53687A"
FIGS = ["aggregate_skill", "aggregate_forest", "target_evidence", "daily_wins",
        "salinity_forest", "salinity_contribution", "temporal_reliability", "block_sensitivity"]
TABLES = ["target_mae", "skill_ranks", "aggregate_tests", "target_tests", "daily_wins",
          "salinity_exclusion", "salinity_contribution", "block_sensitivity", "methods"]
FILES = dict(skill="salinity_model_skill", desc="descriptive_summary", daily="test_daily_mae",
             ci="aggregate_bootstrap_intervals", test="aggregate_significance",
             tci="target_bootstrap_intervals", target="target_significance",
             win="win_rate_intervals", reduced="salinity_daily_win_rates",
             sci="salinity_bootstrap_intervals", stest="salinity_significance",
             comp="salinity_sensitivity_comparisons", counts="daily_win_rates")
KEY = ["candidate", "reference"]
PP = "Candidate skill minus reference skill (percentage points)"
CONFIGS = ["All targets", "Without salinity"]
BLOCKS = ["7-day blocks", "14-day blocks"]
STATUS = ["Insufficient", "Candidate", "Reference", "Structural tie"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    frame = pd.read_csv(path)
    check(not frame.empty and not frame.isna().any().any()
          and np.isfinite(frame.select_dtypes("number")).all().all(), f"Invalid values in {path}")
    return frame.loc[frame.split == "test"].copy()


def ordered(frame, keys, order):
    indexed = frame.set_index(keys, verify_integrity=True)
    check(set(indexed.index) == set(order), f"Unexpected keys for {keys}")
    return indexed.loc[order].reset_index()


def evidence(frame):
    check(((frame.holm_p > 0) & (frame.holm_p <= 1) & (frame.raw_p > 0)).all()
          and ((frame.holm_p <= .05) == frame.holm_reject).all(), "Invalid adjusted p-values")
    return np.select([frame.structural_tie, frame.holm_reject & (frame.effect > 0),
                      frame.holm_reject & (frame.effect < 0)], [3, 1, 2], default=0)


def close(a, b):
    check(np.allclose(a, b, atol=1e-10, rtol=0), "Inconsistent source statistics")


def load(root=ROOT):
    paths = {p.stem: p for folder in ("comparisons", "daily_errors", "confidence_intervals")
             for p in (root/folder).glob("*.csv")}
    d = {k: read_csv(paths[name]) for k, name in FILES.items()}
    meta = json.loads((root/"daily_errors/metadata.json").read_text())
    cfg = json.loads((root/"confidence_intervals/bootstrap_config.json").read_text())
    sig = json.loads((root/"comparisons/significance_config.json").read_text())
    sal = json.loads((root/"comparisons/salinity_sensitivity_config.json").read_text())
    check(meta["target_order"] == TARGETS and cfg["comparisons"] == list(map(list, b.PAIRS))
          and cfg["block_days"] == [7, 14] and sig["alpha"] == sal["alpha"] == .05
          and cfg["replicates"] == sig["replicates"] == sal["replicates"]
          and sal["retained"] == [x for x in TARGETS if x != "salinity"], "Configuration mismatch")
    d["cfg"], d["sig"] = cfg, sig
    d["skill"] = ordered(d["skill"], "model", MODELS)
    d["comp"] = ordered(d["comp"], KEY, b.PAIRS)
    d["counts"] = ordered(d["counts"].query("target == 'aggregate'"), KEY, b.PAIRS)
    for key in ("ci", "test", "sci", "stest", "win", "reduced", "target", "tci"):
        df = d[key]
        if key == "win":
            df = df.query("target == 'aggregate'")
        specific = key in ("target", "tci")
        order = [(c, r, t) for c, r in b.PAIRS for t in TARGETS] if specific else b.PAIRS
        d[key] = {n: ordered(df[df.block_days == n], KEY+["target"] if specific else KEY, order)
                  for n in cfg["block_days"]}
    daily = d["daily"]
    check(daily.unit.equals(daily.target.map(meta["units"])) and (daily.mae >= 0).all(), "Invalid MAE")
    dates = pd.date_range(*cfg["ranges"]["test"])
    losses = daily.pivot(index="date", columns=["model", "target"], values="mae")
    check(losses.index.tolist() == dates.strftime("%Y-%m-%d").tolist()
          and losses.shape == (len(dates), len(MODELS)*len(TARGETS)), "Bad daily grid")
    a = {m: losses[m][TARGETS].to_numpy() for m in MODELS}
    base = a["persistence"].mean(0)
    mae = d["desc"].pivot(index="model", columns="target", values="mean_mae").loc[MODELS, TARGETS]
    close(mae, [a[m].mean(0) for m in MODELS])
    skill = b.data.skill(mae.to_numpy(), base)
    close(skill.mean(1), d["skill"].skill_8_pct)
    close(np.delete(skill, TARGETS.index("salinity"), axis=1).mean(1), d["skill"].skill_7_pct)
    d["mae"] = mae
    d["series"] = pd.DataFrame({name: (100*(a[r]-a[c])/base).mean(1)
                                for name, (c, r) in zip(PAIRS, b.PAIRS)}, index=dates)
    comp = d["comp"]
    close(d["series"].mean(), comp.effect_8_pp)
    close(comp.effect_8_pp, comp.salinity_contribution_pp + 7*comp.effect_7_pp/8)
    for n in cfg["block_days"]:
        for k in ("target", "test", "stest"):
            d[k][n]["code"] = evidence(d[k][n])
        tc, ts = d["tci"][n], d["target"][n]
        ties = ts.structural_tie
        expected = (ts.candidate == b.HYB) & (ts.reference == b.ENS) & ts.target.isin(
            ["sst", "salinity", "v_current", "wind_speed"])
        check(ties.equals(expected) and (ts.holm_p[ties] == 1).all(), "Structural tie mismatch")
        close(tc.absolute, ts.effect)
        close(tc.loc[ties, ["relative_pct", "relative_pct_lower", "relative_pct_upper",
                            "absolute_lower", "absolute_upper"]], 0)
        close(tc.relative_pct, 100*tc.absolute/tc.reference_mae)
        for k, col, test in [("ci", "difference_pp", "test"), ("sci", "effect_7_pp", "stest")]:
            frame = d[k][n]
            close(frame[col], d[test][n].effect)
            close(frame[col], comp.effect_8_pp if k == "ci" else comp.effect_7_pp)
            check((frame[col+"_lower"] <= frame[col+"_upper"]).all(), "Inverted interval")
        close(d["win"][n].candidate_win_pct, d["counts"].candidate_win_pct)
        close(d["win"][n].candidate_win_pct, d["reduced"][n].original_win_pct)
    return d


def bounds(frame, col):
    return frame[[col, col+"_lower", col+"_upper"]].to_numpy()


def effect(d, n, reduced=False):
    k, col, test = ("sci", "effect_7_pp", "stest") if reduced else ("ci", "difference_pp", "test")
    return bounds(d[k][n], col), d[test][n]


def canvas(title, subtitle, note, height=6.4, cols=1, rows=1):
    fig, ax = plt.subplots(rows, cols, figsize=(11, height), sharex=rows > 1)
    fig.subplots_adjust(left=.238, right=.96, top=1-1.23/height, bottom=1.06/height, wspace=.12, hspace=.54)
    fig.text(.035, 1-.34/height, title, fontsize=17, weight="bold")
    fig.text(.035, 1-.63/height, subtitle, fontsize=10, color=GREY)
    fig.text(.035, .19/height, note, fontsize=9, color=GREY)
    return fig, ax


def axis(ax, labels, xlabel, ref=0):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_xlabel(xlabel, labelpad=7)
    ax.grid(axis="x", color="#E2E8EC")
    ax.set_axisbelow(True)
    ax.axvline(ref, color=GREY, ls="--", lw=1)
    ax.tick_params(axis="y", length=0, pad=9)


def legend(fig, labels, y=.86):
    handles = [Line2D([], [], color=c, marker=m, lw=1.6, label=l)
               for l, c, m in zip(labels, [BLUE, GOLD], ["o", "s"])]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.48, y), ncol=2, frameon=False)


def forest(ax, entries, labels=True, win=False):
    axis(ax, PAIRS if labels else [""]*7, "Candidate wins (% of dates)" if win else PP, 50 if win else 0)
    for i, (values, test) in enumerate(entries):
        y = np.arange(7) + (i-.5)*.36
        x, low, high = values.T
        color = [BLUE, GOLD][i]
        ax.hlines(y, low, high, color=color, lw=1.8)
        ax.plot(np.r_[low, high], np.tile(y, 2), "|", color=color)
        ax.scatter(x, y, s=38, marker=["o", "s"][i], color=color, zorder=3)
        if not win:
            for pos, code in zip(y, test.code):
                ax.text(1.035, pos, ["–", "C", "R"][code], transform=ax.get_yaxis_transform(),
                        color=color, ha="center", va="center", weight="bold", fontsize=9)
    if win:
        ax.set_xlim(30, 103)
    else:
        ax.text(1.035, 1.025, "Holm", transform=ax.transAxes, ha="center", fontsize=9)


def figures(d):
    fig, ax = canvas("Historical forecasting skill", "Equal-weight mean of target-specific skill relative to persistence",
                     "PIGT v3 uses seed-average losses. Ensemble averages forecasts. Hybrid combines the ensemble with Ridge.")
    axis(ax, NAMES, "Skill relative to persistence (%)")
    for i, col in enumerate(["skill_8_pct", "skill_7_pct"]):
        vals = d["skill"][col]
        y = np.arange(8)+(i-.5)*.38
        ax.barh(y, vals, height=.32, color=[BLUE, GOLD][i], label=CONFIGS[i], hatch=["", "//"][i], edgecolor="white")
        for pos, val in zip(y, vals):
            ax.text(val+.14, pos, f"{val:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, max(d["skill"].skill_8_pct)*1.12)
    fig.legend(loc="center", bbox_to_anchor=(.48,.86), ncol=2, frameon=False)
    yield 1, fig

    note = "Marginal, unadjusted 95% percentile intervals. Holm at 0.05 per family: C favors candidate, R favors reference, – insufficient evidence."
    for number, title, entries in [
        (2, "Aggregate skill differences", [effect(d, n) for n in (7, 14)]),
        (5, "Aggregate effects with and without salinity", [effect(d, 7, r) for r in (False, True)])]:
        fig, ax = canvas(title, "All eight targets  /  Positive values favor the first model" if number == 2 else
                         "7-day blocks  /  Standalone gains remain positive but lose adjusted evidence without salinity", note)
        fig.subplots_adjust(right=.915)
        forest(ax, entries)
        legend(fig, BLOCKS if number == 2 else CONFIGS)
        yield number, fig

    fig, ax = canvas("Relative MAE reduction by target", "7-day blocks  /  Positive percentages favor the first model. Holm correction covers all target comparisons.",
                     "C = candidate evidence     R = reference evidence     – = insufficient evidence     T = verified structural tie", 6.6)
    fig.subplots_adjust(left=.16, right=.98, top=.755, bottom=.105)
    codes = d["target"][7].code.to_numpy().reshape(7, 8).T
    vals = d["tci"][7].relative_pct.to_numpy().reshape(7, 8).T
    ax.set(xlim=(-.5, 6.5), ylim=(7.5, -.5))
    ax.set_xticks(range(7), [p.replace(" vs ", "\nvs ") for p in PAIRS], fontsize=9)
    ax.set_yticks(range(8), T)
    ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, length=0, pad=7)
    for (i,j), code in np.ndenumerate(codes):
        ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, linewidth=0,
                               facecolor=["#EDF2F6", BLUE, GOLD, "#D8CCE5"][code]))
        text = "0.00%  T" if code == 3 else f"{vals[i,j]:+.2f}%  {['–','C','R'][code]}"
        ax.text(j,i,text,ha="center",va="center",fontsize=9,color="white" if code in (1,2) else INK)
    for x in np.arange(.5, 7):
        ax.axvline(x,color="white")
        ax.axhline(x,color="white")
    yield 3, fig

    fig, ax = canvas("How often did the candidate win?", "7-day paired blocks  /  Dashed line marks equal win frequency",
                     "Intervals are marginal 95% bootstrap percentiles. Win frequency measures how often the candidate improves, not the size of a gain.")
    forest(ax, [(bounds(d[k][7], col), None) for k, col in
                [("win", "candidate_win_pct"), ("reduced", "win_pct")]], win=True)
    legend(fig, CONFIGS)
    yield 4, fig

    fig, ax = canvas("Where the original skill difference comes from", "Additive contributions under the original equal weighting of eight targets",
                     "The remaining targets contribute 7/8 of their renormalized effect. The salinity segment differs from the change after exclusion.")
    axis(ax, PAIRS, "Contribution to the original skill difference (percentage points)")
    comp = d["comp"]
    salt = comp.salinity_contribution_pp
    rest = 7*comp.effect_7_pp/8
    ax.barh(range(7), salt, .54, color=GOLD, label="Salinity (1/8)")
    ax.barh(range(7), rest, .54, left=np.where(rest*salt>=0, salt, 0), color=BLUE, label="Other targets (7/8)")
    ax.scatter(comp.effect_8_pp, range(7), marker="D", color=INK, label="Total", zorder=3)
    fig.legend(loc="center", bbox_to_anchor=(.49,.86), ncol=3, frameon=False)
    yield 6, fig

    fig, axes = canvas("Daily normalized skill differences", "All targets  /  Each daily difference uses the historical split mean persistence MAE for each target.",
                       "Actual target dates. The trailing mean starts on day seven. Panels use separate vertical scales in percentage points.", 9, rows=4)
    fig.subplots_adjust(left=.105, right=.97, top=.82, bottom=.11)
    for ax, i in zip(axes, (0,4,5,6)):
        series = d["series"][PAIRS[i]]
        ax.axhline(0, color=GREY, lw=1, ls="--")
        ax.plot(series, color=BLUE, lw=.9, marker=".", ms=3, label="Daily improvement")
        ax.plot(series.rolling(7).mean(), color=GOLD, lw=2.1, label="Trailing 7-day mean")
        ax.set_title(PAIRS[i], loc="left", fontsize=11, weight="bold")
        ax.set_ylabel("pp")
        ax.margins(x=.01)
    dates = series.index
    axes[-1].set_xticks(dates[(dates.day == 1) | (dates.day == 15) | dates.isin([dates[0], dates[-1]])])
    axes[-1].set_xlim(dates[0], dates[-1])
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].set_xlabel(f"Historical target dates ({series.index[0].year})")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5,1.28), ncol=2, frameon=False)
    yield 7, fig

    fig, axes = canvas("Block-length sensitivity across target sets", "Common horizontal scale  /  Holm decisions are separate for each target set and block length.", note, 7, cols=2)
    fig.subplots_adjust(right=.92, top=.78, wspace=.22)
    for i, ax in enumerate(axes):
        forest(ax, [effect(d,n,i) for n in (7,14)], labels=i == 0)
        ax.set_title(CONFIGS[i], fontsize=11, weight="bold")
        ax.set_xlabel("Skill difference (pp)")
    limits = [ax.get_xlim() for ax in axes]
    for ax in axes:
        ax.set_xlim(min(l[0] for l in limits), max(l[1] for l in limits))
    legend(fig, BLOCKS, .865)
    yield 8, fig

def tables(d):
    mae = d["mae"].T.copy()
    mae.columns = NAMES
    mae.index = T
    mae.insert(0, "Unit", UNITS)
    yield mae.rename_axis("Target").reset_index()
    m = d["skill"]
    yield pd.DataFrame({"Model": NAMES, "All (%)": m.skill_8_pct, "Rank (8)": m.rank_8,
                        "No salinity (%)": m.skill_7_pct, "Rank (7)": m.rank_7, "Change (pp)": m.change_pp})
    def tests(n, reduced):
        values, test = effect(d, n, reduced)
        return pd.DataFrame({"Comparison": PAIRS, "Effect (pp)": values[:,0], "Lower (pp)": values[:,1],
                             "Upper (pp)": values[:,2], "Raw p": test.raw_p, "Holm p": test.holm_p,
                             "Evidence": [STATUS[i] for i in test.code]})
    yield tests(7, False)
    target, ci = d["target"][7], d["tci"][7]
    yield pd.DataFrame({"Comparison": np.repeat(PAIRS,8), "Target": T*7, "Unit": UNITS*7,
                        "MAE gain": ci.absolute, "Reduction (%)": ci.relative_pct,
                        "Raw p": target.raw_p, "Holm p": target.holm_p, "Evidence": [STATUS[i] for i in target.code]})
    counts, reduced = d["counts"], d["reduced"][7]
    rows = []
    for size, frame, w, l, col in [(8, d["win"][7], counts.candidate_wins, counts.reference_wins, "candidate_win_pct"),
                                   (7, reduced, reduced.wins, reduced.losses, "win_pct")]:
        rows.append(pd.DataFrame({"Comparison": PAIRS, "Targets": size, "Wins": w, "Losses": l,
                                  "Ties": counts.ties if size == 8 else reduced.ties, "Win (%)": frame[col],
                                  "Lower (%)": frame[col+"_lower"], "Upper (%)": frame[col+"_upper"]}))
    yield pd.concat(rows, ignore_index=True)
    comp = d["comp"]
    table = tests(7, True)
    table.insert(1, "Original (pp)", comp.effect_8_pp)
    table["Change (pp)"] = comp.change_pp
    yield table
    yield pd.DataFrame({"Comparison": PAIRS, "Original (pp)": comp.effect_8_pp,
                        "Salinity (pp)": comp.salinity_contribution_pp, "Other seven (pp)": 7*comp.effect_7_pp/8,
                        "Salinity share (%)": comp.salinity_share_pct, "Retained (%)": comp.retained_pct})
    yield pd.concat([tests(n,r).assign(Targets=7 if r else 8, Days=n)
                     for r in (False,True) for n in (7,14)], ignore_index=True)
    cfg, sig = d["cfg"], d["sig"]
    yield pd.DataFrame(list({
        "Historical dates": " to ".join(cfg["ranges"]["test"]), "Days": str(len(d["series"])),
        "Models": ", ".join(NAMES), "Targets": ", ".join(T),
        "Standalone": "Mean daily losses across seeds 7, 21 and 42",
        "Skill": "Equal mean of target percentage gains over persistence",
        "Resampling": cfg["sampling"], "Replicates": str(cfg["replicates"]), "Seed": str(cfg["seed"]),
        "Block lengths (days)": str(cfg["block_days"]), "Confidence level": f'{100*cfg["confidence"]:.0f}%',
        "Interval": cfg["method"], "Test": sig["test"], "Adjustment": sig["correction"],
        "Alpha": str(sig["alpha"]), "Family sizes": ", ".join(
            f"{k} = {v}" for k,v in sig["family_sizes_per_split_and_length"].items()),
        "Daily tie tolerance": str(sig["tie_atol"]), "Scope": "Retrospective, conditional on fitted models and dates"
    }.items()), columns=["Setting", "Specification"])


def export_table(base, frame, caption):
    frame.to_csv(base.with_suffix(".csv"), index=False, lineterminator="\n")
    def fmt(k, x):
        if not isinstance(x, float):
            return str(x)
        if k.endswith(" p"):
            return f"{x:.6f}" if x >= 1e-6 else f"{x:.3g}"
        return f"{x:.4f}" if k == "MAE gain" or k in NAMES else f"{x:.3f}"
    rows = [list(frame)] + [[fmt(k,x) for k,x in zip(frame,row)] for row in frame.itertuples(index=False,name=None)]
    md = ["| "+" | ".join(row)+" |" for row in rows]
    md.insert(1, "|"+ "---|"*len(frame.columns))
    base.with_suffix(".md").write_text(caption+"\n\n"+"\n".join(md)+"\n", encoding="utf-8")
    def esc(s):
        return "".join({"%":r"\%", "_":r"\_", "&":r"\&", "°":r"$^\circ$",
                        "≥":r"$\geq$", "−":"-", "{":r"\{", "}":r"\}", "–":"--"}.get(c,c) for c in s)
    tex = ["% Requires booktabs and graphicx", r"\begin{table*}[htbp]", r"\centering",
           r"\caption{"+esc(caption)+"}", r"\label{tab:"+base.name+"}"]
    # Split the long target table into two self-contained panels.
    for offset in range(1,len(rows),28):
        tex += [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{"+"l"+"r"*(len(frame.columns)-1)+"}",
                r"\toprule", " & ".join(map(esc,rows[0]))+r" \\", r"\midrule"]
        tex += [" & ".join(map(esc,row))+r" \\" for row in rows[offset:offset+28]]
        tex += [r"\bottomrule", r"\end{tabular}}", r"\par\medskip"]
        if offset+28 < len(rows):
            tex += [r"\end{table*}", r"\begin{table*}[htbp]", r"\centering", r"\textit{"+esc(caption)+" (continued)}"]
    base.with_suffix(".tex").write_text("\n".join(tex+[r"\end{table*}", ""]), encoding="utf-8")


def entries(d):
    full, reduced = [int(d[k][7].holm_reject.sum()) for k in ("test","stest")]
    robust = f"Holm favors the candidate in {full} of {len(PAIRS)} original comparisons and {reduced} without salinity."
    wins = d["counts"].candidate_wins.iloc[4]
    target = "The ensemble improves all targets over standalone v3. Hybrid and ensemble tie on SST, salinity, V current and wind speed."
    blend = "Evidence for an incremental gain from Ridge blending is insufficient."
    dep = "Salinity accounts for much of standalone PIGT’s advantage over conventional baselines."
    win = f"The ensemble beats standalone v3 on all {wins} dates with either target set."
    rank = "The hybrid ranks first in both configurations. GRU passes STGCN without salinity."
    forest = "ci test"
    sens = "sci stest"
    rates = "win reduced counts"
    return [
        ("skill", "Compare model skill", "Historical skill relative to persistence with and without salinity.", rank, "Ranks are descriptive."),
        (forest, "Estimate paired effects", "Eight-target skill differences with marginal 95% bootstrap intervals by block length.", f"Holm favors the candidate in {full} of {len(PAIRS)} comparisons. "+blend, "Holm decisions are separate from interval coverage."),
        ("tci target", "Locate target evidence", "Relative MAE reductions and Holm evidence by target using 7-day blocks.", target, "One family covers all targets and comparisons, including ties."),
        (rates, "Compare daily consistency", "Candidate win percentages with 7-day block bootstrap 95% intervals under both target sets.", win, "Win frequency does not measure effect size."),
        (forest+" "+sens, "Evaluate salinity sensitivity", "Skill differences with marginal 95% intervals for both target sets using 7-day blocks.", robust+" Standalone loses adjusted evidence against all conventional baselines.", "Exclusion is a sensitivity analysis."),
        ("comp", "Decompose gains", "Direct salinity and other-target contributions to the original eight-target effect.", dep, "The other seven contribute seven eighths of their renormalized effect."),
        ("daily", "Show temporal variation", "Daily eight-target differences normalized by split persistence means, with trailing seven-day means.", win.split(" with either")[0]+".", "Adjacent histories overlap and vertical scales differ."),
        (forest+" "+sens, "Assess block choices", "Paired skill intervals and separate Holm decisions by block length and target set.", "Aggregate decisions are stable at both lengths. Hybrid retains evidence over STGCN without salinity.", "The two block lengths use the same observed dates."),
        ("desc", "Compare physical errors", "Historical spatial MAE by model and target in the indicated units.", "Ensemble MAE is lower than standalone v3 on each target.", "Wind direction uses shortest angular distance. Compare within units."),
        ("skill", "Describe rankings", "Equal-weight persistence-relative skill and rank before and after salinity exclusion.", rank, "Rank changes do not establish differences."),
        (forest, "Quantify aggregate evidence", "Original aggregate effects in percentage points with 7-day block marginal 95% intervals and paired tests.", blend, "Holm covers seven aggregate tests."),
        ("tci target", "Report target tests", "Absolute and relative MAE improvements with primary 7-day Holm decisions.", target, "Only equality of mean MAE is tested per target and pair."),
        (rates, "Report daily wins", "Daily win counts and marginal 95% win intervals using 7-day blocks.", win, "All dates, including ties, remain in the denominator."),
        ("comp "+sens, "Compare reduced effects", "Seven-target effects with marginal 95% intervals and adjusted tests using 7-day blocks.", robust, "The reduced family is separate from the original family."),
        ("comp", "Attribute original effects", "Weighted components in percentage points, salinity share and retained gain after exclusion.", dep, "Renormalization can raise retention above 100%."),
        (forest+" "+sens, "Check robustness", "Aggregate differences and marginal 95% intervals by target count and block length in days.", robust, "Each block length has a separate Holm family."),
        ("daily", "Document the experiment", "Historical evaluation protocol and paired inference settings.", "Paired draws preserve shared dates across models and targets.", "No uncertainty over future training runs is estimated.")]


def run(root=ROOT, output=ROOT):
    start = perf_counter()
    d = load(root)
    plots, tabs = output/"plots", output/"tables"
    for folder in (plots,tabs):
        folder.mkdir(parents=True, exist_ok=True)
    info = entries(d)
    index = ["# Historical figure and table index", "",
             "All exhibits are retrospective and conditional on the evaluated dates and trained models. "
             "There is no independent prospective confirmation. PIGT v3 denotes standalone seed-average losses. "
             "Ensemble uses the three v3 forecasts. Hybrid blends that ensemble with Ridge. "
             "All confidence intervals are marginal and unadjusted. Positive improvements favor the first model. "
             "The 7-day analysis is primary. Holm tests use 0.05. pp means percentage points.", ""]
    def register(i, name, isfig):
        kind, folder, suffixes = ("Figure", plots, ["png","pdf","svg"]) if isfig else ("Table", tabs, ["csv","md","tex"])
        base = folder/f"{kind.lower()}_{i:02d}_{name}"
        sources, purpose, caption, finding, limit = info[i-1 if isfig else i+7]
        links = " · ".join(f"[{base.name}.{ext}]({folder.name}/{base.name}.{ext})" for ext in suffixes)
        src = ", ".join(f"`{FILES[k]}.csv`" for k in sources.split())
        if not isfig and i == 9:
            src += ", bootstrap_config.json, significance_config.json, metadata.json"
        index.extend([f"## {kind} {i} — {purpose}", "", links, "", f"**Caption**  {caption}", "",
                      f"**Sources**  {src}", "", f"**Finding**  {finding}", "", f"**Limit**  {limit}", ""])
        return base, caption
    with plt.rc_context({"font.size":10, "text.color":INK, "axes.labelcolor":INK,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#B6C5CE","pdf.fonttype":42,"svg.fonttype":"none",
                         "svg.hashsalt":"pigt6","figure.facecolor":"white","axes.facecolor":"white"}):
        for i, fig in figures(d):
            base, _ = register(i, FIGS[i-1], True)
            for ext in ("png","pdf","svg"):
                metadata = {"CreationDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
                fig.savefig(base.with_suffix("."+ext), dpi=300, metadata=metadata, bbox_inches="tight", pad_inches=.18)
            plt.close(fig)
    for i, table in enumerate(tables(d),1):
        base, caption = register(i, TABLES[i-1], False)
        export_table(base, table, caption)
    (output/"figure_table_index.md").write_text("\n".join(index), encoding="utf-8")
    summary = ["# Historical publication exhibits", "", "[Figure and table index](figure_table_index.md)", "",
               "Figures include 300-DPI PNG and vector PDF and SVG. Tables include full precision CSV, Markdown "
               "and LaTeX fragments for booktabs and graphicx. All inputs come from saved Phase 4 results.", ""]
    summary += [f"- {info[i][3]}" for i in (4, 2, 3, 5, 7, 0)]
    summary += ["", blend_text(d), "", "Findings are retrospective and conditional on these dates and trained models. "
                "Holm adjustment does not remove selection bias. Short records, overlapping histories, seasonal variation "
                "and limited bootstrap resolution constrain interpretation. No prospective confirmation was performed. "
                "See the [audit](data_audit.md) and [salinity analysis](salinity_sensitivity_summary.md).", ""]
    (output/"visualization_summary.md").write_text("\n".join(summary),encoding="utf-8")
    print(f"Exported {len(FIGS)} figures and {len(TABLES)} tables in {perf_counter()-start:.2f} s")


def blend_text(d):
    row = d["test"][7].iloc[5]
    return f"Hybrid versus ensemble remains inconclusive (Holm p = {row.holm_p:.6f}). Failure to reject does not establish equivalence."


if __name__ == "__main__":
    run()
