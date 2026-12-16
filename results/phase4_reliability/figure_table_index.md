# Historical figure and table index

All exhibits are retrospective and conditional on the evaluated dates and trained models. There is no independent prospective confirmation. PIGT v3 denotes standalone seed-average losses. Ensemble uses the three v3 forecasts. Hybrid blends that ensemble with Ridge. All confidence intervals are marginal and unadjusted. Positive improvements favor the first model. The 7-day analysis is primary. Holm tests use 0.05. pp means percentage points.

## Figure 1 — Compare model skill

[figure_01_aggregate_skill.png](plots/figure_01_aggregate_skill.png) · [figure_01_aggregate_skill.pdf](plots/figure_01_aggregate_skill.pdf) · [figure_01_aggregate_skill.svg](plots/figure_01_aggregate_skill.svg)

**Caption**  Historical skill relative to persistence with and without salinity.

**Sources**  `salinity_model_skill.csv`

**Finding**  The hybrid ranks first in both configurations. GRU passes STGCN without salinity.

**Limit**  Ranks are descriptive.

## Figure 2 — Estimate paired effects

[figure_02_aggregate_forest.png](plots/figure_02_aggregate_forest.png) · [figure_02_aggregate_forest.pdf](plots/figure_02_aggregate_forest.pdf) · [figure_02_aggregate_forest.svg](plots/figure_02_aggregate_forest.svg)

**Caption**  Eight-target skill differences with marginal 95% bootstrap intervals by block length.

**Sources**  `aggregate_bootstrap_intervals.csv`, `aggregate_significance.csv`

**Finding**  Holm favors the candidate in 6 of 7 comparisons. Evidence for an incremental gain from Ridge blending is insufficient.

**Limit**  Holm decisions are separate from interval coverage.

## Figure 5 — Evaluate salinity sensitivity

[figure_05_salinity_forest.png](plots/figure_05_salinity_forest.png) · [figure_05_salinity_forest.pdf](plots/figure_05_salinity_forest.pdf) · [figure_05_salinity_forest.svg](plots/figure_05_salinity_forest.svg)

**Caption**  Skill differences with marginal 95% intervals for both target sets using 7-day blocks.

**Sources**  `aggregate_bootstrap_intervals.csv`, `aggregate_significance.csv`, `salinity_bootstrap_intervals.csv`, `salinity_significance.csv`

**Finding**  Holm favors the candidate in 6 of 7 original comparisons and 2 without salinity. Standalone loses adjusted evidence against all conventional baselines.

**Limit**  Exclusion is a sensitivity analysis.

## Figure 3 — Locate target evidence

[figure_03_target_evidence.png](plots/figure_03_target_evidence.png) · [figure_03_target_evidence.pdf](plots/figure_03_target_evidence.pdf) · [figure_03_target_evidence.svg](plots/figure_03_target_evidence.svg)

**Caption**  Relative MAE reductions and Holm evidence by target using 7-day blocks.

**Sources**  `target_bootstrap_intervals.csv`, `target_significance.csv`

**Finding**  The ensemble improves all targets over standalone v3. Hybrid and ensemble tie on SST, salinity, V current and wind speed.

**Limit**  One family covers all targets and comparisons, including ties.

## Figure 4 — Compare daily consistency

[figure_04_daily_wins.png](plots/figure_04_daily_wins.png) · [figure_04_daily_wins.pdf](plots/figure_04_daily_wins.pdf) · [figure_04_daily_wins.svg](plots/figure_04_daily_wins.svg)

**Caption**  Candidate win percentages with 7-day block bootstrap 95% intervals under both target sets.

**Sources**  `win_rate_intervals.csv`, `salinity_daily_win_rates.csv`, `daily_win_rates.csv`

**Finding**  The ensemble beats standalone v3 on all 118 dates with either target set.

**Limit**  Win frequency does not measure effect size.

## Figure 6 — Decompose gains

[figure_06_salinity_contribution.png](plots/figure_06_salinity_contribution.png) · [figure_06_salinity_contribution.pdf](plots/figure_06_salinity_contribution.pdf) · [figure_06_salinity_contribution.svg](plots/figure_06_salinity_contribution.svg)

**Caption**  Direct salinity and other-target contributions to the original eight-target effect.

**Sources**  `salinity_sensitivity_comparisons.csv`

**Finding**  Salinity accounts for much of standalone PIGT’s advantage over conventional baselines.

**Limit**  The other seven contribute seven eighths of their renormalized effect.

## Figure 7 — Show temporal variation

[figure_07_temporal_reliability.png](plots/figure_07_temporal_reliability.png) · [figure_07_temporal_reliability.pdf](plots/figure_07_temporal_reliability.pdf) · [figure_07_temporal_reliability.svg](plots/figure_07_temporal_reliability.svg)

**Caption**  Daily eight-target differences normalized by split persistence means, with trailing seven-day means.

**Sources**  `test_daily_mae.csv`

**Finding**  The ensemble beats standalone v3 on all 118 dates.

**Limit**  Adjacent histories overlap and vertical scales differ.

## Figure 8 — Assess block choices

[figure_08_block_sensitivity.png](plots/figure_08_block_sensitivity.png) · [figure_08_block_sensitivity.pdf](plots/figure_08_block_sensitivity.pdf) · [figure_08_block_sensitivity.svg](plots/figure_08_block_sensitivity.svg)

**Caption**  Paired skill intervals and separate Holm decisions by block length and target set.

**Sources**  `aggregate_bootstrap_intervals.csv`, `aggregate_significance.csv`, `salinity_bootstrap_intervals.csv`, `salinity_significance.csv`

**Finding**  Aggregate decisions are stable at both lengths. Hybrid retains evidence over STGCN without salinity.

**Limit**  The two block lengths use the same observed dates.

## Table 1 — Compare physical errors

[table_01_target_mae.csv](tables/table_01_target_mae.csv) · [table_01_target_mae.md](tables/table_01_target_mae.md) · [table_01_target_mae.tex](tables/table_01_target_mae.tex)

**Caption**  Historical spatial MAE by model and target in the indicated units.

**Sources**  `descriptive_summary.csv`

**Finding**  Ensemble MAE is lower than standalone v3 on each target.

**Limit**  Wind direction uses shortest angular distance. Compare within units.

## Table 2 — Describe rankings

[table_02_skill_ranks.csv](tables/table_02_skill_ranks.csv) · [table_02_skill_ranks.md](tables/table_02_skill_ranks.md) · [table_02_skill_ranks.tex](tables/table_02_skill_ranks.tex)

**Caption**  Equal-weight persistence-relative skill and rank before and after salinity exclusion.

**Sources**  `salinity_model_skill.csv`

**Finding**  The hybrid ranks first in both configurations. GRU passes STGCN without salinity.

**Limit**  Rank changes do not establish differences.

## Table 3 — Quantify aggregate evidence

[table_03_aggregate_tests.csv](tables/table_03_aggregate_tests.csv) · [table_03_aggregate_tests.md](tables/table_03_aggregate_tests.md) · [table_03_aggregate_tests.tex](tables/table_03_aggregate_tests.tex)

**Caption**  Original aggregate effects in percentage points with 7-day block marginal 95% intervals and paired tests.

**Sources**  `aggregate_bootstrap_intervals.csv`, `aggregate_significance.csv`

**Finding**  Evidence for an incremental gain from Ridge blending is insufficient.

**Limit**  Holm covers seven aggregate tests.

## Table 4 — Report target tests

[table_04_target_tests.csv](tables/table_04_target_tests.csv) · [table_04_target_tests.md](tables/table_04_target_tests.md) · [table_04_target_tests.tex](tables/table_04_target_tests.tex)

**Caption**  Absolute and relative MAE improvements with primary 7-day Holm decisions.

**Sources**  `target_bootstrap_intervals.csv`, `target_significance.csv`

**Finding**  The ensemble improves all targets over standalone v3. Hybrid and ensemble tie on SST, salinity, V current and wind speed.

**Limit**  Only equality of mean MAE is tested per target and pair.

## Table 5 — Report daily wins

[table_05_daily_wins.csv](tables/table_05_daily_wins.csv) · [table_05_daily_wins.md](tables/table_05_daily_wins.md) · [table_05_daily_wins.tex](tables/table_05_daily_wins.tex)

**Caption**  Daily win counts and marginal 95% win intervals using 7-day blocks.

**Sources**  `win_rate_intervals.csv`, `salinity_daily_win_rates.csv`, `daily_win_rates.csv`

**Finding**  The ensemble beats standalone v3 on all 118 dates with either target set.

**Limit**  All dates, including ties, remain in the denominator.

## Table 6 — Compare reduced effects

[table_06_salinity_exclusion.csv](tables/table_06_salinity_exclusion.csv) · [table_06_salinity_exclusion.md](tables/table_06_salinity_exclusion.md) · [table_06_salinity_exclusion.tex](tables/table_06_salinity_exclusion.tex)

**Caption**  Seven-target effects with marginal 95% intervals and adjusted tests using 7-day blocks.

**Sources**  `salinity_sensitivity_comparisons.csv`, `salinity_bootstrap_intervals.csv`, `salinity_significance.csv`

**Finding**  Holm favors the candidate in 6 of 7 original comparisons and 2 without salinity.

**Limit**  The reduced family is separate from the original family.

## Table 7 — Attribute original effects

[table_07_salinity_contribution.csv](tables/table_07_salinity_contribution.csv) · [table_07_salinity_contribution.md](tables/table_07_salinity_contribution.md) · [table_07_salinity_contribution.tex](tables/table_07_salinity_contribution.tex)

**Caption**  Weighted components in percentage points, salinity share and retained gain after exclusion.

**Sources**  `salinity_sensitivity_comparisons.csv`

**Finding**  Salinity accounts for much of standalone PIGT’s advantage over conventional baselines.

**Limit**  Renormalization can raise retention above 100%.

## Table 8 — Check robustness

[table_08_block_sensitivity.csv](tables/table_08_block_sensitivity.csv) · [table_08_block_sensitivity.md](tables/table_08_block_sensitivity.md) · [table_08_block_sensitivity.tex](tables/table_08_block_sensitivity.tex)

**Caption**  Aggregate differences and marginal 95% intervals by target count and block length in days.

**Sources**  `aggregate_bootstrap_intervals.csv`, `aggregate_significance.csv`, `salinity_bootstrap_intervals.csv`, `salinity_significance.csv`

**Finding**  Holm favors the candidate in 6 of 7 original comparisons and 2 without salinity.

**Limit**  Each block length has a separate Holm family.

## Table 9 — Document the experiment

[table_09_methods.csv](tables/table_09_methods.csv) · [table_09_methods.md](tables/table_09_methods.md) · [table_09_methods.tex](tables/table_09_methods.tex)

**Caption**  Historical evaluation protocol and paired inference settings.

**Sources**  `test_daily_mae.csv`, bootstrap_config.json, significance_config.json, metadata.json

**Finding**  Paired draws preserve shared dates across models and targets.

**Limit**  No uncertainty over future training runs is estimated.
