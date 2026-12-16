# PIGT Phase 4 | Statistical reliability of one-day ocean forecasts

## Executive summary

Ensembling provided the most consistent incremental gain on the 118 historical test dates. Compared with the mean loss of individual PIGT v3 runs, the ensemble gained **3.271 percentage points (pp)** of skill over persistence, improved all eight targets after Holm correction and won every date under the aggregate metric. Without salinity it gained **3.322 pp** and still won every date.

The hybrid had the highest observed skill (16.89%), followed by the ensemble (16.33%) and standalone PIGT v3 (13.06%). The additional 0.568 pp from Ridge blending was inconclusive. Six of seven original aggregate comparisons favored the candidate after correction. Only two retained that evidence when salinity was excluded. These are retrospective results conditional on the fitted models and dates.

## Objectives and design

We asked whether lower average errors were consistent across days and targets, whether ensembling and Ridge blending added measurable value, and how much the conclusions depended on salinity and temporal block length. We retained the seven prespecified candidate–reference pairs below. Rankings describe the evaluated forecasts and did not determine model selection.

### Dataset and experimental configuration

The daily record covers 1 November 2022 through 31 December 2024 in the Bay of Bengal domain (10–20° N, 80–90° E). Seven observed days precede each one-day forecast. Of 785 windows, 549 belong to training. Historical neural configurations record 542 reconstructed histories. Validation spans 10 May–4 September 2024 and historical test spans 5 September–31 December 2024, each with 118 consecutive dates. The rolling protocol can use earlier observations from the current split. We analyzed the two splits separately.

Each date contributes one spatial mean absolute error (MAE) per target over 12,204 common ocean nodes. Targets are SST (°C), salinity (1e-3 as supplied), U and V currents (m/s), significant wave height (m), wind speed (m/s), wind direction (degrees) and pressure (hPa). Direction uses shortest angular distance in [0, 180]. We did not pool physical MAEs across targets or treat nodes as independent replicates. See [Table 1](tables/table_01_target_mae.md) and [Table 9](tables/table_09_methods.md).

### Data integrity and provenance

The [audit](data_audit.md) records the handoff at Git revision `2d8bf86`, exported from `c30feb9`. All 121 payload checksums passed. The 32 date-by-target matrices were finite, nonnegative and aligned with the calendar. All 256 source column means and 128 applicable catalog cells agreed within 0.000002 target units. Archived errors take precedence over slightly different local Phase 2 seed exports. The audit checked PIGT forecasts and persistence against local targets. Ridge and neural baseline node forecasts were unavailable for independent reconstruction.

The [manifest](reproducibility_manifest.json) identifies source and output bytes. A full rerun reproduced all 26 CSV files, including the nine publication tables. The five pipelines read saved artifacts and performed no training, inference or blend selection.

### Models and comparison metric

Persistence repeats the latest observation. Ridge is the documented linear baseline fitted on sampled training node-days. GRU models recurrence, DLinear uses linear time-series decomposition and STGCN uses temporal and graph structure. PIGT v3 is the compact graph and transformer configuration without the inactive skip heads. For each standalone neural model we averaged daily losses over seeds 7, 21 and 42. The separately supplied ensemble averages forecasts with circular wind averaging. The hybrid combines the ensemble and Ridge using frozen, validation-selected target weights.

For target j, skill is 100 × (1 − mean model MAE / mean persistence MAE). Aggregate skill is the equal mean of those percentages. A positive comparison effect is candidate skill minus reference skill in pp. Target-specific improvement is reference MAE minus candidate MAE in physical units. Relative target reduction divides that improvement by reference MAE and multiplies by 100. It has a different denominator from persistence-relative skill.

## Historical forecasting performance

| Model | Eight-target skill | Without salinity | Rank before → after |
|---|---:|---:|---:|
| Persistence | 0.00% | 0.00% | 8 → 8 |
| Ridge | 9.16% | 9.21% | 6 → 6 |
| GRU | 9.60% | 9.88% | 5 → 4 |
| DLinear | 7.70% | 7.46% | 7 → 7 |
| STGCN | 10.04% | 9.64% | 4 → 5 |
| Standalone PIGT v3 | 13.06% | 9.97% | 3 → 3 |
| Ensemble | 16.33% | 13.29% | 2 → 2 |
| Hybrid | 16.89% | 13.94% | 1 → 1 |

[Figure 1](plots/figure_01_aggregate_skill.pdf) and [Table 2](tables/table_02_skill_ranks.md) show descriptive performance. All effects below were calculated before rounding.

## Paired moving-block bootstrap and hypothesis testing

For each split and block length we drew 5,000 sequences using seed 42. Overlapping contiguous blocks of length 7 (primary) or 14 (sensitivity) were sampled uniformly with replacement from valid starts, without wrapping. We concatenated blocks and truncated at 118 dates. Each draw used the same dates for every model, target, persistence and both target sets. Persistence means were recomputed within each draw for skill comparisons.

Intervals use the 2.5th and 97.5th percentiles. These are **marginal, unadjusted 95% intervals**. Standard errors are sample standard deviations of bootstrap estimates. For observed effect T and replicates T*, the approximate two-sided null-centered test uses (1 + count of |T* − T| ≥ |T|) / 5,001. The minimum attainable p is about 0.000200. A displayed minimum does not imply zero probability.

Holm–Bonferroni at 0.05 covers seven historical aggregate hypotheses and separately 56 target hypotheses. Absolute and relative presentations of the same MAE contrast count once. Structural ties remain in the family. Each split and block length has separate corrections. Validation is exploratory. Seven salinity-excluded contrasts form a separate sensitivity family per split and length. Benjamini–Hochberg results are exploratory only. We did not test the paired changes as another family.

## Aggregate confidence intervals and daily wins

Historical results with seven-day blocks. Each row names the candidate first. CIs and effects are in pp. Wins count days with lower normalized loss.

| Comparison | Effect | 95% CI | Holm p | Wins / 118 | Win rate [95% CI] |
|---|---:|---:|---:|---:|---:|
| Standalone vs STGCN | +3.015 | [1.762, 4.400] | 0.001400 | 87 | 73.7% [63.6, 82.2] |
| Standalone vs GRU | +3.454 | [2.128, 4.555] | 0.001400 | 93 | 78.8% [67.8, 89.0] |
| Standalone vs DLinear | +5.359 | [2.518, 7.836] | 0.001400 | 84 | 71.2% [60.2, 80.5] |
| Standalone vs Ridge | +3.895 | [1.995, 5.680] | 0.001400 | 81 | 68.6% [56.8, 79.7] |
| Ensemble vs standalone | +3.271 | [2.946, 3.690] | 0.001400 | 118 | 100% [100, 100] |
| Hybrid vs ensemble | +0.568 | [−0.200, 1.324] | 0.139172 | 62 | 52.5% [42.4, 61.9] |
| Hybrid vs STGCN | +6.854 | [5.790, 8.036] | 0.001400 | 110 | 93.2% [88.1, 97.5] |

Daily differences use fixed split-level mean persistence MAEs as target scales, then equal weighting. Ties within 1e-9 pp remain in the denominator and receive half credit in adjusted rates. No historical aggregate ties occurred. The all-win interval is degenerate because every available date was a win. It cannot bound future losses. Frequency does not quantify gain magnitude.

See [Figure 2](plots/figure_02_aggregate_forest.pdf), [Figure 4](plots/figure_04_daily_wins.pdf), [Figure 7](plots/figure_07_temporal_reliability.pdf), [Table 3](tables/table_03_aggregate_tests.md) and [Table 5](tables/table_05_daily_wins.md).

## Target-specific evidence and structural ties

Of 56 historical seven-day target contrasts, 21 favored the candidate after Holm correction, 31 had insufficient evidence and four were structural ties. None favored the reference after adjustment. All eight ensemble–standalone comparisons favored ensembling. Salinity favored standalone PIGT against all four baselines. Only significant wave height favored the hybrid over the ensemble after adjustment. [Figure 3](plots/figure_03_target_evidence.pdf) and [Table 4](tables/table_04_target_tests.md) give all outcomes.

For SST, salinity, V current and wind speed the frozen ensemble weight is 1 and hybrid and ensemble node forecasts match exactly in both splits. Daily export residuals below 1e-9 caused misleading negative validation V-current and positive historical wind-speed intervals. The [corrected bootstrap](bootstrap_summary.md) sets these four target effects, standard errors and interval bounds to zero at both block lengths. Their raw and adjusted p-values are 1. The original daily values, aggregate definitions and frozen weights remain intact.

## Salinity sensitivity

Removing salinity renormalizes weights to 1/7. The original effect equals the salinity skill gap divided by eight plus 7/8 of the reduced effect. The direct contribution is an arithmetic decomposition, not a causal estimate. Its share differs from the percentage lost upon reweighting.

| Comparison | Direct salinity share | Seven-target pp [95% CI] | Holm p | Win rate |
|---|---:|---:|---:|---:|
| Standalone vs STGCN | 90.5% | +0.327 [−1.121, 1.878] | 1.000000 | 52.5% |
| Standalone vs GRU | 97.6% | +0.095 [−1.366, 1.289] | 1.000000 | 55.9% |
| Standalone vs DLinear | 59.0% | +2.513 [−0.666, 5.191] | 0.430914 | 53.4% |
| Standalone vs Ridge | 82.9% | +0.762 [−1.287, 2.562] | 1.000000 | 51.7% |
| Ensemble vs standalone | 11.1% | +3.322 [2.963, 3.777] | 0.001400 | 100.0% |
| Hybrid vs ensemble | 0.0% | +0.649 [−0.228, 1.513] | 0.556689 | 52.5% |
| Hybrid vs STGCN | 45.1% | +4.298 [3.097, 5.664] | 0.001400 | 79.7% |

Salinity accounts for approximately **59.0%–97.6%** of standalone PIGT's original advantages. All four point estimates remain positive, but none retains adjusted evidence without salinity. The ensemble still wins 118 of 118 dates over standalone PIGT. Hybrid versus STGCN retains 62.7% of its original gain. Hybrid versus ensemble has no salinity gap, so its increase follows directly from reweighting.

See [Figures 5](plots/figure_05_salinity_forest.pdf) and [6](plots/figure_06_salinity_contribution.pdf), [Tables 6](tables/table_06_salinity_exclusion.md) and [7](tables/table_07_salinity_contribution.md), and [paired descriptive change intervals](confidence_intervals/salinity_bootstrap_intervals.csv).

## Block length, discussion and limitations

All aggregate Holm conclusions were consistent between seven and fourteen days within each split and target configuration. The historical reduced analysis favored the same two candidates at both lengths. The historical hybrid–STGCN wind-direction target changed from insufficient evidence to evidence favoring the hybrid (Holm p 0.326335 to 0.027994). We retain seven days as primary. See [Figure 8](plots/figure_08_block_sensitivity.pdf) and [Table 8](tables/table_08_block_sensitivity.md).

Validation informed checkpoint and weight selection. All seven validation aggregate tests on eight targets favored the candidate, including blending, which lacked adjusted historical evidence. Both periods were previously examined. Correction cannot undo selection bias. The short consecutive records, overlapping histories, seasonal shifts, potential nonstationarity and underrepresentation of boundary dates constrain block inference. Two lengths probe only part of this uncertainty.

The full-period completeness mask may favor well-observed locations. Spatial averaging can hide regional failures. Historical scaler coverage differs from the current builder, and the original conversion checkpoints are missing locally. See the [audit](data_audit.md) for details. Averaging errors over three fitted seeds does not estimate variability across future training runs. No independent prospective confirmation was performed.

## Conclusion and recommendations

Ensembling showed the most consistent incremental benefit across these targets and dates. The standalone baseline comparisons depend strongly on salinity. The hybrid led descriptively and retained a gain over STGCN without salinity, while the incremental value of Ridge blending remains uncertain. Failure to reject a difference cannot establish equivalence.

Before examining another period, freeze the forecast definitions, primary contrasts, target weights and evaluation protocol. Seek independent multi-season evaluation and investigate where salinity gains arise. Preserve baseline node forecasts to study regional failures and compare additional independent fits to quantify training variability. Study the operational value of blending against a prespecified minimum useful improvement. These are proposed questions only.

[Complete exhibit index](figure_table_index.md) · [Reproduction guide](README.md) · [Team handoff](HANDOFF.md)
