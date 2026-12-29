# Paired forecast assessment

Each sampled origin uses the Phase 8 outer fold's direct PIGT models, with identical ocean inputs, static fields, calendar, graph, normalization and checkpoint. Only the three atmospheric channels change. Each history contributes a single forecast origin. All 12,225 nodes are scored at T+1, T+3, T+5 and T+7 against subsequent archived CMEMS ocean and ERA5 atmospheric fields. These are model-derived references. Independent in situ validation is absent.

The common persistence forecast holds the last archived eight-channel field constant for both arms. For each target, pool absolute errors across nodes and sampled dates, divide by matched persistence MAE, subtract from one and multiply by 100. Average equally over targets. This weights sampled dates equally, unlike the equal-fold full benchmark. Direction residuals use the shortest signed arc. Pool squared errors before taking the RMSE root. Higher skill is better.

| Lead | ERA5 % | GFS % | Change in points [95%] | ERA5 / GFS % without salinity |
|---|---:|---:|---|---|
| T+1 | 9.473 | 8.261 | −1.212 [−3.964, 1.803] | 7.107 / 5.789 |
| T+3 | 5.617 | 5.368 | −0.249 [−1.846, 0.760] | 5.203 / 4.986 |
| T+5 | 18.263 | 19.415 | +1.152 [0.206, 2.382] | 20.141 / 21.458 |
| T+7 | 18.598 | 19.083 | +0.485 [−0.247, 1.258] | 20.606 / 21.222 |

![Paired change by horizon](evidence/skill.svg)

Intervals are paired percentile summaries over 10,000 draws resampling three whole origins with replacement per season. Each block retains the full history, verification dates, all nodes, both arms and all horizons. The sampled origin spacing prevents overlapping verification blocks. With three blocks per stratum, rare conditions and residual weather dependence make these intervals exploratory. There is no within-season significance claim or adjustment for multiple endpoints. No correction was tuned.

T+5 is the only interval excluding zero. The other results cannot establish equivalence. The mean of four horizon skills shifted from 1.22 to 0.56% in winter, 14.16 to 13.08% before the monsoon, 1.77 to 3.94% during the southwest monsoon and 18.51 to 18.22% after the monsoon. Seasonal estimates depend strongly on the three selected origins and their persistence errors.

There were 21 negative waves with ERA5 and 13 with GFS, all on forecasts anchored on 26 May or 29 November. No other sampled flags occurred. Preview clipping reduced the affected origin/lead spatial wave MAE by at most 0.000173 m. This small sample does not justify promoting the preview.

[Raw and preview losses by origin](evidence/skill.csv) · [All target/lead errors](evidence/targets.csv) · [Seasonal forecasts](evidence/seasonal_targets.csv) · [Seasonal skill](evidence/seasonal_skill.csv) · [Physical counts](evidence/physical.csv) · [Timing](evidence/timing.csv) · [Aggregate and clipping scores](evidence/aggregate.csv)

The displayed aggregate uses raw predictions. Preview clipping floors only negative wind speeds and wave heights. Against nonnegative references this cannot increase their absolute or squared error, but it changes the distribution and can bias estimates of calm conditions. Abstention trades coverage for safety. No independent data establish a replacement policy. Historical replay stays available by explicit selection.
