# Phase 5 final report | Temporal generalization of standalone PIGT v3

**Main finding.** Across 366 next-day forecasts, eight-target skill was 11.10% for PIGT and 9.20% for STGCN. Removing salinity reversed their ranking (8.17% versus 9.45%). GRU reached 8.34% on the same seven fields. Only the gain over Persistence remained significant after exclusion.

## Design and leakage controls

The [19-item historical audit](LEAKAGE_AUDIT.md) found no confirmed direct use of future targets in the forecast path. Two-sided interpolation, late or revised products and prior test inspection limit the historical evidence. We therefore evaluated retrospective valid times. For target day t, histories cover t−7 through t−1. Observations may enter later histories as the origin advances. No outer scores informed checkpoint selection or tuning.

|Fold|Training targets from 8 Nov 2022 through|Usable training windows|Inner selection (49 days)|Outer evaluation in 2024|
|---|---|---:|---|---|
|F1|12 Nov 2023|369|13 Nov–31 Dec 2023|Jan–Apr|
|F2|12 Mar 2024|490|13 Mar–30 Apr 2024|May–Aug|
|F3|13 Jul 2024|613|14 Jul–31 Aug 2024|Sep–Dec|

The [frozen windows](fold_windows.csv) lose one nominal training window per fold to support checks. Earlier evaluation dates can enter later training or validation. Each fold fits feature, target and change statistics from its own observed training support. Feature fitting ends one day before the final training target. See [scaler moments](fold_scaler_metadata.csv) and [spatial support](fold_spatial_coverage.csv).

[Configuration B](PREPROCESSING_REPORT.md) aligns six raw products. Wind speed averages the magnitudes of four interpolated component pairs. Direction uses the daily vector mean and masks calm cases. Input gaps permit at most seven days of carry from actual observations, then same-day spatial means where available. Angular means use circular coordinates. Imputed inputs never become observed labels. This differs from legacy wind processing and spatial coverage.

## Eighteen frozen runs

Every fold includes Persistence, Ridge, GRU, DLinear, STGCN and standalone PIGT v3, seed 42. Persistence repeats the latest input. Ridge uses chronological float64 normal equations with 98 predictors, unit L2 penalty and an unpenalized intercept. GRU models recurrence, DLinear uses linear decomposition and STGCN uses spatial and temporal graph structure. The standalone graph transformer uses the frozen v3 architecture. See [baseline protocol](FULL_FOLD_BASELINE_PROTOCOL.md) and [v3 protocol](PIGT_TEMPORAL_TRAINING_PROTOCOL.md).

Neural models use float32 AdamW (initial learning rate 0.0015, weight decay 0.0001), gradient clipping at 1, plateau scheduling, 30 epochs maximum and patience six. Lowest inner loss selects the earliest tied checkpoint. The masked objective balances seven change-scaled linear fields and circular direction with a 0.05 negative wave-height and wind-speed penalty. Physical errors are measured after decoding. All results below use selected checkpoints.

Persistence, Ridge and DLinear used CPU. GRU, STGCN and PIGT used CUDA. On the RTX 3050 Ti Laptop GPU, PIGT accumulated two microbatches of two for effective batch four. Whole-group valid counts preserve field weighting, including partial groups. One optimizer step follows the accumulated gradients. [Engineering benchmarks](GRADIENT_ACCUMULATION_REPORT.md) inform memory feasibility. They do not establish identical stochastic trajectories. The [run ledger](computational_efficiency.csv) gives every best and final epoch, device, recovery record and measured timing window.

## Forecast evidence

Standalone PIGT v3 achieved the highest eight-target skill in each period. Its pooled margin over STGCN was 1.90 percentage points (pp). Salinity alone contributed 3.02 pp to this margin, outweighing a combined deficit on the other seven targets. The evidence supports a specific eight-target advantage for the recorded forecasts.

## Next-day MAE skill relative to Persistence (%)

|Model|Jan–Apr|May–Aug|Sep–Dec|Macro|Pooled|Pooled without salinity|
|---|---:|---:|---:|---:|---:|---:|
|Persistence|0|0|0|0|0|0|
|Ridge|3.83|7.96|9.46|7.08|7.46|7.31|
|GRU|4.71|7.73|10.69|7.71|7.97|8.34|
|DLinear|4.74|5.61|7.84|6.06|6.28|5.86|
|STGCN|7.56|8.05|10.93|8.85|9.20|9.45|
|PIGT v3|10.18|10.23|12.22|10.88|11.10|8.17|

![Fold performance](figures/figure_01.png)

PIGT's range was 2.04 pp. Its lead over STGCN narrowed from 2.62 to 2.18 to 1.29 pp. Seven-day adjusted p values were 0.0066, 0.1148 and 0.6797. PIGT cleared Holm correction against all five in F1, Persistence and DLinear in F2, and only Persistence in F3. Fourteen-day blocks gave the same full-target decisions. Omitting F1, F2 or F3 and pooling the remainder gave margins over STGCN of 1.55, 1.98 and 2.25 pp, respectively. Without salinity these became −1.77, −1.17 and −0.78 pp. These are descriptive deletions with checkpoints fixed. Season, training duration and data availability vary together.

## Pooled paired comparisons

Positive differences favor PIGT. Brackets show marginal 95% intervals in pp for seven-day blocks. Both p columns use Holm correction. Daily wins use all targets.

|Reference|Wins / 366|Eight targets|p|Without salinity|p|
|---|---:|---:|---:|---:|---:|
|Persistence|307|11.10 [9.06, 13.06]|0.0020|8.17 [5.79, 10.41]|0.0020|
|Ridge|251|3.64 [2.33, 5.16]|0.0020|0.86 [−0.58, 2.47]|0.5327|
|GRU|263|3.14 [2.14, 4.36]|0.0020|−0.17 [−1.27, 1.13]|0.7784|
|DLinear|245|4.82 [3.10, 6.64]|0.0020|2.31 [0.32, 4.31]|0.0896|
|STGCN|227|1.90 [0.95, 3.07]|0.0030|−1.27 [−2.37, −0.03]|0.0990|

Intervals can exclude zero while adjusted tests fail, as for DLinear and STGCN without salinity. All ten pooled decisions held with 14-day blocks (full-target adjusted p ≤ 0.005). Only Persistence remained significantly worse without salinity. Lack of significance does not demonstrate equivalence.

## PIGT pooled physical errors

|Field|MAE|RMSE|MAE skill (%)|
|---|---:|---:|---:|
|SST (°C)|0.0918|0.1317|14.16|
|Salinity (10⁻³)|0.1050|0.1886|31.63|
|East current (m/s)|0.0703|0.0950|13.29|
|North current (m/s)|0.0709|0.0958|13.34|
|Wave height (m)|0.1626|0.2281|5.38|
|Wind speed (m/s)|0.9422|1.2405|3.17|
|Wind direction (°)|16.5825|28.6992|−0.02|
|Pressure (hPa)|0.7103|0.9239|7.88|

Salinity supplied 3.95 of the 11.10 pp versus Persistence. Its advantage over STGCN was much more decisive because STGCN achieved only 7.48% salinity skill. SST and salinity MAE improved significantly over every reference. SST skill fell from 16.74% to 9.56%, while salinity ranged from 25.52% to 36.15%. Both currents improved over Persistence, Ridge and DLinear. STGCN had significantly lower north-current MAE (adjusted p 0.0288). All four fitted alternatives had lower pooled errors by MAE for waves, both wind fields and pressure. Direction was essentially tied with Persistence and its RMSE skill was −1.32%. Two pooled target decisions changed at 14 days. Pressure MAE improvement over Persistence became significant and the wind-speed RMSE disadvantage versus GRU lost significance.

## Audit and estimands

The two queue verifiers checked 18 experiment identities against source and plan hashes and all 360 listed files by SHA-256, including frozen best checkpoints. Baseline manifest digests match the PIGT plan. The [configuration](statistical_analysis_config.json) records all completion digests. Configuration B, seed 42, input hashes, target order and units matched the plans. Within each fold, inner and outer dates, truth, masks and geographic identifiers matched byte for byte across models. Node arrays also matched each fold graph. The 121, 123 and 122 outer dates span every day of leap year 2024 once. Each target has 4,474,350 valid node-days. Daily MAE and MSE recomputed from forecasts matched saved arrays exactly.

Wind errors use the absolute shortest arc, including before squaring. Pooling averages absolute or squared errors over valid node-days before taking RMSE or computing ratios. Complete support makes daily weighting equivalent. The program rejects changed support. Macro averages the three finished fold statistics equally, including RMSE and skill. Skill equals 100 times one minus model error divided by Persistence error. Aggregates average target MAE skills equally, renormalizing over seven for exclusion. Daily wins compare spatial MAEs, or mean normalized daily errors with fixed target Persistence denominators for the reported scope. Ties within 1e−9 receive half credit. Figure 5 uses fold denominators and restarts smoothing at boundaries.

Phase 4 routines generate 5,000 paired non-circular moving-block replicates per length with seed 42. Each draw samples contiguous days with replacement, truncating the last block to each fold size. All models and fields share dates. Pooled draws combine fold sums at fixed support before recomputing ratios. No blocks cross folds. Percentiles 2.5 and 97.5 give pointwise limits. Two-sided tests count absolute deviations from the observed effect at least as large as its absolute value, adding one to numerator and denominator. Physical effects subtract PIGT from reference error. Skill effects subtract reference from PIGT. Within each scope and block length, separate Holm families cover 40 target MAEs, 40 target RMSEs and 10 aggregate tests (five references times two target sets), alpha 0.05. The pooled seven-day aggregate family is primary. Other scopes and lengths assess sensitivity without global correction across families.

## Resource audit

Saved neural epoch seconds include inner validation and sum across consecutive completed epochs. PIGT selected epochs 27, 25 and 24 and reached 30 each time. F3 paused after epoch 27 and resumed there. Its final attempt of 846.13 s omits the first session. All 30 saved epochs total 3,701.86 s. Across folds PIGT recorded 7,737.45 s (128.96 min) versus 1,466.49 s for STGCN. These omit downtime and some setup and checkpoint overhead. No exact all-session wall total or projection is used. No other pause was logged. DLinear stopped early in all folds, GRU in F1 and STGCN in F3 (patience six).

Checkpoint scalar counts include biases and Ridge coefficients. PIGT has 27,481 parameters and peaked at 1,919.72 MiB allocated and 2,630 MiB reserved across recorded events and final attempts. CPU memory is not GPU allocation. Ridge timing covers startup to the last saved fitting batch. Inner export windows run from the last training record or startup to the final inner progress event. Outer windows run from there through runtime capture (33.64 s combined for PIGT). These measured differences include setup and I/O. Isolated inference and exact Ridge fit times were unavailable. Device differences limit efficiency comparisons.

## Scope and limitations

Tier B uses a single seed with no multi-seed uncertainty, ensemble or hybrid evaluation. Expanding training periods overlap. Folds do not provide independent training replicates. Intervals describe date variation conditional on fitted forecasts, with limited evidence about dependence beyond the chosen blocks. This retrospective valid-time exercise cannot establish operational availability or future performance. No untouched post-2024 temporal holdout exists. Configuration B uses fold-specific preprocessing, interpolated wind components before daily aggregation, and 12,225 nodes versus 12,204 historically. Differences from Phase 4 cannot be attributed solely to temporal generalization. No universal ranking follows.

See the [figure and table index](figure_table_index.md) and [reproduction notes](HANDOFF.md).
