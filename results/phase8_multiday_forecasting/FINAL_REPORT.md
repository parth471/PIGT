# Phase 8 · Direct and recursive multi-day ocean forecasts

**Direct PIGT v3 is the leading eight-target candidate at T+3, T+5 and T+7 on this retrospective benchmark.** The clearest benefit is at T+7, where it gains 11.10 percentage points over recursive PIGT and lowers all eight target MAEs. The T+3 gain over recursion is uncertain. Selecting a single operational model still requires fresh validation and physical safeguards.

## Design and scope

Configuration B, training seed 42, seven observed history days, 12,225 sites, 97,800 directed edges. Daily origins use the end of valid day t. The first lead reuses the frozen one-day models. Recursion advances all eight predicted dynamic fields for seven steps, carrying static geography and advancing deterministic calendar features. Direct T+3, T+5 and T+7 use separate same-fold, T+1-initialized neural fits and separate full-row Ridge solutions. Persistence repeats the last observed grid. Direct learning uses the original loss normalization, including one-day change scales and the soft physical penalty.

| Fold | Train / inner / outer origins | Outer issues | T+7 valid dates |
|---|---:|---|---|
| F1 | 363 / 43 / 115 | 2023-12-31 to 2024-04-23 | Jan 7 to Apr 30 |
| F2 | 484 / 43 / 117 | 2024-04-30 to 2024-08-24 | May 7 to Aug 31 |
| F3 | 607 / 43 / 116 | 2024-08-31 to 2024-12-24 | Sep 7 to Dec 31 |

All models share these 348 origins, nodes, targets and masks. Each lead covers 4,254,300 node-days. For every split all labels fall inside its boundaries. Input history may extend into the preceding period. Excluding six late origins per fold keeps all leads within the split. This changes T+1 support from the full 366-day Phase 5 reference. The frozen one-step fits and initializations used six more training and validation origins per fold than the direct fits. Comparisons measure the performance of these reuse strategies, with different training support. The issue-date match changes valid dates with lead. Days, training periods and multi-day windows overlap.

All 18 jobs used the same 30-epoch ceiling, patience six, batch four, learning rate 0.0015, AdamW weight decay 0.0001, plateau schedule and gradient norm limit 1. PIGT accumulated two microbatches. Only the earliest minimum of inner loss selected weights. Outer export followed completion of every job. See [training records](training_summary.csv), [queue](queue.json) and [origin manifest](origins.csv).

## Forecast skill

Daily equal-node MAE is averaged within fold. RMSE takes the root after averaging squared error over dates and nodes within each fold. The separate mean_daily_rmse matches the Phase 7 convention. Wind-direction residuals wrap to ±180°. For each target and fold calculate 100 × (1 − MAE / Persistence MAE), then average equally over targets and folds. The supplementary cosine-latitude summaries use a different spatial estimand. Derived current metrics are outside the aggregate.

Each cell shows percentage skill for **all eight / seven excluding salinity**. T+1 is one shared reference per family. R means recursive and D direct.

| Strategy | T+1 | T+3 | T+5 | T+7 |
|---|---:|---:|---:|---:|
| Persistence | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Ridge R | 7.06 / 6.88 | 5.40 / 6.05 | 8.48 / 9.48 | 10.64 / 11.78 |
| Ridge D | shared | 5.52 / 6.19 | 9.08 / 10.15 | 11.96 / 13.24 |
| STGCN R | 8.80 / 9.19 | 6.93 / 8.47 | 9.93 / 12.11 | 12.52 / 15.03 |
| STGCN D | shared | 7.02 / 7.93 | 10.85 / 11.93 | 13.21 / 14.55 |
| PIGT R | 11.13 / 8.37 | 8.17 / 6.67 | 6.75 / 7.38 | 4.11 / 6.93 |
| PIGT D | shared | 9.25 / 8.53 | 13.10 / 13.63 | 15.21 / 16.27 |

![Skill by horizon](evaluation_7/skill.png)

At T+1, excluding salinity changes the leader from PIGT to STGCN. At longer horizons direct PIGT retains the highest seven-target point estimate. At T+3 its margin over recursive STGCN is just 0.064 points (95% interval −1.87 to 1.72). At T+5 the margin is 1.52 (0.52 to 3.20), and at T+7 it is 1.24 (−0.65 to 3.43). Avoid claims of universal superiority. Direct STGCN loses seven-target skill relative to its own recursion at every longer lead.

T+7 direct PIGT eight-target skill is 14.38%, 14.09% and 17.16% by fold versus 8.66%, 1.62% and 2.05% recursively. Its cosine-weighted macro skill is 15.21%. See [all fold scores](evaluation_7/aggregate.csv).

## Target-specific evidence

Lowest macro MAE by target. These rankings reflect point estimates. See [winners and runners-up](evaluation_7/winners.csv) for MAE and RMSE and [full metrics](evaluation_7/targets.csv) for all folds and leads.

| Target | T+1 | T+3 | T+5 | T+7 |
|---|---|---|---|---|
| SST | PIGT | PIGT D | PIGT D | PIGT D |
| Salinity | PIGT | PIGT R | PIGT D | PIGT D |
| Eastward current | STGCN | STGCN D | PIGT D | Ridge D |
| Northward current | STGCN | STGCN D | Ridge D | PIGT D |
| Wave height | STGCN | STGCN D | STGCN D | PIGT D |
| Wind speed | STGCN | STGCN R | STGCN R | PIGT D |
| Wind direction | STGCN | STGCN R | STGCN R | Ridge D |
| Pressure | STGCN | Ridge R | PIGT D | STGCN D |

| PIGT target | Shared T+1 MAE | T+7 R MAE | T+7 D MAE | T+7 D RMSE | T+7 D skill |
|---|---:|---:|---:|---:|---:|
| SST °C | 0.0915 | 0.3687 | 0.3048 | 0.4121 | 16.65% |
| Salinity 1e-3 | 0.1055 | 0.5771 | 0.4795 | 0.7177 | 7.77% |
| u m/s | 0.0698 | 0.1743 | 0.1490 | 0.2007 | 8.80% |
| v m/s | 0.0706 | 0.1771 | 0.1525 | 0.2047 | 9.02% |
| SWH m | 0.1613 | 0.3920 | 0.3551 | 0.4689 | 21.51% |
| Wind m/s | 0.9344 | 1.7765 | 1.6728 | 2.1139 | 25.32% |
| Direction ° | 16.6703 | 38.1292 | 36.7152 | 54.0132 | 17.42% |
| Pressure hPa | 0.7077 | 1.8396 | 1.7273 | 2.1931 | 15.16% |

Direct prediction reduces accumulation at T+5 and T+7 for every PIGT target by point estimate. Absolute errors still grow from T+1 to T+7. For example, direct salinity MAE grows by 0.3740 while recursive MAE grows by 0.4715. Its T+7 relative skill recovers from −15.64% recursively to +7.77% directly. At T+3 direct salinity is worse by 0.0173 (95% interval 0.0132 to 0.0236), and direct wind speed is worse by 0.0453 m/s with an interval crossing zero. At T+7 seven of eight MAE savings have marginal intervals above zero. The direction saving of 1.41° spans −0.44° to 3.14°.

![Absolute errors](evaluation_7/errors.png)

## Uncertainty and paired comparisons

Resample paired contiguous issue-day blocks with replacement within each fold, keeping nodes, leads, models and targets together. Truncate the last block to preserve sample count. Recompute fold ratios and macro means for 10,000 draws, seed 42. These 95% percentile intervals describe date sampling with fixed model fits. They omit training-seed variation. The three folds share history, and one year cannot capture independent seasonal variability.

| Direct PIGT advantage in percentage points | T+3 | T+5 | T+7 |
|---|---:|---:|---:|
| Over recursive PIGT | 1.07 [−1.33, 3.25] | 6.35 [4.52, 8.43] | 11.10 [8.49, 13.54] |
| Over direct STGCN | 2.22 [0.37, 3.80] | 2.25 [0.97, 3.47] | 2.00 [0.40, 3.41] |
| Over direct Ridge | 3.72 [2.10, 6.04] | 4.02 [2.01, 7.34] | 3.25 [1.40, 5.98] |

![T+7 contrasts](evaluation_7/paired_t7.png)

For the six T+7 contrasts against those three comparators with and without salinity, [primary_t7.csv](evaluation_7/primary_t7.csv) includes approximate two-sided centered bootstrap tests with add-one correction and Holm adjustment. Five adjusted p-values fall below 0.05. The exception is direct STGCN without salinity, +1.72 [−0.15, 3.35], adjusted p=0.057. Treat other comparisons as exploratory. The T+7 all-target advantage over recursive PIGT spans [8.90, 13.45] with 7-day blocks and [8.44, 13.61] with 21-day blocks. Without salinity the direct STGCN contrast includes zero for all three lengths. See [all 2,520 paired rows](evaluation_7/paired.csv) and [same-family MAE savings](evaluation_7/strategy_comparison.csv). Shared T+1 rows are identities.

## Physical reliability

No clipping, masking away errors or replacing negative forecasts. Every forecast tensor was finite and wind angles were in [0,360). [Physical ranges](evaluation_7/physical_ranges.csv) gives extrema, violations and counts outside the historical training range. These excursions flag review, since natural extremes may also exceed past ranges. The most extreme recursive PIGT F3 T+7 wind and SWH predictions reach −20.49 m/s and −4.43 m. Negative u/v components express direction and are legitimate.

| PIGT strategy | T+3 negative SWH / wind | T+5 | T+7 |
|---|---:|---:|---:|
| Recursive | 103 / 368 | 5,483 / 6,122 | 25,877 / 26,041 |
| Direct | 162 / 2 | 880 / 73 | 13 / 0 |

On the identical 116 F3 T+7 origins, negative SWH drops from 25,399 to 12 and negative wind from 25,440 to zero. Residual negative waves reach −0.360 m on five dates. At T+5 F3 still has 879 negative waves and 73 negative wind values. T+3 across folds has more negative waves directly. Direct STGCN also has violations, including 730 waves and 725 winds at T+7. Recursive STGCN has none of these at the three longer leads. See [all counts](evaluation_7/flags.csv).

Current speed is hypot(u,v). Circular current heading uses the cross and dot products on observed speed ≥0.5 m/s, excluding undefined zero predictions. At T+7 the equal-fold mean speed MAE changes from 0.1616 to 0.1456 m/s and direction MAE from 29.20° to 23.29° for PIGT. See [current diagnostics](evaluation_7/diagnostics.csv).

## Cost, limitations and recommendation

The queue logged 187 epochs, 6,998.32 seconds for training passes and 292.75 seconds for validation. End-to-end timing from the monitor was 2 h 03 min 28 s including loading, selection and exports. STGCN consumed 1,519.67 epoch seconds, PIGT 5,771.97. Peak allocations were 0.726 GB and 2.014 GB, with 2.751 GB peak reserved in the shared process and 88°C maximum sampled temperature. Reservations include cached allocations. Each direct fit selects an independent checkpoint, increasing training and storage requirements. The [cost table](evaluation_7/inference_cost.csv) includes input construction and comparison with stored outputs, excluding model loading. Shared T+1 is counted once per family. Direct Ridge used one shared design per fold with separate unit-penalty solutions. F3 direct Ridge history records export time only after an earlier dependency race.

Recommend the shared PIGT T+1 weights and direct PIGT longer leads as the first eight-target research candidates. Retain STGCN for comparisons focused on seven targets and physical reliability. Direct Ridge is a lightweight benchmark, especially for T+7 wind direction. Avoid assembling a per-target ensemble from these outer winners without a new validation protocol. No architecture is approved for live service.

Only seed 42 and a previously examined 2024 evaluation year are available. No matched untouched post-2024 holdout exists. Publication, revision, ingestion and actual model issue times are unavailable. The retrospective origin assumes all same-day inputs can be assembled immediately and validation can finish by the first issue. Physical violations and cross-device tolerances require resolution. See [verification](verification_summary.json) and [handoff](PHASE9_HANDOFF.md).

### Replay timings and portability

Across all 348 origins the measured seconds for all requested leads were Persistence 2.21, Ridge recursive 50.17 and direct 31.59, STGCN recursive 58.77 and direct 41.30, PIGT recursive 111.05 and direct 67.83. Direct totals add the shared one-day benchmark once, including [Ridge T+1](evaluation_7/ridge_shared_t1.csv). The respective maximum neural allocations during replay were 624.2 MB for STGCN and 278.5 MB for PIGT. Runtime depends on device, batch size, cache and comparison overhead. Timing excludes release preparation.

All 28 CUDA sample rows matched exactly. CPU exceeded unchanged tolerances on 11 rows. Encoded features matched across devices and repeated CPU activations agreed. The first measured discrepancies appeared in model gradients and projections. See the [device trace](evaluation_7/portability.json) and handoff for acceptance checks.
