# Phase 7 verification at 8c0ebc7

**PARTIAL PASS** · 16 passed, 1 failed claim, 4 blocked evidence checks. See verification_summary.json for the counting unit. The numerical release passes. Proceed with retrospective Phase 8 preparation. Correct the claims and reconcile the missing report before paper submission.

## Evidence and execution

git log -7 --oneline --decorate shows fd38dbc → 0157f47 → e6f5d9b → 8c0ebc7 on phase7_improvements at its local origin ref. git diff --name-status e6f5d9b HEAD shows eight additions only. The sole tracked local diff was .gitignore (Git blob 12bf76521216dbdca69bbd97cce54e22e71c4d4e). No training, source edits or remote operations. The original report was absent from the workspace search for Phase 7 files and documents. The supplied claims are the comparison targets. See report_discrepancies.csv.

Run the three commands in reproduction_manifest.json in order from repository root. Use .venv because system Matplotlib failed with NumPy 2. run.py imports scripts/phase7_reproduce.py with Agg, redirects OUT exclusively to rerun/ and records plot calls in run.json. Running the original CLI directly would write into the published tree. cuts.py independently fits quantiles and verify.py reads memory maps by month, checks hashes and computes all metrics. Successful computation times were 17.48, 5.54 and 18.35 seconds respectively, excluding environment startup. The first independent check exposed empty daily masks. Excluding those days reproduced the published denominators. The script requires NumPy and Matplotlib plus Python standard libraries. Audit adds pandas and Pillow. See artifact_inventory.csv for paths, sizes and SHA-256 including local external arrays. Git alone lacks these inputs. The original manifest lacks input hashes, so exact historical file identity cannot be proved.

Both tables match with no missing, duplicate, NaN or infinite entries. Keys, schemas, day and confusion counts agree exactly. Maximum absolute monthly differences were 5.33e-15 on rerun and 1.07e-14 independently. Rerun event scores matched exactly. Independent F1 differed by at most 1.12e-16. See metric_comparison.csv. All 144 plot points match the tables. Each 1620 by 810 image differs at 33 pixels confined to y=764–780 below the plot (Matplotlib 3.9.2 versus 3.10.9). Pressure is hPa. Add m/s for wind and currents and m for waves. Manifest fields match after excluding machine root and creation time.

## Scientific checks

Phase 5 B seed42 outer_evaluation predictions, truth, valid and dates cover Jan–Apr, May–Aug and Sep–Dec 2024 (121/123/122 days). All 4,474,350 node-days are supported per model. Labels equal data/phase5/B/daily.npy at graph indices. Persistence equals the preceding day within tolerance. All graph node orders match. best.pt matches frozen.json for PIGT v3 and STGCN in all folds. This checks integrity only. Inference replay remains a Phase 8 gate.

src/models/phase4_data.py and Phase 5 PREPROCESSING_REPORT.md specify SST °C, salinity 1e-3, eastward and northward currents m/s, significant wave height m, wind speed m/s, meteorological wind direction degrees and pressure hPa in channels 0–7. B averages four wind magnitudes and uses direction from mean components. The independent angular check uses sine/cosine for wind and cross/dot products for currents. Speed is hypot(u,v). Current angle requires observed speed ≥0.5 m/s. Shallow has 349 valid days, domain 366.

Domain continuous errors average nodes equally. Subregions normalize cos(latitude) daily over valid nodes. Depth ≤200 m, latitude <15° and longitude <85° define shallow, south and west with complementary partitions. Masks match graph static fields. RMSE averages daily spatial roots. It differs from a pooled root. regional_rankings.csv weights monthly means by valid days. monthly_rankings.csv gives all models, winner and top-two margin. wins.csv gives every ordered pair, ties and exceptions by region. Regions overlap across partition families.

| Domain monthly wins vs Persistence | PIGT | STGCN |
|---|---:|---:|
| Pressure MAE / RMSE |11 / 11|10 / 10|
| Wind speed MAE / RMSE |8 / 9|8 / 9|
| Wind angle MAE |7|10|
| Wave MAE / RMSE |9 / 9|10 / 10|
| Current speed MAE |12|12|
| Current angle MAE |11|12|
| SST MAE / RMSE |11 / 11|11 / 12|
| Salinity MAE / RMSE |12 / 12|10 / 12|

Wave MAE losses occurred in July, August and December. August's loss was 0.000368 m and November's win 0.000404 m. June current angle ranks STGCN 5.48184°, Persistence 5.56027°, PIGT 5.58790°. No practical tolerance or paired test supports interpreting these small gaps as consequential.

## Events and scope

cuts.json verifies all six fields and both tails at 90/95/97.5% against usable training labels from 2022-11-09 through 2023-11-12, 2024-03-12 and 2024-07-13 (369/490/613 days). Maximum difference zero. See src/models/phase6_events.py and fold_windows.csv. No evidence of threshold leakage. Training periods overlap and later training reuses earlier evaluation dates. These are dependent rolling evaluations.

event_checks.csv pools equal node-days with strict inequalities and binary region membership. Primary high/low SST support is 429108/150582. PIGT F1 is 0.931747/0.918373. High SST leads STGCN by only 0.000265. Precision, recall, F1, CSI, counts and regional F1 ranks are supplied for all levels. Undefined denominators remain blank. Compound means simultaneous high wind and waves and low pressure per Phase 6. At 95% there are 139651 positives. PIGT wind MAE on positives is 1.238 m/s, precision 0.706, recall 0.650, F1 0.677 and CSI 0.512. STGCN F1 is 0.678. This descriptive pooling differs from Phase 6 cosine-weighted endpoints.

analysis_coverage.csv separates released work from audit calculations. Sensitivities, compound scores and strata are audit supplements. strata.csv uses observed speed below 0.5 m/s versus at least 0.5, pooled equally. Calm wind has only 121 node-days. PIGT angle MAE is 83.45° calm and 16.58° otherwise. PIGT current speed MAE improves over Persistence for weak flow (0.06242 vs 0.07237 m/s) and worsens for strong flow (0.10486 vs 0.10299).

The script hardcodes indices, grid size, year, fold paths and threshold order. It checks truth shapes and unique date count but omits truth equality, node identity, valid.npy, exact calendar, threshold lineage and checkpoint checks. The audit covers those omissions for these inputs. event_scores can yield undefined F1 when both precision and recall are zero despite positive support. No released row is affected.

## Limits

Only seed42 directories exist under data/phase5. Phase 4 FINAL_REPORT.md averages historical seeds 7/21/42 under a different protocol. Phase 5 temporal_salinity_sensitivity.csv macro rows show PIGT vs STGCN skill 10.875% vs 8.846%, reversing to 8.133% vs 9.238% without salinity. These are archived aggregates. Phase 7 provides no new significance test. Phase 5 temporal_coverage.csv ends the matched grid in 2024. January 2025 Arabian Sea data are incompatible. LEAKAGE_AUDIT.md documents availability and revision risks. No matched publication, ingestion and actual issue ledger establishes real-time causality. Avoid independent holdout, universal superiority and operational claims.
