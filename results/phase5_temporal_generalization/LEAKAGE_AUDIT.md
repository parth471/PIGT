# Phase 5, Milestone 1 | Temporal generalization and leakage audit

## Decision

Retain Phase 4 as a **retrospective, rolling one-day benchmark on the saved product definitions**. The checks found no confirmed direct future-target leakage in the historical forecasting path. They do not establish real-time feasibility, an untouched test period or an exact reconstruction of every original data vintage. The clearest prospective hazards are two-sided gap filling, delayed or revised inputs and repeated examination of the test period.

The [19-row findings register](leakage_findings.csv) gives repository paths and line numbers, evidence, severity, classification, historical impact and remediation for each item. The [coverage table](temporal_coverage.csv) distinguishes records from days and windows. [Provenance](data_provenance.json) records working-tree hashes, source identifiers, measured diagnostics and run histories. Severity reflects the risk to a claim or future evaluation, not a probability that future values entered fitting.

| Severity | IDs | Interpretation |
|---|---|---|
| Critical | None | No verified direct target contamination |
| High | L06, L08, L09, L16, L19 | Time interpolation, product availability and independent evaluation |
| Medium | L10, L14, L15, L17, L18 | Spatial eligibility, selection, wind definition and lineage |
| Low | L03, L04, L05, L07 | Historical reproducibility and first-day coverage |
| Informational | L01, L02, L11, L12, L13 | Checked chronology, input construction and baselines |

## Scope and evidence

Remote `origin/parth_phase4` and local HEAD matched `fd38dbc8abe85bf4e12b06a7a03ebf6bc5aa1146`. The tracked tree and index were clean before creating `parth_phase5` there. The Phase 4 manifest's `2d8bf86` is the earlier **input** commit. All 92 listed publication file hashes matched. No pipeline was rerun to fit, predict, interpolate a dataset or rebuild a graph. The audit reads saved files, tests support, computes summary diagnostics and probes competing historical formulas.

Reviewed the [Phase 1 ablations](../phase1_ablations/README.md), [Phase 2 forecast generation](../phase2_pigt_v3/README.md), [Phase 3 baseline protocol](../phase3_baselines/README.md), [forecast audit](../research/README.md), Phase 4 [report](../phase4_reliability/FINAL_REPORT.md), [audit](../phase4_reliability/data_audit.md), [handoff](../phase4_reliability/HANDOFF.md) and [manifest](../phase4_reliability/reproducibility_manifest.json). The scope is the forecast families compared in Phase 4. Exploratory older runs and downstream recommendation/classification outputs are outside those estimates. The separate feature export accepts targets for downstream use (src/features/feature_engineering.py lines 167–186). It is not a source of X in the audited forecast trainers.

## 1. From source products to ordered windows

1. The download scripts request surface CMEMS daily physics, three-hourly significant wave height, fixed depth and ERA5 single-level reanalysis for 10–20° N and 80–90° E. These are gridded product fields, not a ledger of original instrument releases. The configured January 2022 start does not describe every raw file.
2. The archived physics fields start 1 June 2022. The wave archive begins 1 November 2022 at 03:00. The first day has seven samples rather than eight. Its 6,335 records continue through 31 December 2024 at 21:00. ERA5 supplies four values per day at 00, 06, 12 and 18 UTC, 4,384 over 1,096 days. Physics covers 945 days. The common-grid merge selects the first depth, daily means, latitude/longitude interpolation where required, pressure conversion to hPa and the fixed common period. The 121 × 121 merged calendar has 792 consecutive 24-hour steps including leap day.
3. Depth availability defines the initial ocean domain. A five-variable completeness filter fixes the node order. The eight dynamic features share target order and saved scaling. Depth, position and sine/cosine day of year supply five additional features. Latitude and longitude use min–max scaling on fixed coordinates.
4. A window beginning at index i uses i through i+6 and predicts i+7. The builder splits **windows** chronologically. Seven initial observations leave 785 usable next-day windows. The first input starts 1 November 2022 and the first target is 8 November. The first seven input days were checked against the merged values in addition to comparing successive windows against earlier Y.

| Target cohort | First target | Last target | Count | First seven input dates |
|---|---|---|---:|---|
| Local train | 2022-11-08 | 2024-05-09 | 549 | 2022-11-01 to 11-07 |
| Reconstructed training subset | 2022-11-15 | 2024-05-09 | 542 | 2022-11-08 to 11-14 |
| Validation | 2024-05-10 | 2024-09-04 | 118 | 2024-05-03 to 05-09 |
| Historical test | 2024-09-05 | 2024-12-31 | 118 | 2024-08-29 to 09-04 |

L01–L02. All dynamic histories matched the preceding observations exactly in saved normalized space. Across the initial history and all target dates, the greatest absolute normalized discrepancy against merged fields was below 4.8 × 10⁻⁷. X and Y were finite. No train target belongs to either later target cohort. The latest observed day is the nominal issue date, not a verified issue timestamp. Using May 9 as history for May 10 or September 4 for September 5 is legitimate in rolling evaluation **if released**. Later test observations enter subsequent windows. These results cannot describe a single forecast made for all 118 days at the start of test.

## 2. Scaling, historical cohorts and calendar features

**L03–L04.** At revision `7747b51`, 03_build_dataset.py lines 627–629 used floor(792 × 0.70) = 554. Revision `baa2e65` switched to the window-based cutoff now in build_dataset.py lines 627–635. The exclusive upper index is 549 + 7 + 1 − 1 = 556. The saved standard scalers each report 6,761,016 samples (554 × 12,204). The first 554 merged days reproduce all eight target means and population standard deviations to better than 1e-8. Dynamic feature and target moments match exactly. This strongly identifies the legacy fit span through **7 May 2024**, omitting May 8–9. The current formula includes both through **9 May**, before validation. The source comment warning of early validation inclusion is inconsistent with this calendar. Neither formula incorporates validation observations here. Historical execution provenance cannot be inferred from commit order alone.

The scaler bytes match the tracked LFS object. Local scikit-learn and the stored version marker are 1.7.2. The [exporter record](../phase4_handoff/README.md) describes a 1.9.1 reader warning, not a new scaler fit. Preserve the artifact and record versions and numeric moments. The separate target statistics and delta scales use Y_train only.

**L05, L12.** X_train is locally available but ignored by Git. ReconstructedTrainX derives the first usable seven-day history from Y_train[0:7] and pairs it with Y_train[7]. Indices 7–548 yield 542 examples. The baseline route explicitly uses reconstruction. A non-baseline invocation can instead take all 549 when local X_train exists. The trainer's absence message alone cannot establish which files were present historically. All twelve run logs record 542. The optional latest-day-only mode is a separate path. No missing-window correction is needed for the frozen results.

Only columns 8–10 from X_val are borrowed by the reconstructor. All three are constant throughout all checked histories and match depth and coordinates. Calendar channels follow the recorded input day of year divided by 365.25 with maximum normalized error below 6 × 10⁻⁸. Calendar phase is knowable at issuance. Wind embedding uses input angles. Persistence bases and graph gradients use the latest X state. Y is used in the loss, not passed to the model forward call. No centered temporal smoothing or forecast-dependent calendar feature was identified in this path. Phase 4 trailing means are display-only.

## 3. Imputation, spatial support and wind provenance

**L06–L07.** The merger calls linear interpolate_na over time on the common period before splitting. Its limit of three controls filled positions, not the availability of the right endpoint. Even one missing input could be interpolated from its target day. Current direction filling also interpolates sine and cosine using both sides. This is a confirmed noncausal operation in code and a **potential leakage path**. Its use on evaluated cells is not demonstrated.

- All retained raw SST, salinity and current values matched the merged fields exactly, with no missing values.
- Raw wave validity remained constant. No retained node-day lacked a bounding wave source cell or had a partially missing value stencil among available records. The opening missing timestamp is separate. The checker duplicates the first validity flag only to align its eight-slot diagnostic reshape. It does not alter observations or compute replacement means.
- All three ERA5 input arrays had zero missing values in the common period. Spatial interpolation within a day does not itself read a later day. Day means require completion and publication of their component records. There is no original per-value imputation ledger, so absence of evidence is qualified. Future pipelines should record raw masks, use only released prior values for feature filling and withhold originally missing evaluation labels from scores.

**L10–L11.** The full-period mask inspects future availability of SST, salinity, U, V and waves. This is eligibility selection using future missingness, distinct from supplying future target magnitudes to the model. Of 12,402 depth-valid cells, 198 were excluded. At 554, 556, 674 and 792 days the merged completeness counts were all 12,204. The train-only mask had **zero extra sites** and the full mask matched the saved mask exactly. As completeness is monotone, later periods removed no additional sites here. The check is on merged fields after possible filling. Future eligibility should be frozen using training-only raw support or static geography.

Depth has no time dimension and matches the merged grid. Coordinate arrays agree with mask traversal. The eight-neighbor graph uses coordinates alone, with 97,632 directed edges, eight outgoing edges per node, no self-edges and zero measured stored-distance discrepancy. The code uses a fixed graph across splits. Static topology still inherits the mask selection policy. This evaluates known sites, not spatial transfer.

**L17. Additional reproducibility finding.** Revision `baa2e65` changed both wind definitions. At 1,390 coincident retained points over 792 dates, saved speed differs from the magnitude of daily mean components by 8.22 × 10⁻⁸ m/s on average. The current mean of instantaneous magnitudes differs by 0.1781 m/s. At one off-grid probe near 14.33334° N, 84.33334° E, the legacy interpolation of scalar directions matched saved direction within 0.000004°. The current component-first formula differed by 0.345° on average and up to **120.38° at that probe**. This is a diagnostic comparison of target definitions, not a model error estimate or a domain-wide maximum. Circular evaluation cannot undo wrap artifacts already present in the label. No future dates enter either spatial formula. Version the target definition and run a separate controlled comparison if changing it.

## 4. Fitting, model selection and evaluation

L13–L16, L18. The audited persistence repeats the final observation. The Phase 2 Ridge refit uses alpha 1, 80,000 sampled training node-days and seed 42. Its seven-day inputs use the same issue constraint as neural models. The older local Ridge pickle is not assumed identical. All models share upstream release-time limitations.

The optimizer updates only on training batches. Validation loss drives scheduling, early stopping and checkpoint saving. All twelve recorded best epochs matched validation-loss minima. In seed order 7, 21, 42 these were no-skip PIGT 16/26/17, GRU 30/18/25, DLinear 7/11/7 and STGCN 23/23/17. Phase 2 converts the no-skip configuration to v3. Phase 3 evaluates saved checkpoints on validation and historical test. Original conversion checkpoints and baseline node-level predictions are unavailable for a complete independent lineage replay.

The ensemble uses equal forecast weights and unit-vector wind averaging. No learned ensemble weights were found. The hybrid selector searches 0 through 1 in steps of 0.1 on validation, requiring an interior mix to beat endpoints in both validation halves, otherwise retaining the better endpoint. The score path loads frozen weights. No historical test input appears in the freeze routine. The code and logs support validation-only fitting, although they do not establish the complete chronology of every human decision. Both validation-based selection steps make validation exploratory.

Phase 1 published historical comparisons across variants before the v3 workflow, and Phases 2–4 repeatedly reported those dates. This creates selection risk even without test gradients. The extent of adaptive choice is unknown. Retain historical metrics with their original definitions and limitations. Holm correction cannot restore an independent holdout.

## 5. Operational feasibility

L08–L09. A valid date alone does not establish publication by the end of that day. There is no precise archived issuance clock or per-value arrival ledger. A one-day index horizon is not necessarily 24 hours of operational lead.

| Dynamic channels | Last needed information | Availability at nominal issue |
|---|---|---|
| SST, salinity, U and V | Surface daily mean analysis/forecast fields | Unknown for the historical cycle. Daily update frequency cannot establish release time or revision state. |
| Significant wave height | Three-hourly fields through 21:00 | Unknown. An earlier forecast cycle could contain those valid times but the actual cycle was not archived. |
| Wind speed, direction and mean sea-level pressure | ERA5 single-level reanalysis through 18:00 | Same-day reanalysis is incompatible with normal publication latency. Exact historical vintages are unknown. |

[ECMWF/Copernicus ERA5 documentation](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=overview) describes about five days of latency for the early release, with final data typically two to three months later. The local conversion history is from 2026 and does not identify original arrival times. The [marine physics](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/services) and [wave](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_WAV_001_027/description) products are analysis/forecast families. Do not assume these archived fields are either first releases or immutable final observations. Documentation was consulted without downloading datasets.

Require valid time, production cycle, publication or ingestion time and revision identifier for every predictor. Freeze an explicit UTC issue time and reject data arriving later. Use lagged fields or appropriately archived operational predictors. Later finalized verification labels are acceptable when isolated from inputs and model selection. The benchmark is useful for retrospective product prediction, not verified live deployment.

## 6. Independent evaluation and approximate cost

L19. The workspace scan found no additional matching eight-channel Bay period. Earlier physics and ERA5 lack wave coverage before November 2022. A 31-day January 2025 file covers **65–75° E in the Arabian Sea**, with different fields and no matching atmospheric/wave set. Separate local six-channel arrays (16,049 nodes) are incompatible. No additional compatible period was found in local ZIP listings. This conclusion is limited to accessible artifacts. Even later dates need a use-history check before being called unseen.

Expanding-window evaluation is feasible as a **retrospective sensitivity study**. Earlier origins require their own training-only normalizers, eligibility and fitted checkpoints, inner validation and per-origin calibration. Never reuse a checkpoint trained past the origin. No folds were defined or executed. A genuinely prospective study needs newly acquired matching data collected after a locked protocol and issue-time tracking. New post-2024 archival data could provide an independent retrospective period if demonstrably unused.

Historical MPS logs sum to 5,610.7 seconds for the three no-skip runs and 3,263.6 seconds for nine baselines. A comparable full comparison costs about 8,874 seconds or **2.47 serial hours per origin** plus Ridge fitting, graph and data work, validation, calibration and scoring. Budget 12 neural fits and one Ridge fit per origin. Three origins would mean 36 neural fits and roughly 7.4 hours, five about 60 fits and 12.3 hours, before overhead. These are linear planning estimates using historical lengths and stopping behavior. No Windows throughput was measured. The Phase 3 runner explicitly requires Apple MPS (run_phase3.py lines 31–36), so this is not a Windows runtime guarantee. Frozen-model evaluation alone need not retrain if inputs and definitions remain compatible.

## 7. Reproduction and limits

Run from the repository root using the existing environment with the local raw, merged and final data, graph and logged histories present. The diagnostic prints JSON to stdout. It checks the scaler against its Git LFS pointer before deserialization. The tests validate the stored audit record. They do not reproduce training or replace the live diagnostic.

```powershell
.\.venv\Scripts\python.exe -B src\models\phase5_audit.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_phase5_audit.py" -v
```

No data acquisition, model execution, fold generation, preprocessing rebuild or catalog regeneration was performed. The next decision is whether future work targets retrospective product prediction or as-issued operations. Those require different input contracts.
