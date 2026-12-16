# Phase 4 data and metadata audit

**Ready for paired daily MAE comparisons across all eight requested model families.** Use the extracted daily files, with historical test and validation kept separate. No model execution, refitting, new weights or catalog rebuild is needed. These are retrospective comparisons on previously examined dates.

## Snapshot and integrity

On 2026-12-16, branch `parth_phase4` was at `2d8bf86`. No staged or tracked changes were present. Pre-existing untracked files included the seed-7 ZIP, raw and processed data, node features, older checkpoints, diagnostics and predictions. They were left in place. The export cites `c30feb9`. Git showed no changes since that revision under src, the catalog, Phase 2 v3 or Phase 3 baselines.

Read `results/phase4_handoff/README.md`, the internal README and export.py. ZIP SHA-256 was `c919acb468c72689a40b35cbe30455e2f3799b7e02ccb800e69c01b10dc671ad`. All 122 entries passed CRC checks. Paths were checked for containment and files created exclusively under a fresh directory outside Git. All 121 SHA256SUMS entries matched. The manifest covers the small archive payload, independently of the ten external forecast files.

Local extraction root is `C:/Users/PRIYA/AppData/Local/Temp/PIGT_audit_o1r3a4w_/PIGT_daily`. This temporary folder may be cleared by Windows. The original ZIP remains available. Paths below beginning with daily_mae or metadata are relative to this root.

## Availability and historical replication

Each listed series has both `daily_mae/val/<name>.{csv,npy}` and `daily_mae/test/<name>.{csv,npy}`. The table gives the largest absolute difference between reconstructed and catalog MAE across eight targets for each split, rounded for display. Skill is the equal-weight mean of eight percentage reductions against persistence, computed from historical test target means.

| Model | Series basename or suffixes | Checkpoints | Node forecasts in handoff | Val max difference | Test max difference | Test skill |
|---|---|---|---|---:|---:|---:|
| Persistence | Persistence | none needed | no | 3.60e-9 | 4.93e-9 | 0% |
| Ridge | Ridge | refit documented | no | 3.54e-9 | 4.89e-9 | 9.16% |
| GRU | gru-{7,21,42} | 3 in ZIP | no | 3.38e-7 | 8.18e-8 | 9.60% |
| DLinear | dlinear-{7,21,42} | 3 in ZIP | no | 3.99e-7 | 1.89e-7 | 7.70% |
| STGCN | stgcn-{7,21,42} | 3 in ZIP | no | 3.59e-7 | 2.67e-7 | 10.04% |
| Standalone PIGT v3 | v3-{7,21,42} | 3 in Phase 2 | both splits | 2.93e-8 | 2.90e-7 | 13.06% |
| PIGT v3 ensemble | v3-ensemble | derived | both splits | 3.99e-9 | 4.93e-9 | 16.33% |
| Ensemble + Ridge | v3-ensemble-hybrid | frozen blend | both splits | 4.64e-9 | 4.93e-9 | 16.89% |

### Checks against independent repository tables

* Computed each column mean from the NPY files and matched by split, model, seed where applicable, and target against `results/phase2_pigt_v3/scores.csv` and `results/phase3_baselines/comparisons/per_seed.csv`. All 256 passed absolute tolerance 0.000002 in each target's units, with no relative allowance. This checks the handoff README claim and allows small float32 reduction and table rounding differences. The export script itself allows 0.00005. Largest validation discrepancy was about 8.89e-7 (STGCN 21), historical test 1.22e-6 (STGCN 42). Recomputed means agreed with verification.csv daily_mean within 1.5e-14.
* Averaged seed MAEs equally for standalone families. All 128 requested cells in `results/catalog/comparisons/{validation,historical_test}_mae.csv` passed the same threshold. The catalog also includes v2 comparators outside this audit. Historical skill agrees with the Phase 2 README for Ridge, ensemble and hybrid. Daily MAE alone cannot reproduce RMSE, correlation or R².

## Calendar, geometry and units

* The merged NetCDF has 792 consecutive daily timestamps from 2022-11-01 through 2024-12-31. Seven observed days predict the next day. The 785 target windows split into 549 training targets through 2024-05-09, 118 validation targets from 2024-05-10 through 2024-09-04 and 118 historical test targets from 2024-09-05 through 2024-12-31. Dates were inferred by the exporter. Both date maps have sequential indices and issue dates exactly one day earlier. All 32 CSV date columns match their maps without gaps or duplicates.
* Memory-mapped local data/final X shapes were [549 or 118, 7, 12204, 13], Y [549 or 118, 12204, 8]. All were finite. Every validation and test window's first eight channels matched the preceding seven Y days exactly, including split boundaries. All 542 training windows with seven preceding training targets also matched. Observed earlier test days are available to later forecasts under this rolling one-day protocol.
* The 121 × 121 mask selects 12,204 unique ocean coordinates. The node mask and coordinate NPY files match local data/final byte for byte. Mask traversal reproduces both coordinate arrays exactly. CSV indices run from 0 to 12,203 in that order, with coordinate rounding below 3.6e-6 degrees. Preserve this order. Parsed metadata.json and v3_weights.csv match local counterparts despite different file bytes.
* Zero-based target order from targets.csv, local metadata, daily headers and catalog units follows below. Salinity retains the supplied unit label.

| Index | Target | Unit |
|---:|---|---|
| 0 | sst | degrees_C |
| 1 | salinity | 1e-3 |
| 2 | u_current | m s-1 |
| 3 | v_current | m s-1 |
| 4 | swh | m |
| 5 | wind_speed | m s-1 |
| 6 | wind_direction | degrees |
| 7 | pressure | hPa |

## Error and forecast verification

All 32 NPY matrices are [118, 8]. Their 30,208 entries were finite, nonnegative and within 180 degrees for direction. CSV differences were at most 7.11e-15. The shared export function uses an unweighted spatial mean over all nodes for each day and channel with float64 accumulation. The absolute error is |prediction − observation| except for direction, which uses `abs((difference + 180) % 360 - 180)`. This is consistent across all families in export.py and src/models/research_audit.py.

All ten handoff forecasts were finite [118, 12204, 8] arrays in physical units, float32 for seeds and ensemble and float64 for hybrid. Using saved scaler means and scales to invert normalized Y, I independently reproduced every daily entry for these forecasts within 1.5e-14. Persistence from the last observed X day with feature scaling matched exactly. These checks also support node and channel alignment. Baseline and Ridge node predictions were absent, so their spatial reductions and ordering could only be checked through code, metadata and aggregate agreement.

Recomputing the ensemble from the three handoff members matched all linear channels exactly and direction within 0.000031 degrees using sine/cosine means. run_phase2.py falls back to the first seed for a near-zero resultant. Frozen ensemble shares in target order are [1, 1, 0.8, 1, 0.6, 1, 0.8, 0]. All four pure ensemble channels matched exactly and hybrid pressure daily errors equaled Ridge exactly. Mixed channels cannot be independently reconstructed without Ridge node forecasts. Use v3_weight, since candidate_weight can differ after the two-half validation rule.

## Experiment provenance and discrepancies

1. All nine baseline best.pt files were read on CPU with weights_only. Model state tensors were finite. Configurations matched history.json and best epochs matched done.json. Extracted experiment JSONs matched repository copies after parsing. In seed order 7, 21, 42, best epochs were GRU 30/18/25, DLinear 7/11/7 and STGCN 23/23/17. The reported training device was MPS and the exporter documents CPU regeneration. Ridge uses alpha 1 and 80,000 sampled reconstructed training node-days with RNG seed 42. An older local Ridge pickle has no established identity with this refit.
2. Phase 2 checkpoints have finite states, PIGTv3 configuration, 27,481 reported parameters, no skip keys and epochs 16/26/17 matching Phase 1 no-skip completion records. The three source .pt paths recorded by pigt_v3.py are absent locally. The converted checkpoints are present. Configuration and scores support provenance, but no forward pass or source conversion was performed to prove checkpoint-to-forecast identity.
3. All six local Phase 2 seed predictions differ slightly from the handoff. Maximum direction differences in degrees for seeds 7/21/42 were 0.001068/0.001152/0.000458 on validation and 0.003059/0.010834/0.001144 on test. Other channels differed by at most 0.0000611 in their own units. Cause unverified. Local val_hybrid.npy and test_hybrid.npy mentioned in the Phase 2 README are absent. Use the internally consistent handoff files exclusively.
4. The local X_train exists despite historical reconstruction instructions assuming its absence. All twelve neural configs report 542 reconstructed training histories, consistent with dropping the first seven of 549 targets. Saved standard scalers report 6,761,016 observations per channel, equivalent to 554 days. The first 554 normalized days have zero means within 2e-10 across the eight dynamic channels. Current src/data_pipeline/build_dataset.py would use 556 days. Both cutoffs precede validation. Rebuilding could change the experiment. Preserve the saved scaler. The exporter reports a scikit-learn 1.7.2 to 1.9.1 warning.

## Interpretation and limits

The full-period completeness mask conditions spatial inclusion on future availability. This can bias coverage toward continuously observed locations. No future target in the checked histories or validation/test inclusion in the apparent scaler fit was detected. Validation informed checkpoint and blend selection. Historical test results and earlier paired intervals have already been examined. Treat findings as retrospective and avoid tuning on these results or claiming fresh holdout confirmation.

Pair by target date within split. Average the three daily loss matrices for standalone seed-average comparisons. Averaging forecasts evaluates a different model. Seeds share dates and nodes, and adjacent histories overlap. The 118 dates per split support time-dependent paired analysis with limited seasonal coverage. Account for serial dependence and multiple comparisons. Exact ties from frozen blend endpoints are structural. Avoid pooling raw MAEs across unlike units.

No missing input blocks the requested daily comparisons. Spatial subgroup analysis, new blends, direct baseline prediction verification, v2 comparisons and individual-seed hybrids would require additional artifacts. No bootstrap, training, inference, catalog regeneration or changes to prior results were performed.
