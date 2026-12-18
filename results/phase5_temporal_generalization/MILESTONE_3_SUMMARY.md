# Milestone 3 complete | Fold-specific preprocessing

The [report](PREPROCESSING_REPORT.md) documents reproduction, the lazy Windows dataset interface and verification. The [manifest](preprocessing_manifest.json) records hashes, units, source identity, resources and paths. Cache files live under ignored data/phase5/B.

- B uses component-first spatial interpolation, mean instantaneous speed and daily resultant direction. A remains a separate numerical reference. Full-span mean absolute differences were 0.17438 m/s and 0.41024 degrees. These quantify label changes only.
- All folds retained 12,225 training-supported nodes and 97,800 directed edges. [Spatial coverage](fold_spatial_coverage.csv) and [scaler records](fold_scaler_metadata.csv) document each fold separately.
- The opening wave day has seven of eight scheduled samples. Its 12,225 unresolved entries exclude the 2022-11-08 training history in every fold. Zero values were imputed. [Usable training counts](preprocessing_summary.csv) are 369, 490 and 613 of 370, 491 and 614. Each inner period retains 49 dates. Outer counts are 121, 123 and 122 with all 366 dates complete.
- The final preprocessing run took 89.29 seconds with 1,012.54 MiB peak Windows working set and 678.85 MiB generated cache. All 17 files common to both builds reproduced byte for byte. Three additional day selectors were saved in the final run.
- All 56 tests passed, including 34 Phase 4 regressions, 10 earlier Phase 5 checks and 12 new tests. Original audit and Phase 4 publication hashes matched.

The retrospective full-fold data are ready for a Windows-compatible baseline adapter. Device portability, mask-aware losses, smoke-subset statistics and later execution remain separate work. Actual source release times are unknown. No operational claims, training, inference, new data, catalog updates or changes to prior results were made.
