# Phase 6 Milestone 6 figure and table index

All figures are descriptive unless their panel explicitly reports preregistered inference. Geographic panels plot retained nodes at native grid locations; no error interpolation or coastline geometry is used.
The original 5,000-repetition intervals and Holm decisions are preregistered results. Marginal confidence intervals do not encode the Holm decision. Every 50,000-repetition panel/table is explicitly post hoc and is not confirmatory.

## Figures

1. **01 Domain Coverage.** Study domain bathymetry and retained-node coverage (depth in metres; coverage panel separates retained ocean, excluded wet cells and non-water cells). Files: `01_domain_coverage` in PNG, PDF and SVG.
2. **02 Geographic Partitions.** Frozen depth, latitude and longitude partitions. Files: `02_geographic_partitions` in PNG, PDF and SVG.
3. **03 Regional Skill.** Pooled area-weighted eight-target aggregate persistence-relative skill. Files: `03_regional_skill` in PNG, PDF and SVG.
4. **04 Target Error Maps.** PIGT minus STGCN node-level MAE by target; negative values favor PIGT. Files: `04_target_error_maps` in PNG, PDF and SVG.
5. **05 Salinity Sst Maps.** STGCN minus PIGT MAE for salinity and SST; positive values favor PIGT. Files: `05_salinity_sst_maps` in PNG, PDF and SVG.
6. **06 Salinity Sensitivity.** Eight-target aggregate skill compared with the aggregate excluding salinity. Files: `06_salinity_sensitivity` in PNG, PDF and SVG.
7. **07 Regional Confidence Intervals.** Marginal 95% intervals for pooled regional aggregate skill difference; Holm-adjusted decision is not encoded by interval overlap. Files: `07_regional_confidence_intervals` in PNG, PDF and SVG.
8. **08 Extreme Skill.** Pooled event-conditioned skill across model/event combinations. Files: `08_extreme_skill` in PNG, PDF and SVG.
9. **09 Detection Csi.** Pooled event detection CSI; missing/undefined entries remain blank. Files: `09_detection_csi` in PNG, PDF and SVG.
10. **10 Compound Exposure.** Compound-event wind-speed error and event exposure; distributional events are not independently attributed cyclones. Files: `10_compound_exposure` in PNG, PDF and SVG.
11. **11 Threshold Sensitivity.** PIGT event MAE across broad, primary and strict frozen thresholds. Files: `11_threshold_sensitivity` in PNG, PDF and SVG.
12. **12 Shallow Current.** Shallow-water current component errors in m/s. Files: `12_shallow_current` in PNG, PDF and SVG.
13. **13 Spatial Temporal Consistency.** Fold-wise win-area consistency and a descriptive spatial SST difference map. Files: `13_spatial_temporal_consistency` in PNG, PDF and SVG.
14. **14 Bootstrap Resolution Posthoc.** POST HOC comparison of decision outcomes between 5,000 and 50,000 bootstrap repetitions; not a preregistered confirmatory result. Files: `14_bootstrap_resolution_POSTHOC` in PNG, PDF and SVG.

## Tables

Each table is exported as CSV, Markdown and LaTeX under `tables/`.
- `block_sensitivity`
- `compound_event_performance`
- `event_detection`
- `event_forecasting`
- `extreme_event_support`
- `geographic_support`
- `geographic_win_coverage`
- `phase7_priorities`
- `posthoc_high_resolution`
- `primary_reliability`
- `regional_eight_target_skill`
- `regional_seven_target_skill`
- `scientific_limitations`
- `target_performance`
- `threshold_sensitivity`

## Scientific safeguards

- Spatial maps and regional differences are descriptive; cells and episodes are not treated as independent samples.
- Original preregistered 5,000-repetition findings remain primary. The Holm-family resolution limitation is disclosed in the statistical report.
- 50,000-repetition analyses are labeled post hoc and sensitivity-only.
- No universal PIGT superiority claim is made. Salinity influences aggregate comparisons; wind direction remains difficult.
- Retrospective, single-seed evaluation; no ensembles, multi-seed uncertainty or untouched post-2024 temporal holdout.
- Phase 4 comparisons are not attributed solely to temporal generalization because preprocessing and spatial coverage differ.
