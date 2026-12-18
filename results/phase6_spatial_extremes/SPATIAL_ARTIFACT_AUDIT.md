# Phase 6 milestone 1 | Bay of Bengal spatial and event inputs

## Decision

Proceed to protocol design for depth, latitude and observation-defined extremes. Defer true coastal-distance strata and named event attribution. No forecast errors, rankings, fitted event thresholds or event counts were calculated.

## Frozen evidence

The branch starts at 0157f4741c9e76b17d46e7038ea140a1aa4f109d. The audit checked the published Phase 5 manifest against its release SHA-256 and verified all 142 other publication paths, 424 external and 118 dependency records, plus 92 Phase 4 publication files, seven Phase 4 inputs and 23 historical audit hashes. These collections overlap. The [scientific inventory](scientific_artifact_inventory.json) records each run directory, completion digest and each of 360 file lengths and digests. The Phase 5 manifest excludes itself from its internal list.

Configuration B uses seed 42 and seven days of history for next-day labels. Persistence, Ridge, GRU, DLinear, STGCN and standalone PIGT v3 have three runs each. The outer forecast, truth and Boolean validity arrays have axes day × 12,225 nodes × eight fields. Order is SST (°C), salinity (10⁻³), east and north currents (m/s), significant wave height (m), wind speed (m/s), direction (degrees) and pressure (hPa). Dates are target dates. All forecast values are finite. Within each fold node IDs, dates, observations and masks have identical file digests across the six exports. Daily outer truth equals the original Configuration B observations indexed by graph support. The metadata verifies the exported axis convention. It cannot independently prove which physical location a model internally associated with each output.

|Fold|Usable training targets|Days|Outer targets in 2024|Days|
|---|---|---:|---|---:|
|F1|9 Nov 2022 – 12 Nov 2023|369|Jan–Apr|121|
|F2|9 Nov 2022 – 12 Mar 2024|490|May–Aug|123|
|F3|9 Nov 2022 – 13 Jul 2024|613|Sep–Dec|122|

All 366 dates occur exactly once including 29 February. All eight observations are jointly finite at every retained node for every listed day. Each field has 4,474,350 outer node-days, shared across models. These counts describe gridded products, not independent measurements. The first nominal training window is unusable. Inner selection dates remain outside each training sample.

## Geography and alignment

The [spatial inventory](spatial_metadata_inventory.csv) is derived from Copernicus deptho in metres below the geoid. Latitude and longitude ascend from 10 to 20°N and 80 to 90°E on 121 × 121 cells. Nominal spacing is 1/12 degree. Stored coordinate rounding differs from ideal spacing by up to about 0.000021 degrees. The audit allows 0.00003 degrees against the ideal grid and requires exact equality between stored coordinates. A NumPy binary-size warning appeared during test imports. Independent netCDF4 and h5netcdf reads agreed exactly on coordinates, depth and the legacy mask.

Grid ID equals 121 times the zero-based latitude row plus the longitude column. Positive finite depths identify 12,402 wet cells. The historical merged land_mask equals one on these water cells. The other 2,239 cells are outside wet support. Never interpret the 177 wet cells excluded from model support as dry. Use graph indices for the 12,402-column daily cache, nodes.npy for flattened grid placement and the ordered graph static columns for depth, latitude and longitude. Leave unmodeled cells missing.

All folds have identical retained IDs and topology. Rebuilding the eight-nearest-neighbor graph from coordinates and fold depth scaling reproduced every stored graph field. Each node has eight distinct outgoing neighbors, no self-loop and valid endpoints. The 97,800 directed links form one weak and one strong component. Angular nearest neighbors may cross barriers. Graph distances do not measure navigable paths or distance to coast.

Depth spans 7.93–3,992.48 m. A candidate 200 m split yields 476 nodes at or below 200 m depth and 11,749 deeper nodes. The geographic midpoint 15°N yields 7,140 southern and 5,085 northern nodes with the boundary assigned north. These are illustrative geography-only support checks. The depth contrast is imbalanced and does not identify a coastline.

No validated coastline geometry or coast-distance raster was identified in local data. Adjacency to non-wet cells can describe a grid boundary proxy only. Domain edges truncate nearby land, small islands may be unresolved and non-wet values can reflect missing support. Do not treat the map border as land. For coastal/offshore distances obtain a documented, versioned shoreline extending beyond the study box, specify islands and estuaries, compute metric distances and check edge sensitivity. No new dependencies are needed for the current depth, latitude or gridded event work.

## Event evidence and limitations

See [event feasibility](extreme_event_feasibility.csv). Copernicus surface temperature, salinity and currents cover June 2022 through December 2024. Wave VHM0 spans 1 Nov 2022 03 UTC through 31 Dec 2024 21 UTC at three-hour cadence with the opening midnight absent. ERA5 u10, v10 and msl span 2022–2024 at six-hour cadence on a coarser 41 × 41 grid. The January 2025 Arabian Sea file cannot extend this Bay of Bengal series. Daily Configuration B wind speed averages component-derived magnitudes, direction follows the daily mean vector, and pressure is converted from Pa to hPa.

Raw subdaily fields could define forecast-independent exposure windows or corroborate daily extremes after time and grid reconciliation. They share source products with the labels and provide no independent external validation. Daily averages smooth peaks. No local storm best tracks, independent event catalog or long temperature climatology was identified. Use descriptive high-temperature or compound-event terminology. Neither cyclone identity nor marine heatwave status is established.

## Recommended milestone 2 protocol for review

1. Freeze the grid join, depth and latitude boundaries, inclusion rules, units, weighting and minimum episode support before scoring. Report sample counts and area weighting using cell area or cosine latitude on this regular grid. Do not infer operational coastal risk from shallow depth.
2. Select each fold's train rows in fold_windows.csv, intersect with its usable_days.npy and observed finite labels from daily.npy at graph indices. Use each target date once. Never fit on inner or outer dates, carried values, spatial fills or predictions. Earlier outer dates may legitimately become later training dates. Store threshold maps, units, support, dates, quantile estimator and input hashes separately by fold.
3. Candidate definition for preregistration is a per-node empirical 95th percentile with linear interpolation for high SST, current magnitude, waves and wind speed, and 5th percentile for low pressure. Use both tails of salinity relative to the training median. Compute current magnitude from same-day paired components before quantiles. Use strict exceedances and document ties. Short histories mix seasons. Describe relative tails without long-term climate claims.
4. For direction, condition on observed strong wind with valid non-calm direction. Later use shortest circular errors. For compound exposure require simultaneous high observed wind, high waves and low pressure at the same node and date. Confirm support before inference. Keep sparse combinations descriptive and avoid adjusting definitions after inspecting outcomes.
5. Freeze common masks across models. Report node-days, distinct dates and contiguous episodes. Preserve spatial dependence by sampling whole dates together, respect fold boundaries and account for serial persistence. Expanding folds overlap in training. They do not provide independent training replicates. Define multiplicity families and minimum independent episode counts before inference. The year is retrospective and previously examined.

## Resource plan

[Compute budget](phase6_compute_budget.csv) contains measured snapshots and planning assumptions. The 360 files already occupy 2.71 GB including 1.93 GB of outer predictions, truth and masks. Avoid duplicating them. Memory-map one forecast at a time in seven-day slabs (2.74 MB float32), share one aligned truth and mask per fold and tile training quantiles in 512-node blocks. Three float64 spatial accumulators across all fields, folds and models need 42.25 MB. One annual Boolean event mask needs 4.47 MB. Reserve 0.5 GB for compact derived arrays and summaries, excluding any future GIS downloads or bootstrap archives.

The timing model assumes 30 warm scan equivalents for spatial reductions and 60 plus 72 synthetic quantile tiles for event preparation. These are rough CPU kernel scenarios, excluding cold storage, validation, figures and inferential resampling. No full downstream analysis was timed. Refresh capacity before expanding the workload.
