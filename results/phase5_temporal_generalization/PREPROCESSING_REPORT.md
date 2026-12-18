# Phase 5 milestone 3 | Retrospective daily data

The build uses the six local raw products listed with units and SHA-256 in [the manifest](preprocessing_manifest.json). It validates the frozen [configuration](experiment_config.json), [boundaries](fold_boundaries.csv) and all [window assignments](fold_windows.csv) before writing to the ignored data/phase5/B directory. No model runs are involved.

## Reproduction on Windows

From the repository root, close open Phase 5 memory maps before rebuilding. Use the existing Python 3.10 environment with NumPy, SciPy, xarray, a NetCDF backend and psutil.

```powershell
.venv\Scripts\python.exe -m src.models.phase5_preprocessing
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
```

The generator replaces only its Phase 5 cache and six machine-readable preprocessing reports. Keep the original raw files under data/raw at the relative paths in the manifest. Code hashes identify the local implementation on parth_phase5. Runtime and memory fields vary between runs.

The preflight reserves 3 GiB available RAM and 2 GiB free disk as minimum headroom. Initial inspection showed about 6.0 GiB available and 15.9 GiB free respectively. Eight-day source chunks, sixteen-day fitting chunks, read-only daily maps and serial folds keep storage independent of the number of overlapping windows. The final run took 89.29 s from preflight through cache hashing, excluding interpreter imports and test execution. Windows peak process working set was 1,061,720,064 bytes (1,012.54 MiB), including mapped pages.

| Cache component | Bytes |
|---|---:|
| Shared sources and daily fields | 493,850,490 |
| F1 | 60,659,159 |
| F2 | 72,692,623 |
| F3 | 84,628,241 |
| Total | 711,830,513 |

The first build and repeat produced identical SHA-256 for all 17 common files. The final build adds three usable_days.npy selectors. No split feature tensors were written.

## Raw alignment and lineage

The shared grid starts with 12,402 positive, finite depth cells. Read surface thetao, so, uo and vo at 0.494025 m on the bathymetry grid. Interpolate VHM0 and ERA5 bilinearly to that grid. Require every positive-weight contributor. Ignore zero-weight corners even when their values are missing. Pressure is the daily mean of interpolated msl divided by 100 for hPa. Expected UTC samples are one daily physics record, eight three-hourly waves and four six-hourly atmospheric records. Off-schedule or duplicate times fail alignment. Missing slots remain explicit.

Files relative to data/phase5/B are as follows.

- sources.npz stores original source time axes, scheduled source row indices (-1 absent), row-major bathymetry IDs, depth and coordinates. The wave and era arrays contain four corners of row, column and weight for each static cell. Source names and file hashes link to original products.
- source_missing.bits records missing raw pixels in the study interval before spatial aggregation. For each eight-day block read thetao, so, uo, vo, VHM0, u10, v10 and msl in that order. Each field is separately NumPy packbits encoded, big bit order, C order over scheduled samples and source grid. Use 121 by 121 for ocean fields and 41 by 41 for ERA5. Absent slots are entirely missing. Distinguish them via source indices.
- daily.npy stores unfilled B observations of shape (792,12402,8), float32 with NaN for unsupported values. samples.npy counts complete scheduled contributors per node and field, with joint u/v support for wind. A finite direction also requires a sufficiently strong resultant. reference_A.npy contains only the paired legacy speed and angle diagnostics.
- Each F1, F2 and F3 directory contains graph.npz, scaler.json, age.npy, means.npy and usable_days.npy. The graph stores shared-grid indices, original node IDs, static fields, directed edge_index, Euclidean degree distance, longitude-corrected offsets, edge_attr and gradient weights following pigt_v2.py geometry. Use graph-local indices for edges.

All dates are valid times. Nominal origin is target-day 00 UTC. Actual publication, vintage, ingestion and issue times remain unknown. No assertion is made that the preceding day's ERA5 analysis was available at that origin. Operational work requires a separate as-of ledger.

## Wind verification

At 00, 06, 12 and 18 UTC interpolate eastward and northward 10 m components separately. B averages the four local magnitudes in m/s. Direction is the meteorological direction from which the wind blows, clockwise from north, computed as (180 + degrees(atan2(mean u, mean v))) modulo 360. Resultants below 0.000001 m/s have undefined direction. Require four supported slots even if some observations are available. The build verifies that the daily resultant magnitude cannot exceed mean local speed beyond rounding tolerance. All ERA5 slots were present. Across retained nodes B speeds ranged from 0.345 to 23.166 m/s, with no undefined direction.

A takes native daily mean components, then interpolates scalar magnitude and scalar direction. The magnitude reflects net flow and can be small during reversals. A read-only comparison with saved merged fields over all 12,204 historical nodes and 792 days gave mean absolute reconstruction differences of 1.47e-7 m/s and 5.75e-6 degrees.

Across 9,682,200 paired B and A node-days on F3's full span the mean absolute differences were 0.17438 m/s and 0.41024 degrees (shortest arc). Maxima were 18.92857 m/s and 179.58694 degrees. The largest speed difference occurred on 2023-05-13 at 16.5 N, 90 E, with B at 21.269 and A at 2.340 m/s. These are preprocessing diagnostics only. [Fold comparisons](wind_definition_comparison.csv) cover each cumulative span including context and must not be summed.

## Frozen spatial support and statistics

Require at least one complete daily observation per field in training, including both wind definitions for paired support. The historical mask does not enter selection. All folds independently selected the same 12,225 cells and 97,800 directed edges, including the historical sites and 21 more in a post-build comparison. Eight nearest neighbors use Euclidean latitude/longitude degrees, excluding self with ties resolved by original row-major ID. If support ever differs, retain each fold's frozen population and compare fold summaries with equal fold weights. Report any common-site sensitivity separately without using it to redefine primary support.

| Fold | Unique input dates | Label dates | Input count per dynamic field except waves | Label count per field |
|---|---|---|---:|---:|
| F1 | 2022-11-01 – 2023-11-11 | 2022-11-08 – 2023-11-12 | 4,596,600 | 4,523,250 |
| F2 | 2022-11-01 – 2024-03-11 | 2022-11-08 – 2024-03-12 | 6,075,825 | 6,002,475 |
| F3 | 2022-11-01 – 2024-07-12 | 2022-11-08 – 2024-07-13 | 7,579,500 | 7,506,150 |

Wave counts are smaller by 12,225 for inputs only. Use all observed training labels for statistics even where the associated history cannot support a fit. Delta statistics start on November 9 using consecutive observed labels. [Scaler metadata](fold_scaler_metadata.csv) gives population scales and offsets. Constant channels use divisor one. Bathymetry uses one observation per selected site. Fixed coordinate bounds and calendar encoding have zero fitted counts. Direction retains degrees with identity scaling, including a placeholder in delta statistics. Exclude it from linear loss scaling. Calendar channels use one-based day of year and divisor 365.25.

## Missingness and usable windows

Carry the last actual observation for at most seven days, the input history length. Copying an angle unchanged preserves its unit vector. For absent or expired history use the same valid day's observed fold-site mean, circular for direction, requiring mean unit-vector magnitude at least 1e-6. Imputations never reset age. The age code is 0 for observed, 1–7 for days since the source observation, 254 for a same-day spatial mean and 255 for unresolved. Contributor IDs for means are the frozen nodes with code 0 for that day and field. Only observed values contribute to fits and labels.

On November 1, 2022 the missing 00 UTC wave slot leaves seven samples everywhere. No fully supported wave contributor or earlier in-range value exists. Each fold therefore has 12,225 unresolved wave entries on this same day, zero actual fills and no other retained-field gaps. The November 8 label remains observed but its history is unsupported at every node. No backward filling or future interpolation is allowed.

| Fold | Train nominal / usable | Inner nominal / usable | Outer nominal / usable |
|---|---:|---:|---:|
| F1 | 370 / 369 | 49 / 49 | 121 / 121 |
| F2 | 491 / 490 | 49 / 49 | 123 / 123 |
| F3 | 614 / 613 | 49 / 49 | 122 / 122 |

A usable date has at least one valid site for every target. Complete means every site and target is valid. Here the two counts coincide. [Missingness](missingness_report.csv) counts unique daily fields per fold and period. [Window support](preprocessing_summary.csv) excludes 97,800 target cells per fold solely for the opening history. All 366 distinct outer dates have complete support.

## Lazy interface

```python
from src.models.phase5_dataset import Phase5Dataset, circular_inputs, circular_targets
data = Phase5Dataset("F1", "train", scaled=True)
sample = data[data.usable_indices[0]]
```

Use train, inner_validation or outer_evaluation. Length and indexing follow the nominal manifest. Use usable_indices for supported samples. Each item supplies x [7,N,13], y [N,8], target_date, nodes, valid_inputs, observed_targets, valid_targets, original_missing, imputed and age_code. Missing labels remain NaN. Apply valid_targets before reducing losses. Unsupported inputs retain NaN and must be excluded before any graph computation. Scaled mode standardizes linear channels. Inverse with transform(values, data.stats["targets"], inverse=True). Encode angles only at the adapter boundary with circular_inputs and circular_targets, producing 14 and 9 channels respectively. These helpers expect physical degrees. Never use legacy angle scalers. Flags remain side information. The loader checks protocol and cache hashes on construction and reopens maps after Windows spawn.

Use the full-fold scalers only for their registered full training periods. A strict Tier A subset requires its own training-only statistics and eligibility. The frozen first eight nominal training dates contain seven usable windows. Preserve that distinction in smoke planning. No runner or smoke training was implemented.

## Verification

All 1,988 assignments were checked against the calendar and loaded in sequence. Finite supported inputs and labels, usable selectors, endpoint inverse transforms, support, graph geometry and source units were verified. Synthetic tests perturb future data and cover unresolved inputs, missing labels, bounded carry, calm winds, reversals, interpolation across north, graph ties and scaling. The complete suite passed 56 tests. After the build all 23 original audit hashes and 92 Phase 4 publication hashes matched.
