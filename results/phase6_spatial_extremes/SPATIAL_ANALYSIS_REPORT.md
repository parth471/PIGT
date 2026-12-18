# Spatial forecasting error | 2024 descriptive analysis

PIGT v3's annual eight-target skill led in each frozen region. Its advantage over STGCN came largely from salinity. Removing salinity left STGCN ahead in six regional summaries and a near tie in the west. These are overlapping geographic summaries of one retrospective year, with no tests of significance or assumption of independent grid points.

## Annual cosine-weighted MAE skill (%)

|Region|Persistence|Ridge|GRU|DLinear|STGCN|PIGT|STGCN without salinity|PIGT without salinity|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Domain|0|7.479|7.981|6.285|9.209|11.119|9.460|8.190|
|Shallow|0|−1.265|1.072|1.546|3.612|3.873|3.758|2.501|
|Deeper|0|7.764|8.215|6.442|9.395|11.391|9.640|8.379|
|South|0|8.398|8.839|6.522|9.595|12.058|10.174|9.329|
|North|0|5.704|6.320|5.701|8.049|9.426|7.931|6.206|
|West|0|5.487|6.506|4.532|7.600|10.771|7.832|7.877|
|East|0|8.712|8.910|7.459|10.268|11.324|10.518|8.362|

The domain difference from STGCN changes from +1.91 pp to −1.27 pp without salinity. GRU also leads PIGT on the seven-field domain score (8.354%). Equal-node sensitivity reproduces Phase 5, including 11.104% versus 9.201% and 8.171% versus 9.446% after exclusion. The small positive seven-field western gap persists with equal nodes (7.849% versus 7.807%).

## Spatial extent of lower PIGT annual MAE

Each cell gives percentage of retained area / percentage of nodes. Strictly lower errors count as wins. All target and region counts, ties, losses and RMSE comparisons are in [spatial comparisons](spatial_model_comparisons.csv).

|Target|Persistence|Ridge|GRU|DLinear|STGCN|
|---|---:|---:|---:|---:|---:|
|SST|99.54 / 99.54|89.17 / 89.14|93.04 / 93.07|95.72 / 95.71|95.63 / 95.61|
|Salinity|98.67 / 98.67|98.63 / 98.63|98.66 / 98.66|98.76 / 98.76|98.84 / 98.84|
|East current|92.15 / 92.05|78.55 / 78.71|58.56 / 58.77|90.17 / 90.15|30.98 / 31.15|
|North current|90.84 / 90.74|85.33 / 85.36|56.93 / 57.01|83.46 / 83.35|29.88 / 30.00|
|Wave height|88.86 / 88.84|26.75 / 26.62|28.69 / 28.48|30.22 / 30.10|14.99 / 14.97|
|Wind speed|92.48 / 92.42|31.20 / 30.94|11.87 / 11.76|23.29 / 23.13|32.08 / 31.81|
|Direction|54.35 / 54.22|22.90 / 22.85|28.95 / 28.97|37.10 / 36.96|12.48 / 12.36|
|Pressure|100 / 100|16.27 / 16.45|23.71 / 23.76|31.28 / 31.51|2.24 / 2.23|

![Baseline minus PIGT salinity MAE](preliminary_maps/06.png)

Salinity gains extend across the grid. Against STGCN, PIGT lowered annual MAE on 12,083 nodes and on 94.72% of area in all three folds individually. Coverage of annual gains was about 99.9% in deeper water and 72.5% in shallow water. Absolute MAE reduction was larger in the north (0.0493 in 10⁻³ units) than the south (0.0284). PIGT's own northern error remained higher, 0.1452 versus 0.0762.

SST MAE was lowest for PIGT in all seven annual regional summaries. Its persistence-relative skill ranged from 11.83% in shallow water to 15.16% in the west. Against STGCN, annual gains covered 11,688 nodes, but only 60.56% of area favored PIGT in every fold. Domain MAE reductions declined from 0.0132 to 0.0091 to 0.0043 °C.

## Where errors remain high

- Shallow water accounts for just 476 nodes and 3.87% of area. PIGT current skills there were −2.68% eastward and −3.64% northward compared with +13.87% and +13.98% deeper. Depth does not define distance to coast.
- South versus north current skills were 18.52% versus 5.61% eastward and 18.82% versus 4.50% northward. Circular direction MAE reached 18.37° north versus 15.30° south. Only 3.7% of northern area favored PIGT over STGCN on direction.
- East versus west wave MAE was 0.1742 versus 0.1455 m. PIGT beat STGCN on wave height over 7.6% of eastern area and 25.8% of western area. Wind speed favored PIGT over STGCN in 62.9% of the west and 11.1% of the east.
- Pressure improved over Persistence but STGCN had lower MAE over 97.76% of area. Northern pressure MAE was 0.7811 hPa versus 0.6594 hPa south. A high win fraction and a large mean improvement are different quantities.

## Fold variability

|Domain|F1|F2|F3|
|---|---:|---:|---:|
|PIGT skill (%)|10.192|10.235|12.242|
|STGCN skill (%)|7.582|8.044|10.936|
|PIGT excluding salinity (%)|7.569|8.058|8.827|
|STGCN excluding salinity (%)|7.777|9.087|10.892|

The annual ranking did not hold everywhere in each period. In shallow F3, STGCN reached 5.81% against 4.80% for PIGT. The eastern eight-field gap narrowed to about 0.07 pp in F3. Direction MAE favored STGCN in F1 and F3 and PIGT in F2. See [fold stability](spatial_fold_stability.csv) for regional MAE gaps and the area with consistent signs.

## Definitions and data products

Follow the [preregistered protocol](SPATIAL_EXTREME_PROTOCOL.md). Pooled node scores sum daily absolute errors, squared errors, signed residuals and counts before division. Bias is forecast minus observation. Direction uses the shortest residual in [−180,180) and circular mean via atan2 of pooled sine and cosine sums. A resultant ≤10⁻¹² times count is undefined. Zero denominators give NaN. Persistence-relative skill is 100 × (1 − MAE / persistence MAE). Aggregate skill averages field skills equally. Regional pooling uses weighted sums and valid weights before ratios and square roots. Differences are baseline minus PIGT errors, positive when PIGT has lower error. A mean of node RMSE differences is distinct from a difference of pooled regional RMSEs.

The [node summary](spatial_model_metrics.csv) shows unweighted node distributions. Full node tensors, daily sums, daily scores and paired differences live in ignored data/phase6/spatial with [axes and SHA-256](spatial_analysis_inventory.json). For Milestone 5 draw shared date indices within fold boundaries and sum daily.npy numerators and denominators before calculating metrics. Do not average daily skill or daily RMSE. No event masks were used to condition errors.

## Descriptive map guide

[Coverage](preliminary_maps/01.png) · [Regions](preliminary_maps/02.png) · [PIGT MAE](preliminary_maps/03.png) · [Skill](preliminary_maps/04.png) · [STGCN differences](preliminary_maps/05.png) · [Salinity](preliminary_maps/06.png) · [SST](preliminary_maps/07.png) · [Direction](preliminary_maps/08.png) · [Fold stability](preliminary_maps/09.png)

Cells use the nominal 1/12° grid without interpolation. Gray-brown is non-wet and pale gray is excluded water. Blue denotes positive differences or skill. Comparable panels within a map share scales. Physical fields of different units have individual color bars. Continuous limits use the 99th percentile of absolute values for display only. Full numerical values are preserved. Fold maps show averages of node-local skills, distinct from skill calculated after spatial pooling.

This single-seed retrospective analysis covers 366 days with overlapping training periods. Geographic cells and temporal folds are dependent. Differences are descriptive. No event analysis or statistical testing was performed.
