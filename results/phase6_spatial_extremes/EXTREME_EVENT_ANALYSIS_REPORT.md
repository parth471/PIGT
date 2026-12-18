# Phase 6 | Extreme-event forecasting in 2024

Standalone PIGT v3 had the lowest conditional MAE and highest detection CSI for both salinity tails across all three frozen threshold settings. High SST gave a different picture. Ridge had the lowest high-SST MAE and PIGT fell below Persistence under the strict cutoff. During observed compound extremes, PIGT had the lowest pooled wind-speed error while GRU had the highest pooled detection CSI.

These are descriptive results for retrospective seed-42 forecasts on 12,225 retained nodes. Neither individual grid cells nor contiguous event runs provide independent trials. No tests, bootstrap estimates or significance claims are included.

## Primary pooled errors

Cosine-latitude weights apply throughout unless specified. Each entry is the MAE on observed event node-days. The last column gives PIGT MAE on eligible non-events. Salinity uses 10⁻³ units. Directions use shortest arcs. The current endpoint is magnitude.

|Condition (unit)|Persistence|Ridge|GRU|DLinear|STGCN|PIGT|PIGT non-event|
|---|---:|---:|---:|---:|---:|---:|---:|
|High SST (°C)|0.1172|0.1107|0.1140|0.1130|0.1162|0.1143|0.0891|
|Low salinity|0.3223|0.3011|0.3045|0.3018|0.2920|0.2038|0.0943|
|High salinity|0.1080|0.1105|0.1155|0.1049|0.1242|0.0864|0.1052|
|Strong current (m/s)|0.1087|0.1274|0.1219|0.1291|0.1127|0.1124|0.0669|
|High waves (m)|0.3668|0.3449|0.3246|0.3669|0.3358|0.3371|0.1502|
|Strong wind (m/s)|1.2799|1.3467|1.3016|1.4363|1.2833|1.2632|0.9141|
|Low pressure (hPa)|1.0561|0.9004|1.0357|0.9535|0.9835|1.0131|0.6736|
|Strong-wind direction (°)|11.1122|9.8179|9.0228|10.5335|8.4438|8.7487|17.2196|
|Calm direction (°)|71.7922|76.1387|77.5276|74.9774|77.7391|83.4892|16.5579|
|Other direction (°)|17.0167|16.6866|16.9279|16.8001|16.5659|17.2176|8.7747|
|Compound wind (m/s)|1.4469|1.4710|1.3133|1.6245|1.3217|1.2368|0.9318|

![Conditional MAE skill](preliminary_extremes/skill_pct_event.png)

Low-salinity errors more than doubled relative to the PIGT control population, yet the reduction relative to Persistence reached 36.77%. High-salinity skill was 19.96%. High-SST skill was only 2.49%, substantially below the 14.14% all-day spatial result. The event and control populations have different dates and geography. Their contrasts cannot identify causal effects.

Wave MAE rose from 0.1502 to 0.3371 m and wind-speed MAE from 0.9141 to 1.2632 m/s. GRU led on high-wave error. PIGT led on strong-wind error by a small margin while Persistence detected strong winds better by CSI. Direction error was smaller during strong winds, with STGCN lowest. The 121 calm observations span only five dates and give little basis for generalization.

In 14,262 shallow strong-current node-days, PIGT magnitude MAE rose from 0.0675 to 0.1089 m/s, against Persistence at 0.0955 m/s. PIGT skill was −14.05% shallow versus −3.01% deeper. Absolute event MAE was slightly larger in deeper water (0.1126 m/s). The shallow weakness concerns relative skill. Milestone 3 component scores measure different quantities. Bathymetry does not establish coastal distance.

## Primary detection

The same node and fold cutoffs classify forecasts and observations. Precision measures the fraction of alarms confirmed, recall the fraction of observed events detected. F1 is their harmonic score and CSI divides hits by hits plus misses plus false alarms. Calculations use pooled weighted counts. Full weighted and unweighted confusion matrices appear in [detection metrics](extreme_event_detection_metrics.csv).

|Event|PIGT precision|Recall|F1|CSI|Highest CSI|
|---|---:|---:|---:|---:|---|
|High SST|0.9462|0.9184|0.9321|0.8728|Ridge 0.8759|
|Low salinity|0.9315|0.9128|0.9220|0.8553|PIGT 0.8553|
|High salinity|0.8361|0.8101|0.8229|0.6991|PIGT 0.6991|
|Strong current|0.8258|0.7099|0.7635|0.6174|STGCN 0.6214|
|High waves|0.7516|0.6543|0.6996|0.5380|GRU 0.5604|
|Strong wind|0.7090|0.5692|0.6315|0.4614|Persistence 0.4744|
|Low pressure|0.8551|0.7760|0.8136|0.6858|GRU 0.6930|
|Compound|0.7058|0.6500|0.6767|0.5114|GRU 0.5141|

![Detection CSI](preliminary_extremes/csi.png)

## Compound exposure and detection

The frozen compound definition requires simultaneous high daily wind speed, high significant wave height and low pressure at one node and date. These are relative distributional extremes. No cyclone or independently verified storm attribution is available. F2 accounts for 122,502 of 139,651 exposed node-days (87.7%) and 39 of 52 dates. F3 contributes 17,149 node-days on 13 dates. F1 has no observed positives and no predicted positives. Its event errors and detection ratios are undefined. F3 falls short of the 20-date gate. Its estimates remain descriptive.

|Model|Wind MAE F2|Wind MAE F3|Pooled wind MAE|Pooled control|Precision|Recall|F1|CSI|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Persistence|1.3103|2.4233|1.4469|0.9569|0.6542|0.6485|0.6514|0.4830|
|Ridge|1.3573|2.2839|1.4710|0.9102|0.7090|0.6129|0.6575|0.4897|
|GRU|1.1722|2.3225|1.3133|0.8915|0.7162|0.6456|0.6791|0.5141|
|DLinear|1.4906|2.5824|1.6245|0.9020|0.7218|0.5458|0.6216|0.4510|
|STGCN|1.2227|2.0297|1.3217|0.9119|0.7422|0.6237|0.6778|0.5126|
|PIGT|1.1000|2.2156|1.2368|0.9318|0.7058|0.6500|0.6767|0.5114|

PIGT recorded 90,830 hits, 37,865 false alarms, 4,296,834 correct negatives and 48,821 misses before weighting. Its CSI declined from 0.5531 in F2 to 0.2350 in F3. STGCN had the lowest F3 compound wind error. The pooled result cannot establish uniform reliability.

### All target MAEs during compound conditions

Only wind speed is the preregistered compound error endpoint. Other fields are descriptive diagnostics.

|Target|Persistence|Ridge|GRU|DLinear|STGCN|PIGT|PIGT control|
|---|---:|---:|---:|---:|---:|---:|---:|
|SST (°C)|0.1486|0.1100|0.1164|0.1365|0.1129|0.0954|0.0914|
|Salinity|0.1516|0.1391|0.1441|0.1367|0.1436|0.1128|0.1043|
|East current (m/s)|0.1065|0.0956|0.0906|0.1010|0.0916|0.0915|0.0696|
|North current (m/s)|0.0999|0.0917|0.0879|0.0940|0.0827|0.0845|0.0705|
|Wave height (m)|0.3946|0.3699|0.3341|0.4132|0.3471|0.3554|0.1564|
|Wind speed (m/s)|1.4469|1.4710|1.3133|1.6245|1.3217|1.2368|0.9318|
|Direction (°)|14.0110|11.6723|10.3772|12.7139|8.7580|9.7480|16.7788|
|Pressure (hPa)|1.3473|1.0665|1.2724|1.0818|1.1629|1.3551|0.6886|

### Geographic distribution of compound conditions

|Region|Node-days|Dates|PIGT wind MAE (m/s)|Skill (%)|CSI|
|---|---:|---:|---:|---:|---:|
|Domain|139651|52|1.2368|14.52|0.5114|
|Shallow|2897|35|1.2622|6.48|0.4133|
|Deeper|136754|50|1.2363|14.68|0.5136|
|South|72302|36|1.1619|5.04|0.4911|
|North|67349|40|1.3189|22.03|0.5334|
|West|39404|42|1.3013|−0.37|0.4339|
|East|100247|41|1.2113|19.58|0.5430|

Dates overlap across regions. Most exposure occurred in the east and in deeper water. Western wind skill was slightly negative. This variation and the F3 deterioration qualify the domain average.

## Sensitivity and reporting limits

|PIGT MAE skill (%)|Broad|Primary|Strict|Primary equal-node|
|---|---:|---:|---:|---:|
|High SST|6.72|2.49|−0.87|2.51|
|Low salinity|36.20|36.77|36.80|36.76|
|High salinity|22.55|19.96|16.89|19.91|
|Strong current|−1.28|−3.44|−5.84|−3.50|
|High waves|10.02|8.07|4.61|8.19|
|Strong wind|3.65|1.31|0.35|1.35|
|Low pressure|11.96|4.06|−5.56|4.22|
|Strong-wind direction|17.96|21.27|24.44|21.37|
|Calm direction|−16.29|−16.29|−16.29|−16.41|
|Other direction|−1.74|−1.18|−0.88|−1.20|
|Compound|17.97|14.52|10.95|14.61|

The lowest-MAE model for each domain event stayed the same across threshold levels. The highest CSI changed for high SST (PIGT, Ridge, Ridge), high waves (Ridge, GRU, GRU) and low pressure (STGCN, GRU, Ridge), in broad-to-strict order. Equal weights retained every primary domain MAE and CSI leader. Daily averaging, short training histories and seasonality limit interpretation.

[The frozen protocol](SPATIAL_EXTREME_PROTOCOL.md) defines the observed gates of 100 node-days, 20 dates, 10 affected nodes, four occupied fold-local weekly bins and at least two represented folds for pooling. Of 77 primary region-event combinations, both classes passed for 39 in F1, 69 in F2, 57 in F3 and 69 pooled. These flags concern observed support only. Future valid-resample gates still apply. Undefined metrics remain NA, including zero denominators. Non-events exclude unknown observations and are specific to each mask. All errors pool weighted sums before division or square root. MAE skill uses Persistence on exactly the same subset. Raw confusion counts use equal nodes.

Use the [inventory](extreme_analysis_inventory.json) for daily array axes and checksums. For Milestone 5 resample complete dates in the sum arrays with identical multiplicities within each fold. Recalculate ratios and contrasts from the resulting sums. Daily paired scores alone cannot reconstruct nonlinear pooled scores. No new hypothesis families have been added.
