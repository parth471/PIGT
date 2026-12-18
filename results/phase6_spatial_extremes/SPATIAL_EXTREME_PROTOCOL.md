# Phase 6 | Frozen spatial and event protocol

## Scope and geography

This retrospective protocol is fixed before Phase 6 error comparisons. Earlier Phase 5 results are public. No independent holdout or multi-seed inference is implied. Use all six saved runs per fold, Configuration B, seed 42, target order and units in phase6_experiment_config.json. Never refit models. Verify the Milestone 1 inventory and Phase 5 digests first.

Use all 12,225 ordered wet nodes, depth ≤200 m versus >200 m, latitude <15°N versus ≥15°N and longitude <85°E versus ≥85°E. These are three overlapping partitions of the same domain. No crossing of partitions is confirmatory. The 177 unmodeled wet cells remain missing, distinct from 2,239 other grid cells. Shallow denotes depth only. Defer coast-distance strata until validated shoreline geometry exists.

Primary weights are cosine latitude, normalized over eligible node-days in each estimate. Equal nodes are a sensitivity check. Approximate area is cos(latitude) times (6371.0088 × π / 2160)² km² per nominal cell. This covers grid cells represented by their centers without partial-cell adjustment. Report bounds, depth quartiles and coverage in regional_support.csv.

## Fit and label rules

Use Phase 5 fold_windows.csv train targets intersected with fold-specific usable_days.npy. The last training input precedes its target by one day. F3 uses 6–12 July 2024 to forecast 13 July. Its feature cutoff is 12 July and its target cutoff is 13 July. Later folds may legitimately train on earlier evaluation dates. Within each fold exclude inner selection and outer observations from fitting. Use only finite observed daily.npy fields at graph indices. Never use input fills or prediction values. Require ≥300 valid training dates per node and derived field or stop. Magnitude requires both current components on the same day before calculating hypot(u,v).

Fit empirical quantiles separately at every retained node and fold. For n sorted values, interpolate linearly between adjacent zero-based ranks around (n−1)q. Primary lower/upper probabilities are .05/.95, broad .10/.90, strict .025/.975. Strict inequalities exclude threshold ties from events but retain them among eligible controls. Constant training samples have equal thresholds. Only genuinely different values beyond that constant trigger tails. No seasonal correction. These are local distributional extremes, without cyclone or marine heatwave attribution.

Use upper tails for SST, salinity, current speed, significant wave height and wind speed. Use lower tails for salinity and pressure. Compound means strong wind AND high waves AND low pressure at the same node and date. Require all three fields. Missing components yield unknown even if another component fails the event. Use frozen cutoffs on outer truth only. For later detection apply those same physical cutoffs separately to forecasts. Never condition error samples on predicted events.

Direction reliability requires valid angular truth and speed. Exclude undefined angles and speed below 1e−6 m/s. Use a fixed operational calm band [1e−6, 0.5) m/s for diagnostics, not a locally fitted physical boundary. At ≥0.5 m/s use strong if above the selected upper wind threshold, other otherwise. Calm takes precedence. Phase 5's direction validity also reflects its vector-mean calm guard. Daily scalar speed and vector magnitude differ. Interpret calm angles cautiously. Never classify missing labels as negatives.

## Shared masks and support

Store thresholds, per-field counts, train dates, node IDs, outer dates and one unsigned-byte mask cube per level under data/phase6/F1 through F3. See extreme_event_definitions.json for axes and ordering. Codes 0, 1 and 255 mean eligible negative, positive and unknown. Require identical outer dates, nodes, truth and validity digests across models. All six models must reference the same mask. No predictions are copied. Threshold and mask digests are in extreme_threshold_inventory.json.

For each fold × level × event × region report eligible and positive node-days, distinct active dates, unique affected nodes, their union area, summed daily km²-days, peak daily area, unweighted frequency and cosine-weighted area-time frequency. The denominator includes only eligible observations. An episode is a maximal run of consecutive dates with any event in that region. One inactive day separates runs. Break at fold boundaries. The affected node may change. Runs are descriptive and neither independent events nor storm tracks.

## Future estimands

Use the same valid paired population for all models. Require finite aligned forecasts or fail verification. Compute weighted sums across all eligible node-days before division. MAE averages absolute errors. RMSE takes the square root of mean squared error. Direction uses ((forecast − truth + 180) mod 360) − 180 degrees before absolute value or squaring. For regional fields use the eight native targets. Primary skill is 100 × (1 − MAE / persistence MAE), undefined for zero denominator. Average target skills equally for eight and seven excluding salinity. Do not silently drop undefined targets. Report folds separately and pool by weighted support, recomputing ratios. Equal-fold summaries are descriptive.

For each of 11 masks compare positive and eligible negative subsets separately. Use the corresponding scalar field, current speed for strong current, circular direction for each direction regime and wind speed for compound. Other compound components are descriptive. Non-event is the complement within eligible support for that mask, so another direction regime can be a control. Report absolute errors, skill and paired contrasts. For eight binary detections (all masks except direction regimes), form weighted hits H, misses M and false alarms A on the entire eligible population. Precision = H/(H+A), recall = H/(H+M), F1 = 2H/(2H+A+M), CSI = H/(H+A+M). Zero denominators are undefined. No-event truth precludes detection inference.

## Prespecified inference

Primary comparisons pool the three folds using cosine weights, primary tails and seven-day blocks. Positive effects favor standalone PIGT v3. Subtract its error from each reference error, and subtract reference skill or CSI from its score. References are Persistence, Ridge, GRU, DLinear and STGCN. Six separate two-sided Holm families at 0.05:

- Regional MAE and RMSE separately, each 7 regions × 8 targets × 5 references = 280.
- Aggregate skill, 7 × 2 salinity sets × 5 = 70.
- Conditional MAE and RMSE separately, each 7 × 11 masks × 2 conditions × 5 = 770.
- Detection CSI, 7 × 8 definitions × 5 = 280.

Fold results, alternative weights, block length 14, tail sensitivities, precision, recall, F1 and other contrasts are descriptive robustness checks. No selection across settings. No joint error guarantee across families.

Require ≥100 eligible positive node-days, ≥20 active dates, ≥10 distinct affected nodes and ≥4 occupied nonoverlapping seven-day bins starting at each fold's first outer day, including the last partial bin. Apply these minima to the relevant conditioned subset, and require both classes for detection or positive-versus-negative interpretation. For pooled tests sum bin counts across folds and count distinct nodes by geographic ID. Require at least two folds represented for pooled event inference. These are conservative reporting gates, not proofs of independent sampling. Sparse cells get support and descriptive point estimates where defined, no significance claims.

Use 5,000 paired moving-block draws with NumPy default_rng(42) reset per block length. Process F1, F2, F3 in order. Sample noncircular contiguous starts uniformly with replacement within each fold, truncate only the last block to original length. Apply the same date multiplicities to whole spatial fields, models, masks and references. Keep thresholds fixed. Recompute weighted denominators, nonlinear scores and pooled contrasts per draw. Never treat nodes, episodes or overlapping training folds as independent replicates.

For each contrast discard draws with zero required support, undefined denominators or nonfinite estimates. Never substitute zeros. Publish valid count and fraction out of 5,000. Require at least 4,750 valid paired replicates plus the observed support gates. Otherwise withhold inferential intervals and tests. Retain suppressed hypotheses as p=1 in the original Holm family. For supported contrasts use marginal percentile 95% intervals and centered two-sided p = (1 + count of |draw − observed| ≥ |observed|)/(1 + valid draws). Only Holm-adjusted tests can support significance. Interpret uncertainty conditional on these fitted forecasts and this examined year.
