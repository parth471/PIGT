# Paired moving-block bootstrap

Positive values favor the candidate. All intervals are unadjusted 95% percentile intervals.
Each split uses 5,000 paired draws per length. Overlapping blocks start uniformly with replacement, never wrap and are truncated after 118 dates. All models and targets share the draws. Seven days is primary and fourteen days checks sensitivity.

Target effects are reference minus candidate MAE in physical units and as a percentage of reference MAE. Wind errors retain the audited shortest angular distance. Aggregate differences are candidate minus reference skill in percentage points, averaging eight target skills equally with persistence recomputed on every draw. Standard errors use the sample standard deviation of replicates.

## Validation aggregate skill differences (pp)

| Candidate | Reference | Estimate | 7-day CI | 14-day CI | Interpretation |
|---|---|---:|---:|---:|---|
| pigt_v3 | dlinear | +5.921 | [+3.504, +8.101] | [+3.363, +7.977] | positive |
| pigt_v3 | gru | +4.671 | [+3.625, +5.680] | [+3.756, +5.809] | positive |
| pigt_v3 | ridge | +4.521 | [+3.049, +5.739] | [+3.143, +5.715] | positive |
| pigt_v3 | stgcn | +2.442 | [+1.478, +3.282] | [+1.608, +3.232] | positive |
| pigt_v3_ensemble | pigt_v3 | +2.630 | [+2.405, +2.920] | [+2.391, +2.976] | positive |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | +0.686 | [+0.072, +1.324] | [+0.037, +1.372] | positive |
| pigt_v3_ensemble_ridge | stgcn | +5.758 | [+4.801, +6.657] | [+5.105, +6.580] | positive |

### Target intervals across both lengths

- absolute across 56 pairs and targets has 27 positive, 4 negative, 19 includes_zero, 4 structural_tie, 2 changed.
  - pigt_v3 vs ridge, wind_direction moves from includes_zero to positive.
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble, swh moves from includes_zero to positive.
- relative_pct across 56 pairs and targets has 27 positive, 4 negative, 19 includes_zero, 4 structural_tie, 2 changed.
  - pigt_v3 vs ridge, wind_direction moves from includes_zero to positive.
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble, swh moves from includes_zero to positive.

## Test aggregate skill differences (pp)

| Candidate | Reference | Estimate | 7-day CI | 14-day CI | Interpretation |
|---|---|---:|---:|---:|---|
| pigt_v3 | dlinear | +5.359 | [+2.518, +7.836] | [+2.443, +8.355] | positive |
| pigt_v3 | gru | +3.454 | [+2.128, +4.555] | [+2.261, +4.402] | positive |
| pigt_v3 | ridge | +3.895 | [+1.995, +5.680] | [+2.080, +5.907] | positive |
| pigt_v3 | stgcn | +3.015 | [+1.762, +4.400] | [+1.810, +4.367] | positive |
| pigt_v3_ensemble | pigt_v3 | +3.271 | [+2.946, +3.690] | [+2.952, +3.750] | positive |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | +0.568 | [-0.200, +1.324] | [-0.156, +1.317] | includes_zero |
| pigt_v3_ensemble_ridge | stgcn | +6.854 | [+5.790, +8.036] | [+5.855, +7.961] | positive |

### Target intervals across both lengths

- absolute across 56 pairs and targets has 26 positive, 2 negative, 23 includes_zero, 4 structural_tie, 1 changed.
  - pigt_v3 vs gru, sst moves from positive to includes_zero.
- relative_pct across 56 pairs and targets has 26 positive, 2 negative, 23 includes_zero, 4 structural_tie, 1 changed.
  - pigt_v3 vs gru, sst moves from positive to includes_zero.

## Milestone 5 correction

For hybrid versus ensemble, both splits and both lengths now use zero absolute and relative effects, SEs and limits for SST, salinity, V current and wind speed. The frozen ensemble share is one and node forecasts match exactly. Export residuals below 1e-9 caused a spurious negative validation V-current interval and positive historical wind-speed interval at both lengths. Sensitivity rows explicitly label all four structural ties. Milestone 4 already assigns p = 1. Source losses, reported raw means and aggregate estimates remain unchanged.

## Interpretation limits

Historical test dates were previously examined. This retrospective analysis provides no independent prospective confirmation. Validation informed checkpoint and blend selection. Intervals condition on the available trained models and evaluated dates. Averaging daily errors over seeds 7, 21 and 42 does not quantify uncertainty across future training runs. Ensemble and hybrid losses come from their separate forecasts. Frozen blend endpoints can create exact ties.

Each split covers only 118 consecutive days. Nonstationarity and seasonal changes can weaken block bootstrap assumptions. Non-circular blocks give boundary dates less representation. No multiplicity adjustment or formal tests were performed. Interval directions are descriptive. See [the audit](data_audit.md) for spatial coverage and provenance limitations.
