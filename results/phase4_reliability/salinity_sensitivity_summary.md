# Salinity sensitivity

These are evaluation-only comparisons. Positive effects favor the candidate. All changes are seven minus eight targets in percentage points (pp). Salinity contributes its persistence-relative skill divided by eight. For a pair, the full effect equals this contribution difference plus 7/8 of the reduced effect. Removing salinity therefore also reweights the remaining targets. Retention and salinity share are undefined for nonpositive original gains.

Both configurations share 5,000 paired non-circular moving-block draws per split and length, seed 42. Each draw recomputes persistence means. Daily wins instead use fixed split persistence means, tolerance 1e-9 pp and half credit for ties in adjusted rates. All 95% percentile intervals are marginal. Change intervals are descriptive. Two-sided centered tests use (1 + exceedances)/5001. Holm at 0.05 covers seven reduced effects separately per split and length. These are sensitivity families. BH results are exploratory.

## Validation

Salinity accounts for 37.0% to 106.6% of standalone v3's original baseline gaps. Without it, 3 of four baseline comparisons favor standalone v3 after Holm correction at one or both lengths.

- pigt_v3_ensemble vs pigt_v3 retains +2.189 pp. Holm favors the candidate at 2 of two block lengths.
- pigt_v3_ensemble_ridge vs pigt_v3_ensemble retains +0.784 pp. Holm favors the candidate at 0 of two block lengths.
- pigt_v3_ensemble_ridge vs stgcn retains +2.787 pp. Holm favors the candidate at 2 of two block lengths.

A retained percentage above 100 can arise from reweighting alone. The hybrid and ensemble have identical salinity forecasts, so the gap between them scales by 8/7 when salinity is excluded.

- 8 targets in descending descriptive skill order — pigt_v3_ensemble_ridge, pigt_v3_ensemble, pigt_v3, stgcn, ridge, gru, dlinear, persistence
- 7 targets in descending descriptive skill order — pigt_v3_ensemble_ridge, pigt_v3_ensemble, stgcn, pigt_v3, gru, ridge, dlinear, persistence

| Candidate | Reference | 8 pp | 7 pp | Salinity pp | Retained % | Wins % (8 to 7) |
|---|---|---:|---:|---:|---:|---:|
| pigt_v3 | stgcn | +2.442 | -0.185 | +2.604 | -7.6 | 61.9 to 50.8 |
| pigt_v3 | gru | +4.671 | +1.740 | +3.148 | 37.3 | 87.3 to 62.7 |
| pigt_v3 | dlinear | +5.921 | +4.265 | +2.190 | 72.0 | 73.7 to 66.1 |
| pigt_v3 | ridge | +4.521 | +2.310 | +2.500 | 51.1 | 76.3 to 66.1 |
| pigt_v3_ensemble | pigt_v3 | +2.630 | +2.189 | +0.715 | 83.2 | 100.0 to 100.0 |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | +0.686 | +0.784 | +0.000 | 114.3 | 59.3 to 59.3 |
| pigt_v3_ensemble_ridge | stgcn | +5.758 | +2.787 | +3.319 | 48.4 | 89.8 to 71.2 |

| Candidate | Reference | Days | Reduced CI | Change CI | Raw p | Holm p | Conclusion |
|---|---|---:|---:|---:|---:|---:|---|
| pigt_v3 | stgcn | 7 | [-1.218, +0.658] | [-2.957, -2.407] | 0.692262 | 0.692262 | Insufficient adjusted evidence of a difference |
| pigt_v3 | gru | 7 | [+0.740, +2.665] | [-3.233, -2.695] | 0.001200 | 0.005999 | Adjusted evidence favoring candidate |
| pigt_v3 | dlinear | 7 | [+1.544, +6.761] | [-2.151, -1.167] | 0.002400 | 0.009598 | Adjusted evidence favoring candidate |
| pigt_v3 | ridge | 7 | [+0.634, +3.630] | [-2.540, -1.916] | 0.004399 | 0.013197 | Adjusted evidence favoring candidate |
| pigt_v3_ensemble | pigt_v3 | 7 | [+1.971, +2.417] | [-0.553, -0.375] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | 7 | [+0.083, +1.513] | [+0.010, +0.189] | 0.033593 | 0.067187 | Insufficient adjusted evidence of a difference |
| pigt_v3_ensemble_ridge | stgcn | 7 | [+1.684, +3.764] | [-3.376, -2.725] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |
| pigt_v3 | stgcn | 14 | [-1.076, +0.505] | [-2.981, -2.427] | 0.661868 | 0.661868 | Insufficient adjusted evidence of a difference |
| pigt_v3 | gru | 14 | [+0.846, +2.740] | [-3.232, -2.724] | 0.000400 | 0.002000 | Adjusted evidence favoring candidate |
| pigt_v3 | dlinear | 14 | [+1.368, +6.582] | [-2.207, -1.124] | 0.002799 | 0.008398 | Adjusted evidence favoring candidate |
| pigt_v3 | ridge | 14 | [+0.831, +3.459] | [-2.497, -1.949] | 0.001600 | 0.006399 | Adjusted evidence favoring candidate |
| pigt_v3_ensemble | pigt_v3 | 14 | [+1.951, +2.437] | [-0.587, -0.381] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | 14 | [+0.042, +1.568] | [+0.005, +0.196] | 0.044991 | 0.089982 | Insufficient adjusted evidence of a difference |
| pigt_v3_ensemble_ridge | stgcn | 14 | [+1.952, +3.667] | [-3.431, -2.744] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |

0 of seven adjusted conclusions changed between 7-day and 14-day blocks.

## Test

Salinity accounts for 59.0% to 97.6% of standalone v3's original baseline gaps. Without it, 0 of four baseline comparisons favor standalone v3 after Holm correction at one or both lengths.

- pigt_v3_ensemble vs pigt_v3 retains +3.322 pp. Holm favors the candidate at 2 of two block lengths.
- pigt_v3_ensemble_ridge vs pigt_v3_ensemble retains +0.649 pp. Holm favors the candidate at 0 of two block lengths.
- pigt_v3_ensemble_ridge vs stgcn retains +4.298 pp. Holm favors the candidate at 2 of two block lengths.

A retained percentage above 100 can arise from reweighting alone. The hybrid and ensemble have identical salinity forecasts, so the gap between them scales by 8/7 when salinity is excluded.

- 8 targets in descending descriptive skill order — pigt_v3_ensemble_ridge, pigt_v3_ensemble, pigt_v3, stgcn, gru, ridge, dlinear, persistence
- 7 targets in descending descriptive skill order — pigt_v3_ensemble_ridge, pigt_v3_ensemble, pigt_v3, gru, stgcn, ridge, dlinear, persistence

| Candidate | Reference | 8 pp | 7 pp | Salinity pp | Retained % | Wins % (8 to 7) |
|---|---|---:|---:|---:|---:|---:|
| pigt_v3 | stgcn | +3.015 | +0.327 | +2.728 | 10.9 | 73.7 to 52.5 |
| pigt_v3 | gru | +3.454 | +0.095 | +3.371 | 2.7 | 78.8 to 55.9 |
| pigt_v3 | dlinear | +5.359 | +2.513 | +3.159 | 46.9 | 71.2 to 53.4 |
| pigt_v3 | ridge | +3.895 | +0.762 | +3.229 | 19.6 | 68.6 to 51.7 |
| pigt_v3_ensemble | pigt_v3 | +3.271 | +3.322 | +0.364 | 101.6 | 100.0 to 100.0 |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | +0.568 | +0.649 | +0.000 | 114.3 | 52.5 to 52.5 |
| pigt_v3_ensemble_ridge | stgcn | +6.854 | +4.298 | +3.092 | 62.7 | 93.2 to 79.7 |

| Candidate | Reference | Days | Reduced CI | Change CI | Raw p | Holm p | Conclusion |
|---|---|---:|---:|---:|---:|---:|---|
| pigt_v3 | stgcn | 7 | [-1.121, +1.878] | [-2.970, -2.425] | 0.675265 | 1.000000 | Insufficient adjusted evidence of a difference |
| pigt_v3 | gru | 7 | [-1.366, +1.289] | [-3.631, -3.133] | 0.887622 | 1.000000 | Insufficient adjusted evidence of a difference |
| pigt_v3 | dlinear | 7 | [-0.666, +5.191] | [-3.253, -2.514] | 0.086183 | 0.430914 | Insufficient adjusted evidence of a difference |
| pigt_v3 | ridge | 7 | [-1.287, +2.562] | [-3.459, -2.899] | 0.423315 | 1.000000 | Insufficient adjusted evidence of a difference |
| pigt_v3_ensemble | pigt_v3 | 7 | [+2.963, +3.777] | [-0.001, +0.116] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | 7 | [-0.228, +1.513] | [-0.029, +0.189] | 0.139172 | 0.556689 | Insufficient adjusted evidence of a difference |
| pigt_v3_ensemble_ridge | stgcn | 7 | [+3.097, +5.664] | [-2.802, -2.308] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |
| pigt_v3 | stgcn | 14 | [-1.087, +1.842] | [-3.005, -2.378] | 0.668066 | 1.000000 | Insufficient adjusted evidence of a difference |
| pigt_v3 | gru | 14 | [-1.269, +1.169] | [-3.676, -3.085] | 0.878024 | 1.000000 | Insufficient adjusted evidence of a difference |
| pigt_v3 | dlinear | 14 | [-0.651, +5.693] | [-3.276, -2.491] | 0.130174 | 0.650870 | Insufficient adjusted evidence of a difference |
| pigt_v3 | ridge | 14 | [-1.156, +2.738] | [-3.482, -2.868] | 0.450110 | 1.000000 | Insufficient adjusted evidence of a difference |
| pigt_v3_ensemble | pigt_v3 | 14 | [+2.976, +3.854] | [-0.002, +0.128] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | 14 | [-0.178, +1.506] | [-0.022, +0.188] | 0.137373 | 0.650870 | Insufficient adjusted evidence of a difference |
| pigt_v3_ensemble_ridge | stgcn | 14 | [+3.191, +5.562] | [-2.825, -2.269] | 0.000200 | 0.001400 | Adjusted evidence favoring candidate |

0 of seven adjusted conclusions changed between 7-day and 14-day blocks.

## Prior corrections and limitations

The [bootstrap correction](bootstrap_summary.md) verifies frozen hybrid endpoints against node forecasts. Only derived target contrasts and sensitivity labels were corrected. Original daily losses and aggregate definitions were preserved.

Historical results are retrospective. Validation informed selection. Adjustment cannot remove selection bias or provide independent prospective confirmation. Inference conditions on existing models and 118 consecutive dates per split. Seed averages do not quantify future training variation. Block inference is approximate and sensitive to temporal dependence, seasonality, nonstationarity and boundary representation. A non-rejection does not establish equivalence. Rankings are descriptive only. All [audit limitations](data_audit.md) and [testing limitations](significance_summary.md) apply.
