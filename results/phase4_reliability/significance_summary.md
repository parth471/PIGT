# Daily wins and paired tests

Positive effects favor the candidate. Daily wins use lower MAE with absolute tie tolerance 1e-9 in target units or percentage points (pp). All 118 days count. Adjusted wins give ties half credit. Aggregate daily improvements average eight percentage differences scaled by fixed split persistence means. This avoids mixing physical units. Frequency and magnitude answer different questions.

Unadjusted 95% percentile win intervals use the same paired draws as Milestone 3. The effect test uses mean reference minus candidate MAE per target, preserving circular wind errors. Aggregate skill differences recompute persistence on every draw. For each statistic T the two-sided approximate p-value is (1 + count of |T* − T| ≥ |T|) / 5001. Resolution is 1/5001. Each draw samples overlapping non-circular blocks with replacement and truncates to 118 dates.

Holm controls each family at 0.05. Seven historical 7-day aggregate tests are primary and 56 target tests secondary. Validation is exploratory. Each split, level and block length has its own correction. Fourteen days checks sensitivity. BH columns are exploratory only. Intervals are marginal. Insufficient evidence does not establish equivalence.

## Validation aggregate results

| Candidate | Reference | Effect pp | Win % [7-day CI] | Raw / Holm 7 | Raw / Holm 14 |
|---|---|---:|---:|---:|---:|
| pigt_v3 | stgcn | +2.442 | 61.9 [52.5, 70.3] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3 | gru | +4.671 | 87.3 [81.4, 93.2] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3 | dlinear | +5.921 | 73.7 [61.0, 82.2] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3 | ridge | +4.521 | 76.3 [66.1, 83.9] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3_ensemble | pigt_v3 | +2.630 | 100.0 [100.0, 100.0] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | +0.686 | 59.3 [50.8, 68.6] | 0.033593 / 0.033593 | 0.044991 / 0.044991 |
| pigt_v3_ensemble_ridge | stgcn | +5.758 | 89.8 [83.1, 95.8] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |

### Target conclusions by block length

**7 days**

- Adjusted evidence favoring candidate (23)
  - pigt_v3 vs dlinear — sst, salinity, u_current, v_current
  - pigt_v3 vs gru — sst, salinity, v_current
  - pigt_v3 vs ridge — sst, salinity, u_current, v_current
  - pigt_v3 vs stgcn — sst, salinity
  - pigt_v3_ensemble vs pigt_v3 — sst, salinity, u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs stgcn — sst, salinity
- Adjusted evidence favoring reference (2)
  - pigt_v3 vs stgcn — u_current, pressure
- Insufficient adjusted evidence of a difference (27)
  - pigt_v3 vs dlinear — swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs gru — u_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs ridge — swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs stgcn — v_current, swh, wind_speed, wind_direction
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — u_current, swh, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs stgcn — u_current, v_current, swh, wind_speed, wind_direction, pressure
- Structural tie (4)
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — sst, salinity, v_current, wind_speed

**14 days**

- Adjusted evidence favoring candidate (23)
  - pigt_v3 vs dlinear — sst, salinity, u_current, v_current
  - pigt_v3 vs gru — sst, salinity, v_current
  - pigt_v3 vs ridge — sst, salinity, u_current, v_current
  - pigt_v3 vs stgcn — sst, salinity
  - pigt_v3_ensemble vs pigt_v3 — sst, salinity, u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs stgcn — sst, salinity
- Adjusted evidence favoring reference (2)
  - pigt_v3 vs stgcn — u_current, pressure
- Insufficient adjusted evidence of a difference (27)
  - pigt_v3 vs dlinear — swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs gru — u_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs ridge — swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs stgcn — v_current, swh, wind_speed, wind_direction
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — u_current, swh, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs stgcn — u_current, v_current, swh, wind_speed, wind_direction, pressure
- Structural tie (4)
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — sst, salinity, v_current, wind_speed

0 of 63 Holm conclusions changed with block length.
- At 7 days Holm rejects 7 of 7 aggregate nulls. Exploratory BH rejects 29 of 56 target nulls.
- At 14 days Holm rejects 7 of 7 aggregate nulls. Exploratory BH rejects 29 of 56 target nulls.

## Test aggregate results

| Candidate | Reference | Effect pp | Win % [7-day CI] | Raw / Holm 7 | Raw / Holm 14 |
|---|---|---:|---:|---:|---:|
| pigt_v3 | stgcn | +3.015 | 73.7 [63.6, 82.2] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3 | gru | +3.454 | 78.8 [67.8, 89.0] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3 | dlinear | +5.359 | 71.2 [60.2, 80.5] | 0.000200 / 0.001400 | 0.000400 / 0.001400 |
| pigt_v3 | ridge | +3.895 | 68.6 [56.8, 79.7] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3_ensemble | pigt_v3 | +3.271 | 100.0 [100.0, 100.0] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |
| pigt_v3_ensemble_ridge | pigt_v3_ensemble | +0.568 | 52.5 [42.4, 61.9] | 0.139172 / 0.139172 | 0.137373 / 0.137373 |
| pigt_v3_ensemble_ridge | stgcn | +6.854 | 93.2 [88.1, 97.5] | 0.000200 / 0.001400 | 0.000200 / 0.001400 |

### Target conclusions by block length

**7 days**

- Adjusted evidence favoring candidate (21)
  - pigt_v3 vs dlinear — salinity, u_current, v_current
  - pigt_v3 vs gru — salinity
  - pigt_v3 vs ridge — salinity, u_current, v_current
  - pigt_v3 vs stgcn — sst, salinity
  - pigt_v3_ensemble vs pigt_v3 — sst, salinity, u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — swh
  - pigt_v3_ensemble_ridge vs stgcn — sst, salinity, swh
- Insufficient adjusted evidence of a difference (31)
  - pigt_v3 vs dlinear — sst, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs gru — sst, u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs ridge — sst, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs stgcn — u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — u_current, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs stgcn — u_current, v_current, wind_speed, wind_direction, pressure
- Structural tie (4)
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — sst, salinity, v_current, wind_speed

**14 days**

- Adjusted evidence favoring candidate (22)
  - pigt_v3 vs dlinear — salinity, u_current, v_current
  - pigt_v3 vs gru — salinity
  - pigt_v3 vs ridge — salinity, u_current, v_current
  - pigt_v3 vs stgcn — sst, salinity
  - pigt_v3_ensemble vs pigt_v3 — sst, salinity, u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — swh
  - pigt_v3_ensemble_ridge vs stgcn — sst, salinity, swh, wind_direction
- Insufficient adjusted evidence of a difference (30)
  - pigt_v3 vs dlinear — sst, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs gru — sst, u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs ridge — sst, swh, wind_speed, wind_direction, pressure
  - pigt_v3 vs stgcn — u_current, v_current, swh, wind_speed, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — u_current, wind_direction, pressure
  - pigt_v3_ensemble_ridge vs stgcn — u_current, v_current, wind_speed, pressure
- Structural tie (4)
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble — sst, salinity, v_current, wind_speed

1 of 63 Holm conclusions changed with block length.
- pigt_v3_ensemble_ridge vs stgcn, wind_direction moved from Insufficient adjusted evidence of a difference (Holm p = 0.326335) to Adjusted evidence favoring candidate (Holm p = 0.027994).
- At 7 days Holm rejects 6 of 7 aggregate nulls. Exploratory BH rejects 24 of 56 target nulls.
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble has insufficient adjusted evidence.
- At 14 days Holm rejects 6 of 7 aggregate nulls. Exploratory BH rejects 26 of 56 target nulls.
  - pigt_v3_ensemble_ridge vs pigt_v3_ensemble has insufficient adjusted evidence.

Exact equality and 1e-9 tolerance differed in 4 daily summary rows. Hybrid versus ensemble structural ties require both a frozen ensemble share of one and exact node forecast equality. Exported V-current and wind-speed daily MAEs differ by up to 5.48e-10 despite identical forecasts. This motivated the tolerance. Raw daily summaries retain those residuals. Verified target effects are set to zero with p = 1 in every family.

## Limits

Historical results are retrospective. Correction cannot remove selection bias. Validation informed model selection. No independent prospective confirmation has been performed. Inference conditions on these trained models and dates. Seed averaging does not measure future training variability. Only 118 consecutive days per split are available. Approximate block inference assumes blocks capture dependence and that the series is sufficiently stable. Seasonality, nonstationarity and underrepresentation of boundary dates may affect results. The [audit](data_audit.md) and [bootstrap limitations](bootstrap_summary.md) still apply.
