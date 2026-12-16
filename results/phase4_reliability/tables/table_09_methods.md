Historical evaluation protocol and paired inference settings.

| Setting | Specification |
|---|---|
| Historical dates | 2024-09-05 to 2024-12-31 |
| Days | 118 |
| Models | Persistence, Ridge, GRU, DLinear, STGCN, PIGT v3, Ensemble, Hybrid |
| Targets | SST, Salinity, U current, V current, Wave height, Wind speed, Wind direction, Pressure |
| Standalone | Mean daily losses across seeds 7, 21 and 42 |
| Skill | Equal mean of target percentage gains over persistence |
| Resampling | Paired non-circular overlapping blocks with replacement, truncated to 118 days |
| Replicates | 5000 |
| Seed | 42 |
| Block lengths (days) | [7, 14] |
| Confidence level | 95% |
| Interval | unadjusted linear percentile |
| Test | two-sided centered paired moving-block, (1 + exceedances)/(B + 1) |
| Adjustment | Holm |
| Alpha | 0.05 |
| Family sizes | aggregate = 7, target = 56 |
| Daily tie tolerance | 1e-09 |
| Scope | Retrospective, conditional on fitted models and dates |
