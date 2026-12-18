# Post hoc bootstrap resolution sensitivity

**This is a post hoc methodological sensitivity analysis. The preregistered Milestone 5 analysis remains primary.** The new 50,000-repetition results do not replace or relabel those findings.

## Purpose and method

Milestone 5 identified a Monte Carlo resolution limit. The smallest plus-one p-value from 5,000 draws is 1/5,001 = 0.00019996. This exceeds the first Holm cutoff for families of 280 hypotheses (0.00017857) and 770 hypotheses (0.00006494). Thus those families could not reject, even with zero exceedances.

This separately labeled sensitivity increases repetitions to 50,000. It preserves seed 42, 7- and 14-day noncircular moving blocks, complete daily spatial fields, fold boundaries, the six frozen Holm families, all 2,450 primary hypotheses, geographic regions, event thresholds, weights and support gates. Validity now requires 47,500 draws. P values retain the original centered plus-one rule and Holm correction. Threshold and weighting analyses follow the original sensitivity scope.

The minimum raw p-value is now 1/50,001 = 0.0000200. First Holm cutoffs are 0.0001786 and 0.0000649 for the 280- and 770-member families. Resolution is sufficient for rejection in either family when bootstrap evidence is strong. This changes Monte Carlo precision only. It does not change the underlying evidence, multiple-comparison burden, or retrospective single-seed limits.

## Results

For the 2,365 supported primary comparisons, seven-day 50,000-draw confidence intervals changed class in 13 cases relative to 5,000 draws. Every supported comparison remained within its original estimate: the observed effect and raw estimate were verified equal. Median interval width changed by −0.45%, and widths ranged from −4.98% to +4.18%. The 95th percentile absolute endpoint movement was approximately 0.015 in the endpoint's native units.

### Primary adjusted decisions

| Family | Supported | PIGT wins | Baseline wins | Unresolved | New decisions from finer resolution |
|---|---:|---:|---:|---:|---:|
| Regional MAE | 280 | 107 | 4 | 169 | 111 |
| Regional RMSE | 280 | 112 | 1 | 167 | 113 |
| Aggregate skill | 70 | 40 | 0 | 30 | 2 |
| Conditional MAE | 730 | 201 | 9 | 520 | 210 |
| Conditional RMSE | 730 | 202 | 4 | 524 | 206 |
| Detection CSI | 275 | 78 | 1 | 196 | 79 |

There were 759 newly resolved decisions, including 740 favoring PIGT and 19 favoring the reference. None of the 85 unsupported hypotheses changed status. The 5,000-draw comparison had 38 rejections, all in aggregate skill. The high-resolution sensitivity has 740 PIGT and 19 baseline rejections among supported primary rows. Every one of these 759 is post hoc to Milestone 5.

Across 2,450 rows there were 13 CI-class changes. Thirteen hypothesis rows gained a resolved direction, while two changed from positive to including zero in the regional MAE family. No effect point estimate changed.

### Aggregate skill

The seven-day high-resolution estimates closely match Milestone 5.

| Comparison | PIGT advantage | 95% CI | Raw p | Holm p |
|---|---:|---:|---:|---:|
| Eight-target domain vs Persistence | +11.119 pp | [9.083, 13.078] | 0.000020 | 0.001400 |
| Eight-target domain vs Ridge | +3.640 pp | [2.340, 5.163] | 0.000020 | 0.001400 |
| Eight-target domain vs GRU | +3.138 pp | [2.148, 4.360] | 0.000020 | 0.001400 |
| Eight-target domain vs DLinear | +4.834 pp | [3.106, 6.650] | 0.000020 | 0.001400 |
| Eight-target domain vs STGCN | +1.910 pp | [0.971, 3.070] | 0.000400 | 0.002800 |
| Seven-target domain vs Persistence | +8.190 pp | [5.825, 10.458] | 0.000020 | 0.001400 |
| Seven-target domain vs STGCN | −1.270 pp | [−2.323, −0.044] | 0.031099 | 0.653087 |

The post hoc high-resolution tests resolve domain-wide seven-target superiority over Persistence. Comparisons against Ridge, GRU, DLinear and STGCN remain unresolved after correction. Thus salinity removal still removes PIGT's supported advantage over learned baselines.

### Salinity and SST

All 35 regional MAE comparisons for salinity and all 35 for SST favor PIGT over STGCN at the marginal interval level. The 770-member regional MAE family now supports 35 PIGT salinity and 34 PIGT SST rejections. One SST comparison includes zero.

For event-conditioned salinity, high-resolution conditional families support 30 PIGT wins for each salinity tail against STGCN. Five shallow high-salinity comparisons remain unresolved. Five shallow low-salinity hypotheses remain withheld under the two-fold support requirement.

### Salinity event detection

Against STGCN, pooled domain CSI gains are:

| Event | CSI advantage | 95% CI | Holm p |
|---|---:|---:|---:|
| Low salinity | +0.04696 | [0.04045, 0.05323] | 0.00014 |
| High salinity | +0.10294 | [0.08827, 0.12328] | 0.00014 |

Both are post hoc adjusted discoveries in the 280-hypothesis detection family. Their 5,000-draw adjusted results were unresolved. The high-resolution results provide stronger evidence for salinity event detection by PIGT under this retrospective setting.

### Shallow-water currents

PIGT has higher shallow-water MAE than Persistence for U and V components, and higher current-magnitude error during strong-current events.

High-resolution regional MAE comparisons include PIGT losses versus Persistence and STGCN for shallow V-current. Multiple strong-current event and non-event comparisons also favor Persistence or STGCN. These are spatial summaries within the frozen family. The results add post hoc statistical support to the shallow current weakness. They do not represent independent node trials.

### Waves and atmosphere

Against STGCN, PIGT retains higher pooled domain MAE for wave height, wind direction and pressure. High-resolution regional RMSE also finds PIGT pressure error worse than Persistence in the domain. This is post hoc family-adjusted evidence. Wave-height and direction deficits receive less uniform resolution across regions. Strong-wind conditional comparisons remain largely unresolved.

The sensitivity supports the existing weaknesses without establishing a uniform atmospheric or wave ranking across every region and endpoint.

### Compound event

Compound wind speed remains the single confirmatory compound error endpoint.

The pooled PIGT advantage over Persistence is +0.2101 m/s [−0.075, 0.533]. Against DLinear it is +0.3877 [0.121, 0.665], but Holm p remains 1.0 in the 770-member family. Other comparisons include zero.

PIGT compound CSI against GRU is −0.00269 [−0.0502, 0.0533], Holm p = 1.0. No detection comparison resolves. F1 has no events and F3 has only 13 dates. Higher bootstrap resolution does not satisfy the frozen observation support gate. Compound findings remain inconclusive and distributional, without cyclone attribution.

## Seven versus fourteen days

In the 2,365 supported primary hypotheses, the 14-day analysis resolves 731 PIGT and 19 baseline decisions. It loses one seven-day PIGT rejection and adds one baseline rejection. Eighty-three CI classes change across families. The domain eight-target PIGT–STGCN effect remains positive, with its interval excluding zero under both lengths. The seven-target comparison remains unresolved after Holm correction.

The changed decisions show sensitivity to block length in some local comparisons. Neither block configuration proves independence among spatial nodes, episodes or overlapping training folds.

## Limits

The 50,000-draw analysis is a post hoc resolution check requested after Milestone 5. It does not constitute a new preregistered study, new holdout, new training experiment or independent replication. Results remain conditional on the fixed seed-42 checkpoints, one retrospective year, examined data and frozen endpoints. Spatial estimates do not treat nodes as independent. Sparse events remain withheld regardless of replicate count. Marginal CIs and familywise tests answer different questions, and the Holm families remain large.

The original Milestone 5 report, inventory, configuration, tests and outputs were hash-verified before and after the sensitivity run. Its conclusions remain intact as the preregistered primary analysis.
