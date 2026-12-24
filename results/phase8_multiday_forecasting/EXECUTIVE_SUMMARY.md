# Phase 8 decision brief

**Start Phase 9 offline verification with the shared one-day PIGT model and direct PIGT forecasts for days 3, 5 and 7.** Keep STGCN as the main challenger and Ridge as a lower-cost baseline. These are research candidates. A deployment decision requires fresh data, operating timestamps, physical controls and device verification.

All 18 approved direct neural fits completed across F1–F3, with 187 epochs and 2 h 03 min 28 s monitored wall time including export. The seven strategies share 348 issue dates in the 2024 benchmark. All experiments use seed 42 and configuration B.

| Lead | PIGT skill vs Persistence | Excluding salinity | Direct gain over recursive PIGT, points (95% interval) |
|---|---:|---:|---:|
| 1, shared | 11.13% | 8.37% | Same forecast |
| 3, direct | 9.25% | 8.53% | 1.07 [−1.33, 3.25] |
| 5, direct | 13.10% | 13.63% | 6.35 [4.52, 8.43] |
| 7, direct | 15.21% | 16.27% | 11.10 [8.49, 13.54] |

Direct PIGT ranks first by eight-target skill at every longer lead. Its seven-day advantage over direct STGCN is 2.00 percentage points [0.40, 3.41]. Removing salinity leaves 1.72 points [−0.15, 3.35], an inconclusive difference. At one day STGCN leads without salinity. The intervals describe date uncertainty conditional on one training seed.

Absolute forecast errors still grow. For example, SST MAE increases from 0.0915°C at one day to 0.3048°C at seven days, yet stays below the recursive 0.3687°C. At seven days direct PIGT lowers all eight MAE point estimates compared with recursion.

**Physical risk remains.** In F3 at seven days direct PIGT lowered negative wave heights from 25,399 to 12 and negative wind speeds from 25,440 to zero. It still produced 879 negative wave heights in F3 at five days. No clipping was applied. Do not deliver unchecked physical fields to end users.

See the [scientific report](FINAL_REPORT.md), [technical handoff](PHASE9_HANDOFF.md), [verification record](verification_summary.json) and [transfer manifest](transfer_manifest.csv).
