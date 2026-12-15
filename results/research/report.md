# Bay of Bengal forecast results

The validation-selected combination of PIGT v2 and Ridge reduced mean absolute error (MAE) against persistence on all eight targets over 118 historical days. Averaging the eight percentage reductions equally gives **13.82%** for the blend, **10.33%** for the original v2 checkpoint and **9.16%** for refitted Ridge. This measure gives each target equal weight despite different units.

![Forecast skill and paired intervals](skill.png)

## What changed

Seed 21 trained for 27 epochs and reached its lowest validation loss at epoch 21 (0.62935). We evaluated it alongside the existing seeds 7 and 42. Test skill relative to persistence ranged from 10.33% to 13.19% across runs. Seed 7 ran on CPU and the other two used MPS. The available logs cover 25 to 27 epochs and do not establish identical training budgets. The spread therefore reflects multiple sources of variation.

The original seed 42 was the fixed blend input. Six targets benefited from mixing in both validation halves. The rule kept pure v2 for V current and pure Ridge for pressure. For wind direction, the blend reduced historical MAE from 21.04° for seed 42 to 19.35°. The historical period had already been examined in earlier model comparisons.

## Reading the tables

Each cell shows MAE / root mean squared error in the row's units. The final column gives mean MAE ± sample standard deviation across seeds 7, 21 and 42. See [seed statistics](seed_summary.csv) for RMSE variation and [scores](scores.csv) for individual runs.

## Validation, 10 May to 4 September 2024

| Target | Persistence | Refit Ridge | v2 seed 42 | Blend | Three runs |
|---|---:|---:|---:|---:|---:|
| SST (°C) | 0.1059 / 0.1636 | 0.0982 / 0.1525 | 0.0894 / 0.1375 | 0.0891 / 0.1381 | 0.0895 ± 0.0006 |
| Salinity (1e-3) | 0.1067 / 0.1874 | 0.1003 / 0.1731 | 0.0764 / 0.1274 | 0.0760 / 0.1270 | 0.0780 ± 0.0022 |
| U current (m/s) | 0.0768 / 0.1021 | 0.0703 / 0.0944 | 0.0686 / 0.0917 | 0.0684 / 0.0917 | 0.0685 ± 0.0002 |
| V current (m/s) | 0.0791 / 0.1043 | 0.0712 / 0.0944 | 0.0694 / 0.0918 | 0.0694 / 0.0918 | 0.0694 ± 0.0003 |
| Wave height (m) | 0.1925 / 0.2655 | 0.1748 / 0.2334 | 0.1818 / 0.2357 | 0.1724 / 0.2251 | 0.1808 ± 0.0019 |
| Wind speed (m/s) | 1.0146 / 1.3864 | 0.9661 / 1.2852 | 0.9723 / 1.2724 | 0.9511 / 1.2485 | 0.9816 ± 0.0102 |
| Wind direction (°) | 10.9339 / 18.7838 | 10.7570 / 18.3281 | 11.1457 / 17.9594 | 10.6948 / 18.0278 | 10.9145 ± 0.2307 |
| Pressure (hPa) | 0.8870 / 1.1281 | 0.7456 / 0.9530 | 0.7663 / 0.9553 | 0.7456 / 0.9530 | 0.7667 ± 0.0040 |

## Historical test, 5 September to 31 December 2024

| Target | Persistence | Refit Ridge | v2 seed 42 | Blend | Three runs |
|---|---:|---:|---:|---:|---:|
| SST (°C) | 0.0979 / 0.1361 | 0.0890 / 0.1253 | 0.0875 / 0.1205 | 0.0851 / 0.1178 | 0.0875 ± 0.0003 |
| Salinity (1e-3) | 0.2325 / 0.4308 | 0.2120 / 0.3933 | 0.1553 / 0.2802 | 0.1541 / 0.2799 | 0.1542 ± 0.0033 |
| U current (m/s) | 0.0926 / 0.1273 | 0.0824 / 0.1127 | 0.0816 / 0.1108 | 0.0802 / 0.1089 | 0.0814 ± 0.0015 |
| V current (m/s) | 0.0922 / 0.1262 | 0.0842 / 0.1151 | 0.0826 / 0.1120 | 0.0826 / 0.1120 | 0.0819 ± 0.0007 |
| Wave height (m) | 0.2030 / 0.2889 | 0.1778 / 0.2540 | 0.1865 / 0.2659 | 0.1743 / 0.2480 | 0.1834 ± 0.0069 |
| Wind speed (m/s) | 1.1813 / 1.5633 | 1.0915 / 1.4334 | 1.1463 / 1.5144 | 1.0824 / 1.4203 | 1.1245 ± 0.0244 |
| Wind direction (°) | 20.4893 / 32.7921 | 19.6876 / 31.9232 | 21.0373 / 34.8705 | 19.3547 / 31.6442 | 20.6689 ± 0.4139 |
| Pressure (hPa) | 0.7459 / 1.0245 | 0.6576 / 0.9105 | 0.6854 / 0.9620 | 0.6576 / 0.9105 | 0.6701 ± 0.0159 |

## Where the evidence is strongest

Compared with refitted Ridge, the blend had lower historical MAE on seven targets and identical pressure predictions. Both 7- and 14-day paired block intervals excluded zero for salinity, U current, V current and wind direction. The V current result comes entirely from v2. For SST, wave height and wind speed the intervals included zero. For example, the 7-day interval for the wind speed difference runs from -0.051 to +0.034 m/s. See [all paired intervals](intervals.csv).

October had the highest blend MAE for seven targets, including 26.12° for direction versus 15.20° in November. Wave height peaked in December at 0.189 m. Northern salinity error was 0.232 compared with 0.103 in the south. These are descriptive differences. This analysis cannot attribute them to particular storms.

## Limits and next decision

The aligned NetCDF and raw inputs were absent. We used the fixed-split fallback in the plan. Monthly breakdowns do not establish performance across seasons. The node mask uses full-period coverage and the saved data predate changes to wind interpolation. Matching historical windows confirms alignment but cannot rule out future information in upstream gap filling.

Keep the blend as a research candidate. For the next evaluation obtain aligned observations and rebuild at least three chronological folds with training-only scaling, causal gap handling and separate earlier validation blocks. Preserve a fresh period for final evaluation. The current results do not establish operational reliability.

[Methods and reproduction commands](README.md) · [Run log](runs.csv) · [Frozen weights](weights.csv)
