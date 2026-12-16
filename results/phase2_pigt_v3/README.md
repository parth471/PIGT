# Phase 2 | Simplified PIGT and Ridge blending

The three-seed hybrid ranked first on validation. On the 118 historical test dates it reduced MAE by **16.89%** relative to persistence, compared with **13.82%** for the previous hybrid. The difference is **3.08 percentage points** before rounding. Skill averages eight target-specific percentage reductions equally.

| Forecast | Validation | Historical test |
|---|---:|---:|
| Ridge | 7.90% | 9.16% |
| Original v2 hybrid, seed 42 | 12.83% | 13.82% |
| v3 hybrid, seed 7 | 14.14% | 15.46% |
| v3 hybrid, seed 21 | 15.45% | 15.69% |
| v3 hybrid, seed 42 | 13.51% | 15.42% |
| v3 ensemble alone | 15.05% | 16.33% |
| v3 ensemble with Ridge | 15.73% | 16.89% |

## What changed

PIGT v3 packages the [Phase 1 no-skip variant](../phase1_ablations/README.md). We retained the graph, gradient features, persistence, balanced loss and non-negativity penalty. The converter strips the two unused linear heads from each checkpoint, reducing stored parameters from 28,462 to 27,481 per network. The Phase 1 forward pass already bypassed those heads. Conversion required no extra training. The three networks use validation-selected epochs 16, 26 and 17 for seeds 7, 21 and 42 respectively. Across 48 split, seed and target combinations, MAE agreed with the Phase 1 no-skip runs within 0.000002 in target units.

The penalty was zero on validation throughout all three training histories. Phase 1 showed negligible aggregate change when disabling it in the full architecture. Its independent effect in the no-skip architecture remains unmeasured.

## Historical test MAE and selected weights

| Target | v2 hybrid | v3 ensemble hybrid | v3 share |
|---|---:|---:|---:|
| SST (°C) | 0.08509 | 0.08230 | 100% |
| Salinity (1e-3) | 0.15406 | 0.14518 | 100% |
| U current (m/s) | 0.08019 | 0.07495 | 80% |
| V current (m/s) | 0.08255 | 0.07705 | 100% |
| Wave height (m) | 0.17430 | 0.17012 | 60% |
| Wind speed (m/s) | 1.08242 | 1.05872 | 100% |
| Wind direction (degrees) | 19.35465 | 18.89304 | 80% |
| Pressure (hPa) | 0.65764 | 0.65764 | 0% |

The three-network system costs three neural forward passes. For a single-network comparison, the seed 42 hybrid gained 1.60 points over the prior hybrid. The original v2 run had a different training history. Use the matched Phase 1 ablations to assess architectural effects.

For the ensemble hybrid versus the prior hybrid the 95% paired interval was +2.15 to +4.03 points using seven-day blocks and +2.16 to +4.19 using fourteen-day blocks. Adding Ridge to the v3 ensemble alone gained 0.57 points, with intervals of -0.22 to +1.34 and -0.16 to +1.35. The incremental benefit of Ridge remains uncertain.

Validation covers 10 May to 4 September 2024. The historical test covers 5 September to 31 December 2024. Both periods informed prior research. The paired moving-block bootstrap uses 5,000 draws per block length and recalculates the persistence denominator in each draw. It conditions on the fitted systems and cannot account for prior model selection or seasonal shifts.

## Reproduction

Use the [research environment](../research/README.md), Git LFS inputs and the three compact checkpoints in this directory. Run from the project root. The first two commands regenerate the previous reference predictions if absent.

```bash
export OMP_NUM_THREADS=4
PIGT_EVAL_SPLIT=val python3 src/models/evaluate_pigt_v2.py
PIGT_EVAL_SPLIT=test python3 src/models/evaluate_pigt_v2.py
python3 src/models/pigt_v3.py val
python3 src/models/pigt_v3.py test
python3 src/models/run_phase2.py score
```

To convert local Phase 1 checkpoints again, run `python3 src/models/pigt_v3.py convert` before prediction. To reproduce selection, move weights.csv aside in a disposable checkout and run `python3 src/models/run_phase2.py freeze` after validation export and before test export. The selector uses the [original Ridge fit and two-half rule](../research/README.md) separately for each network and the equal-weight ensemble. Direction averaging uses sine and cosine, with the first seed as fallback for a vanishing ensemble vector. The original hybrid retains its original weights.

[Weights](weights.csv) · [MAE and RMSE](scores.csv) · [Skill](skill.csv) · [Paired intervals](intervals.csv)

Local predictions/val_hybrid.npy and predictions/test_hybrid.npy contain physical-unit forecasts shaped [118, 12204, 8] in the target order above. These large arrays are ignored by Git.
