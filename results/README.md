# Forecast results

Start with [skill versus persistence](catalog/comparisons/skill_vs_persistence.csv) for a ten-model overview or [open an individual model](catalog/models/). Each forecast uses seven days of history to predict the next day.

## Compare models

| Question | Validation, 10 May – 4 Sep 2024 | Historical test, 5 Sep – 31 Dec 2024 |
|---|---|---|
| What was the mean absolute error for each target? | [Validation MAE](catalog/comparisons/validation_mae.csv) | [Test MAE](catalog/comparisons/historical_test_mae.csv) |
| How large were errors when bigger misses count more? | [Validation RMSE](catalog/comparisons/validation_rmse.csv) | [Test RMSE](catalog/comparisons/historical_test_rmse.csv) |

Lower MAE and RMSE are better. Compare values within a target row because units differ. Skill averages the eight percentage reductions in MAE relative to persistence with equal weight. Positive values indicate improvement. Both time periods have informed earlier research.

[Baseline runtimes](catalog/comparisons/baseline_runtime.csv) · [PIGT component comparisons](catalog/comparisons/pigt_v2_ablations.csv) · [Paired uncertainty intervals](catalog/comparisons/pigt_v3_paired_intervals.csv)

## Find a forecast

Each main model folder has `validation_metrics.csv` and `historical_test_metrics.csv`. Blank fields indicate unavailable or inapplicable statistics. Wind direction uses wrapped errors. The original model codes remain in the files for matching to the source tables.

| Forecast family | Folders | How to read the results |
|---|---|---|
| Reference | [Persistence](catalog/models/persistence/) · [Ridge](catalog/models/ridge/) | Last observed value and fitted linear model |
| Neural baselines | [GRU](catalog/models/gru/) · [DLinear](catalog/models/dlinear/) · [STGCN](catalog/models/stgcn/) | Average errors across seeds 7, 21 and 42. Individual scores are in `per_seed_metrics.csv`. |
| Standalone PIGT | [v2](catalog/models/pigt_v2/) · [v3](catalog/models/pigt_v3/) | Mean of individual errors for the full and no-skip variants respectively |
| Single network blended with Ridge | [v2 seed 42](catalog/models/pigt_v2_ridge_seed_42/) · [v3 seed 7](catalog/models/pigt_v3_ridge_seed_07/) · [21](catalog/models/pigt_v3_ridge_seed_21/) · [42](catalog/models/pigt_v3_ridge_seed_42/) | Each folder includes the validation-selected blend weights. The three v3 single-seed blends are supplementary. |
| Combined forecasts | [v3 ensemble](catalog/models/pigt_v3_ensemble/) · [v3 ensemble with Ridge](catalog/models/pigt_v3_ensemble_ridge/) | Predictions from all three networks are combined before scoring. |

[Other ablations](catalog/models/ablations/) contain per-seed results for the remaining five Phase 1 variants. [Earlier runs](catalog/models/earlier_runs/) preserve the available splits for the seven-day mean, climatology, earlier PIGT checkpoints and preliminary experiments. Keep those separate from the main comparison because training budgets and evaluation methods vary.

## Rebuild and verify

Run from the project root with Python 3.9+ and the saved CSV and JSON inputs. Only the Python standard library is needed.

```sh
python3 src/build_results_catalog.py
python3 src/build_results_catalog.py --check
```

The first command regenerates `results/catalog/`. Edit the generator or correct the source data instead of editing generated tables. The second command rebuilds in a temporary directory and checks every byte, including the [source checksums](catalog/source_checksums.csv). This verifies the export from saved metrics. Reproducing training is a separate step.

## Original experiments and artifacts

The original paths remain available to training, evaluation and dashboard scripts.

- [Forecast audit](research/README.md) covers Ridge fitting, v2 blending and subgroup results.
- [Phase 1](phase1_ablations/README.md) contains controlled ablations and training histories.
- [Phase 2](phase2_pigt_v3/README.md) contains v3 checkpoint conversion, prediction export and uncertainty analysis.
- [Phase 3](phase3_baselines/README.md) contains baseline training histories and timing details.
- [Training](training/) · [Checkpoints](checkpoints/) · [Evaluation](evaluation/) · [Diagnostics and plots](diagnostics/) hold earlier artifacts. Some large prediction arrays, checkpoints and logs are local only.
