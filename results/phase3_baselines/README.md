# Phase 3 | One-day baseline comparison

The queue runs GRU, DLinear and STGCN sequentially for each of seeds 7, 21 and 42. Training uses the 542 reconstructed histories and the same 118 validation and 118 historical test dates as Phase 1. Keep the prepared data, Python environment and checkout available while the queue runs.

## Result folders

Each cell links to a planned one-day forecast run. A folder may be empty until its turn in the queue. Only runs with `done.json` have finished both evaluations.

| Model | Seed 7 | Seed 21 | Seed 42 |
|---|---|---|---|
| GRU | [GRU · 7](experiments/gru/seed_07/) | [GRU · 21](experiments/gru/seed_21/) | [GRU · 42](experiments/gru/seed_42/) |
| DLinear | [DLinear · 7](experiments/dlinear/seed_07/) | [DLinear · 21](experiments/dlinear/seed_21/) | [DLinear · 42](experiments/dlinear/seed_42/) |
| STGCN | [STGCN · 7](experiments/stgcn/seed_07/) | [STGCN · 21](experiments/stgcn/seed_21/) | [STGCN · 42](experiments/stgcn/seed_42/) |

| File in each run | Contents |
|---|---|
| `history.json` | Training settings and losses by epoch |
| `val.json` | Validation metrics by target |
| `test.json` | Historical test metrics by target |
| `done.json` | Best epoch, parameter count, training time and CPU latency |

Checkpoints (`best.pt`), logs and training recovery markers (`trained.json`) stay local.

## Models

These are adaptations for seven-day histories, one-day residual forecasts and circular wind direction. Every network predicts seven linear corrections and two wind-vector corrections relative to persistence.

- GRU uses a shared 32-unit recurrent cell per node over the full prepared input.
- DLinear splits each dynamic channel into a three-day moving average with edge padding and its remainder. Each has its own seven temporal weights. It uses only each channel's history and supplies a univariate comparison.
- STGCN uses two gated temporal convolutions around a first-order graph convolution with separate self and incoming-neighbor terms, then a temporal output convolution. It uses all prepared features and the original graph.

All use the v2 balanced loss, direction weight 1, non-negativity weight 0.05, AdamW at 0.0015, batch size 4, up to 30 epochs and six stale epochs before stopping. The best validation checkpoint is evaluated on validation then test. No hyperparameter search is performed. Report these as matched-budget adaptations. The test dates have already informed earlier research.

## Running locally

From the repository root on an MPS-capable Mac with the project dependencies and Git LFS data installed, launch or resume with `python3 src/models/run_phase3.py --detach`. A file lock prevents overlapping queues. The detached process uses caffeinate during execution. Keep the lid open and the computer powered. Follow `results/phase3_baselines/queue.log` for progress. Each worker uses MPS training with CPU fallback for unsupported operations.

Completed runs are skipped. Training interruptions restart that run, and a trained.json marker allows evaluation to resume from its local checkpoint. A failed worker is logged and the queue continues. Check for nine completion markers before reporting final results.

## Comparison tables

The queue refreshes these tables after each successful run. Treat the numbers as preliminary until all nine runs finish. The complete Phase 3 tables should contain nine runtime rows and 144 per-seed metric rows covering eight targets and two splits.

| Table | Contents |
|---|---|
| [Model comparison](comparisons/model_comparison.csv) | Errors by model, target and split, including earlier references |
| [Skill against persistence](comparisons/skill.csv) | Mean percentage reduction in MAE by model and split |
| [Per-seed metrics](comparisons/per_seed.csv) | Phase 3 metrics by model, seed, target and split |
| [Runtime](comparisons/runtime.csv) | Training time, CPU latency, parameter count and epoch counts by run |

Times include validation during training. CPU latency is the median of 20 forward passes after three warmups on a single full-grid history with four CPU threads. It excludes feature preparation and output decoding.

Compare three-seed means to Phase 1 full and no-skip runs. Phase 2 persistence, Ridge and hybrid results are separate references with MAE and RMSE only. Skill averages eight per-target percentage MAE reductions over persistence equally. Report wind direction using wrapped angle errors and circular correlation. Ordinary R² is omitted for angles.
