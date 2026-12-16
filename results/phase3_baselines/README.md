# Phase 3 | One-day baseline comparison

The queue runs GRU, DLinear and STGCN sequentially for each of seeds 7, 21 and 42. Training uses the 542 reconstructed histories and the same 118 validation and 118 historical test dates as Phase 1. Keep the prepared data, Python environment and checkout available while the queue runs.

## Models

These are adaptations for seven-day histories, one-day residual forecasts and circular wind direction. Every network predicts seven linear corrections and two wind-vector corrections relative to persistence.

- GRU uses a shared 32-unit recurrent cell per node over the full prepared input.
- DLinear splits each dynamic channel into a three-day moving average with edge padding and its remainder. Each has its own seven temporal weights. It uses only each channel's history and supplies a univariate comparison.
- STGCN uses two gated temporal convolutions around a first-order graph convolution with separate self and incoming-neighbor terms, then a temporal output convolution. It uses all prepared features and the original graph.

All use the v2 balanced loss, direction weight 1, non-negativity weight 0.05, AdamW at 0.0015, batch size 4, up to 30 epochs and six stale epochs before stopping. The best validation checkpoint is evaluated on validation then test. No hyperparameter search is performed. Report these as matched-budget adaptations. The test dates have already informed earlier research.

## Running locally

From the repository root on an MPS-capable Mac with the project dependencies and Git LFS data installed, launch or resume with `python3 src/models/run_phase3.py --detach`. A file lock prevents overlapping queues. The detached process uses caffeinate during execution. Keep the lid open and the computer powered. Follow `results/phase3_baselines/queue.log` for progress. Each worker uses MPS training with CPU fallback for unsupported operations.

Each experiments/MODEL/seed_NN directory holds history.json, best.pt, run.log, val.json, test.json and done.json. Completed runs are skipped. Training interruptions restart that run, and a trained.json marker allows evaluation to resume from its local checkpoint. A failed worker is logged and the queue continues. Check for nine completion markers before reporting final results.

## Comparison tables

After successful runs the comparisons directory contains per_seed.csv, runtime.csv, model_comparison.csv and skill.csv. Times include validation during training. CPU latency is the median of 20 forward passes after three warmups on a single full-grid history with four CPU threads. It excludes feature preparation and output decoding.

Compare three-seed means to Phase 1 full and no-skip runs. Phase 2 persistence, Ridge and hybrid results are separate references with MAE and RMSE only. Skill averages eight per-target percentage MAE reductions over persistence equally. Report wind direction using wrapped angle errors and circular correlation. Ordinary R² is omitted for angles.
