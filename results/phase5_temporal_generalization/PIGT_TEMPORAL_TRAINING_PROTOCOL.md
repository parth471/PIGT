# Phase 5 milestone 5 | Standalone PIGT v3

This is the retrospective Tier B protocol for three seed-42 fits. The [execution plan](pigt_temporal_execution_config.json) binds the frozen baseline configuration and all 15 completion manifests. The [status snapshot](pigt_experiment_status.csv) shows operational progress only. No ensemble, calibration or additional seed is available through this launcher.

## Windows CMD

Run from the repository root. The launcher uses .venv for orchestration and starts one .venv_cuda worker per fold. No Codex session or environment activation is required. Keep the terminal open and prevent sleep during execution.

```bat
cd /d C:\Users\PRIYA\PIGT
phase5_pigt.cmd preflight
phase5_pigt.cmd status
```

After authorization, choose a single launch form. Default order is F1, F2, F3. Substitute F1, F2 or F3 for any individual selector.

```bat
phase5_pigt.cmd run
phase5_pigt.cmd run --fold F1
```

From a second CMD window in the same directory, refresh the CSV or inspect a live worker log. Status distinguishes pending, incomplete and complete. Incomplete covers active, paused and failed attempts. Check stage and timestamp. ETA covers the current fold at the epoch cap and omits remaining folds.

```bat
phase5_pigt.cmd status --fold F1
type data\phase5\pigt_v3\B\seed42\F1\progress.log
phase5_pigt.cmd stop
```

Stop is queue-wide. Wait for the original terminal to return. The worker commits its current epoch including validation, or pauses between export batches. Ctrl+C may discard work since the last commit. After a crash first confirm the prior process has exited. Resume clears the stop flag. Without a selector it also launches any unstarted folds.

```bat
phase5_pigt.cmd resume
phase5_pigt.cmd resume --fold F1
phase5_pigt.cmd verify --fold F1
phase5_pigt.cmd verify
```

Run refuses an existing incomplete directory. Run and resume hash-check completed folds and skip only valid ones. Verify fails for incomplete or corrupt selections. Preserve invalid artifacts for inspection. Do not delete completion markers. Kernel locks protect the queue and individual workers. Keep the same source files, line endings and frozen inputs for signature verification.

CPU fallback uses the same algorithm and effective batch. It is explicit, logged and slower in the prior smoke tests. Device changes need not reproduce identical stochastic trajectories. GPU failures stop the queue. The CUDA check requires at least 2,626 MiB free after the graph probe, based on the prior smoke reservation. Close other GPU applications if needed.

```bat
phase5_pigt.cmd preflight --cpu
phase5_pigt.cmd run --cpu --fold F2
phase5_pigt.cmd resume --cpu --fold F2
```

## Scientific controls

| Fold | Last training label | Training windows | Inner dates | Outer dates |
|---|---|---:|---|---|
| F1 | 2023-11-12 | 369 | 2023-11-13 through 2023-12-31 | 2024-01-01 through 2024-04-30 |
| F2 | 2024-03-12 | 490 | 2024-03-13 through 2024-04-30 | 2024-05-01 through 2024-08-31 |
| F3 | 2024-07-13 | 613 | 2024-07-14 through 2024-08-31 | 2024-09-01 through 2024-12-31 |

Start fresh at every fold. Use configuration B and the verified lazy Phase5Dataset with fold-specific support, scalers, target moments, delta scales and gradient geometry. Seven prior valid days supply 13 fields on 12,225 ordered sites with 97,800 directed edges. Exclude the unsupported opening history. Use the same observations and target ordering as the baselines. Only training windows enter updates. The smoke adapter name SmokeV3 denotes the frozen 27,481-parameter v3 architecture, with hidden width 32, one temporal transformer layer, graph and gradient features and no skip heads. Scientific fits use fresh weights and full-fold preprocessing.

Use float32, deterministic algorithms, seed 42, four CPU threads, AdamW learning rate 0.0015 and weight decay 0.0001. Shuffle training dates once per epoch. Reuse the [verified accumulation](GRADIENT_ACCUMULATION_REPORT.md) group layout, encoding, optimizer setup and masked contribution. Each optimizer group contains four dates in microbatches of two. Normalize each linear field and the unit-vector angular term by its own valid count over the entire group. The positivity penalty for waves and speed uses their combined support and weight 0.05. Clip the combined norm once at one. Short final groups have one, two and one windows respectively. This gives 93, 123 and 154 updates per epoch. Report maximum pre-clip gradient norm and fail on nonfinite loss or gradient. Dropout is active for training.

Average chronological inner loss over 49 dates without gradients, including the single final validation date. Step ReduceLROnPlateau once per epoch in minimum mode, factor 0.5, patience two and minimum rate 0.00001. Keep the earliest strict minimum. Stop after six epochs without improvement or at 30. No validation refit. Atomic epoch records retain current and best weights, optimizer, scheduler, history and Python, NumPy, Torch and CUDA RNG states. Recovery uses the latest intact checksummed generation for the same fold and source signature. Resume on the same device for reproducibility.

## Evaluation and handoff

Freeze best.pt and history.json with frozen.json before loading the outer dataset for scoring. Preflight hashes prior artifacts without displaying outer results. Scoring reads only frozen weights. No outer metric enters subsequent fitting or resource choices. Keep all new scores sealed until all planned Tier B fits finish. Earlier research already used the period. The estimates are retrospective only.

The ignored root is data/phase5/pigt_v3/B/seed42 with separate F1, F2 and F3 directories. Each has config.json, history.json, best.pt, frozen.json, nodes.npy, runtime.json, progress.json, progress.log, numbered state pairs and complete.json. The final manifest checksums the same 20 files as Milestone 4B. Each inner_validation and outer_evaluation directory contains target validity masks in valid.npy, physical predictions.npy and truth.npy, dates.npy, daily_mae.npy, daily_mse.npy and metrics.json. Prediction, observation and mask axes are date, site and target. Daily arrays have date and target axes. Use read-only NumPy memory maps and the ordered target names and units in config.json.

Metrics use daily spatial means on valid labels, shortest signed wind-angle errors in degrees, mean daily MAE and square root of mean daily MSE. Persistence copies the latest physical observation. Report percentage MAE reduction per target and equal-weight means with and without salinity. Undefined reference ratios remain null. Before completion the worker requires byte-identical node identifiers, dates, truth and validity masks against all five verified baselines for that fold. An interrupted export restarts from frozen weights. Runtime includes final attempt seconds and total committed training epoch seconds. Memory peaks refer to the worker process and CUDA allocator.

For handoff, verify the fold and retain all manifest-listed files, complete.json, the corresponding B graph and preprocessing metadata, execution plan, source revision and baseline manifests. Preserve intermediate state for any unfinished work. No large local artifacts belong in Git.

## Capacity and planning

The disk guard budgets 451,542,600 bytes for 513 exported dates with two float32 fields and a boolean mask per site-target, plus 32 MiB per fold and a 1 GiB reserve. Total minimum free space is 1.51 GiB. About 7.96 GiB was free at readiness.

[Milestone 4A.2](final_compute_budget.csv) measured PIGT smoke throughput. Scaling to 30 epochs gives 29.3, 38.5 and 47.7 minutes, or 115.5 minutes total for training and inner validation. Using only warmed passes gives 105.0 minutes. These are planning estimates. The completed 15 baseline workers recorded 68.83 minutes of final-attempt time, consistent with the observed roughly 70-minute queue. For each of the six CUDA GRU and STGCN runs, divide measured training_epoch_s by completed epochs and then by projected training plus inner seconds per epoch. The mean ratio was 0.366. Applying it as an optimistic sensitivity scenario gives 10.7, 14.1 and 17.5 minutes, about 42.3 minutes total. This ratio comes from different architectures, so use the direct PIGT projection for scheduling. Reserve around two hours plus margin for export, hashing, startup, checkpoint I/O and thermal variability. Early stopping may reduce actual time.
