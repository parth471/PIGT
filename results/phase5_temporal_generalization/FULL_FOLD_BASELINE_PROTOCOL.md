# Milestone 4B | Standalone retrospective baseline queue

**Readiness release. No scientific jobs have run.** The queue is limited to persistence, Ridge, GRU, DLinear and STGCN, with three independent fits or persistence definitions per family. The [frozen execution record](full_fold_execution_config.json) pins the upstream plan and input hashes. No PIGT, ensemble or hybrid is available from this launcher.

## Windows CMD operations

Open Command Prompt at the project root. The launcher selects the interpreter for each child process, waits for exit and checks its completion manifest. It needs no Codex session, activated environment, network or administrative permission. Use the existing checkout with its local Phase 5 B cache, CPU and CUDA environments. Keep the terminal open during execution.

```bat
cd /d C:\Users\PRIYA\PIGT
phase5_baselines.cmd preflight
phase5_baselines.cmd status
```

Preflight checks interpreters, CUDA availability for selected devices, frozen inputs, cache hashes and disk headroom. Status reads progress without showing outer performance. It refreshes [experiment_status.csv](experiment_status.csv) for all 15 combinations. Pending means no run directory. Incomplete includes active, paused and failed attempts. Check the timestamp and stage. A completion marker indicates an export was published. Use verify for a fresh hash check.

**After explicit execution approval**, choose one launch command. Omitted selectors mean all folds or all baseline models. Order is F1 through F3, then within each fold persistence, Ridge, GRU, DLinear and STGCN.

```bat
phase5_baselines.cmd run
phase5_baselines.cmd run --fold F1
phase5_baselines.cmd run --model gru
phase5_baselines.cmd run --fold F2 --model stgcn
```

In a second CMD window at the same project root, inspect progress or request a cooperative stop.

```bat
phase5_baselines.cmd status
phase5_baselines.cmd status --fold F2 --model stgcn
type data\phase5\full_fold\B\seed42\F2\stgcn\progress.log
phase5_baselines.cmd stop
```

The stop flag applies to this queue globally. Wait for the first terminal to return. Neural jobs finish the current epoch and inner validation before pausing. Ridge saves the current prefix. Export pauses between batches and restarts from the frozen checkpoint on resume. An urgent Ctrl+C can discard work since the last saved boundary. After a power failure, check the last log line and ensure the prior worker has exited. OS file locks prevent competing instances from writing the same job.

```bat
phase5_baselines.cmd resume
phase5_baselines.cmd resume --fold F2 --model stgcn
phase5_baselines.cmd verify --fold F2 --model stgcn
phase5_baselines.cmd verify
```

Resume clears the stop flag and includes unstarted jobs in the selected scope. Repeat the original filters to constrain recovery. Run refuses incomplete directories. Both commands verify completed experiments before skipping them. Verification exits with failure if any selected experiment is incomplete, corrupt or incompatible. Do not manually delete a completion marker to bypass errors. Preserve the directory and investigate.

GRU and STGCN select .venv_cuda. The other three select .venv. GPU failure stops the queue. To request CPU explicitly on a machine with the CPU environment, use the following options. A device change is logged in progress.log and the epoch history. Cross-device recovery cannot promise bitwise identity. The CUDA-specific random stream is restored only for compatible CUDA continuation.

```bat
phase5_baselines.cmd preflight --cpu
phase5_baselines.cmd run --model gru --cpu
phase5_baselines.cmd resume --fold F2 --model stgcn --cpu
```

## Training and information boundaries

Use configuration B, seed 42, four CPU threads, 12,225 ordered nodes and 97,800 directed edges. Read physical seven-day inputs and next-day eight-target labels through the lazy Phase5Dataset. Counts below are usable dates. The incomplete history targeting November 8, 2022 remains excluded. Every outer date is retrospective.

| Fold | Training cutoff | Inner dates | Outer dates | Train / inner / outer |
|---|---|---|---|---|
| F1 | 2023-11-12 | 2023-11-13 to 2023-12-31 | 2024-01-01 to 2024-04-30 | 369 / 49 / 121 |
| F2 | 2024-03-12 | 2024-03-13 to 2024-04-30 | 2024-05-01 to 2024-08-31 | 490 / 49 / 123 |
| F3 | 2024-07-13 | 2024-07-14 to 2024-08-31 | 2024-09-01 to 2024-12-31 | 613 / 49 / 122 |

Use each fold's training-only supports and feature, target and delta moments. The historical global and smoke scalers are excluded. Input angles become sine and cosine. Convert persistence from physical values into target normalization before neural residual addition. Decode the angle from the predicted unit pair and restore physical order. Persistence repeats the last observed input.

Ridge scans usable training dates once in chronological order, accumulating float64 normal equations for all valid node-days with 98 predictors and an unpenalized intercept. Use separate masks for the seven linear targets and the two coordinates of direction. Solve with unit L2 penalty. Never sample this fit. Prefix recovery saves every 32 dates, on cooperative stop and at the end.

Use unchanged Phase 3 architectures, AdamW with learning rate 0.0015 and weight decay 0.0001, float32 batches of four including a short final batch, seeded shuffling and gradient norm clipping at one. Use the frozen masked delta-balanced, circular and positivity objective. Reject nonfinite losses, gradients and valid predictions. Compute chronological inner loss under gradient-free evaluation with window-weighted batch means. Step ReduceLROnPlateau once per epoch with factor 0.5, patience two and floor 0.00001. Retain the earliest strict minimum. Stop after six epochs without improvement or 30 epochs. Do not refit with validation labels.

Write best.pt and history.json and publish frozen.json before loading any outer dataset for forecasting. File integrity checks may hash the shared daily cache before fitting. No outer values enter model fitting, selection, normalization or scheduling. Only the frozen model generates the two exports. No scores control the queue. Treat outer outputs as sealed until all planned Tier B fits are frozen, including subsequent PIGT work. This is a research procedure, not encryption. Never use these outer results to revise subsequent runs.

## Storage, integrity and handoff

The ignored root is data/phase5/full_fold/B/seed42. Each F1, F2 or F3 folder contains one directory per model. Each completed directory contains the following files.

- config.json records the model, fold, source signature and full plan. best.pt contains selected weights or Ridge coefficients. Persistence has a definition-only checkpoint. history.json contains epoch records, Ridge counts or an empty persistence history. Selected epoch is null for methods without epoch selection.
- state-NNNN.pt and its JSON SHA-256 marker hold resumable generations. Neural snapshots include current and best weights, optimizer, scheduler, Python, NumPy, Torch and when applicable CUDA random states. Recovery scans newest to oldest for a valid pair. A mismatched source signature fails closed.
- frozen.json fixes selected epoch, device, history and best checkpoint hashes. nodes.npy holds row-major geographic IDs. runtime.json records final attempt duration and worker memory peaks, plus completed neural epoch durations across attempts. Consult progress.log for earlier interrupted attempts. ETA is approximate and excludes future jobs.
- inner_validation and outer_evaluation each contain predictions.npy and truth.npy as physical float32 [dates,nodes,8], valid.npy as boolean support, dates.npy as daily dates, daily_mae.npy and daily_mse.npy as float64 [dates,8] plus metrics.json. Use the valid mask for every analysis. Decoded direction uses degrees and shortest signed arc in [-180,180). Dates get equal weight in target MAE and root mean daily squared error. Skill is 100 times one minus the ratio of model MAE to persistence MAE, averaged equally by target, with a second average dropping salinity. Zero reference denominators give null skill.
- complete.json is written atomically after artifact hashing. It covers all required final artifacts. Live logs, intermediate recovery generations and temporary files are outside that manifest. A partially written export is never marked complete.

For Phase 6, first verify the selected runs. Copy each complete experiment directory with its manifest, the Phase 5 protocol and configuration records and the corresponding data/phase5/B/F*/graph.npz for coordinates and bathymetry. Preserve the relative directory structure, source files and line endings for exact source-signature verification. Keep intermediate states for recovery if training is unfinished. On receipt compare every final file SHA-256 to complete.json. Load prediction arrays read-only with NumPy mmap_mode="r". Match node IDs to graph nodes before any spatial analysis. Keep local artifacts, environments and wheels out of Git.

## Capacity and verification

The five baseline families project to about 189.5 minutes across all folds at 30 neural epochs based on [the prior budget](final_compute_budget.csv). This excludes PIGT, full-fold overhead, outer scoring and export. Neural early stopping and sustained throughput may change duration. The largest estimate is not a deadline.

For 2,565 exported model-dates, prediction, truth and mask storage totals 2,257,713,000 bytes. Preflight adds 32 MiB per experiment for checkpoints and metadata and keeps 1 GiB free. The full pending queue therefore requires 3.57 GiB free. Checks conservatively budget an incomplete experiment again on resume. Existing cache, wheels and environments are already on disk.

The following tests use temporary synthetic experiments and a read-only F1 adapter check. They do not start the scientific queue.

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
.venv_cuda\Scripts\python.exe -m unittest discover -s tests -p test_phase5_full_fold.py
.venv_cuda\Scripts\python.exe -m unittest discover -s tests -p test_phase5_device_benchmark.py
```
