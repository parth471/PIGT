# Phase 5 milestone 4A | Engineering diagnostics only

Five CPU smoke checks finished in 41.36 seconds of runner time including setup, worker startup and checkpoint verification. This excludes the initial interpreter imports. The budget was 900 seconds. No PIGT, full-fold fit or outer score was run. Four inner dates cannot establish model quality or scientific rankings.

## Execution boundary

The [execution record](baseline_execution_config.json) captures the authorized override to the [original Tier A template](experiment_config.json). The runner has no options to change the date ranges, fold, seed, model list or epoch cap. Only F1 and seed 42 are enabled. Eight chronological usable targets from November 9–16, 2022 are shuffled once for neural updates using a deterministic permutation. The November 8 history was incomplete. Four inner targets from November 13–16, 2023 are read in order after fitting. Outer labels never enter training, validation or checkpoint tests. Only metadata counts are used for planning.

The SmokeData subclass uses Phase5Dataset lazy indexing on the shared B daily map. It bypasses full-fold scaler, age and graph files. All selected histories have complete support. The loader rejects any gap inconsistent with this assumption. Observed training support in both wind versions and static geography determine 12,225 sites and 97,800 directed edges before reading validation. A supplies eligibility only. Histories, labels and metrics use B.

- Feature moments use November 2–15, 2022, with 171,150 node-days per dynamic field. Target moments use November 9–16 with 97,800 observations per field. Adjacent label differences end November 10–16 with 85,575 pairs per field. Static depth uses each site once. Calendar, coordinates and angle follow the Phase 5 contract.
- Input shape is 7 by 12,225 by 13 and output shape is 12,225 by 8. The saved schema fixes channel order. Expand physical degrees into sine and cosine for the historical 14-channel models. Pressure precedes the two direction outputs internally. Restore direction at index six and pressure at seven for scoring.
- Persistence copies the latest physical fields. Neural residuals use those physical values transformed with target moments, independently of input scaling. The loss scales standardized linear errors by target standard deviation divided by delta standard deviation, then equally weights seven fields and half-squared unit-vector distance. Apply the 0.05 scaled negativity penalty to waves and wind speed. Missing cells are masked before reductions. Empty channels and unsupported histories fail explicitly.
- Ridge uses 512 distinct sites sampled deterministically per date (4,096 rows), seven days flattened to 98 predictors, a free intercept, penalty one and float64 solves for nine outputs. GRU, DLinear and STGCN import the original Phase 3 classes. Use AdamW with learning rate 0.0015, decay 0.0001, gradient norm cap one and batch one for eight updates each. A single epoch requires no scheduler or selection. The scientific batch-four, scheduler, early stopping and all-row Ridge specification remains frozen separately.
- Inner validation uses inference mode and checks physical-unit forecast dimensions and finiteness. Invert linear outputs with target moments and decode direction with atan2(sine, cosine), using latest direction for vectors below 1e-6. Compute absolute and squared errors on common valid labels, wrapping angles into [-180,180) degrees. Average daily spatial MAEs and take the square root of mean daily spatial MSE. The [diagnostic CSV](smoke_test_results.csv) follows manifest units including hPa, degrees and salinity as supplied. No metrics determine continuation or tuning.

## Hardware and measurements

The [hardware profile](hardware_profile.json) records a Ryzen 7 5800H with eight physical and 16 available logical cores, 15.35 GiB RAM, 6.71 GiB available and 15.49 GiB disk free. The RTX 3050 Ti Laptop GPU reported 3,764 of 4,096 MiB free. PyTorch 2.13.0+cpu on Python 3.10.11 exposes only CPU. CUDA paths remain untested. No software was installed.

| Model | Parameters | Fit ms/window | Fit pass s | Four inner forecasts s | Peak worker MiB | Checkpoint bytes |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 0 | — | — | 0.054 | 361.1 | 0 |
| Ridge | 891 | 23.79 | 0.190 | 0.121 | 426.9 | 8,795 |
| GRU | 4,905 | 110.49 | 0.884 | 0.179 | 452.5 | 66,015 |
| DLinear | 135 | 38.34 | 0.307 | 0.121 | 413.9 | 5,553 |
| STGCN | 11,913 | 246.97 | 1.976 | 0.341 | 552.8 | 151,991 |

Each model ran in a separate spawned process with four threads and no loader workers. Windows peak working set includes libraries, mapped pages and reload checks within that worker. Parent memory is separate. GPU allocations were inapplicable. Fit times include lazy loading, transformations and updates or the Ridge solve. They exclude optimizer construction, logging and checkpoint I/O. Validation includes loading, predictions and inverse transforms, excluding metrics and reload. Ridge time per window amortizes one sampled solve. Persistence has no fit. All predictions were finite. Each neural loss and gradient norm was finite. All four fitted models reproduced every selected forecast exactly after CPU checkpoint loading.

## Planning estimates only

[Detailed estimates](training_runtime_estimates.csv) multiply measured time per training window by 369, 490 and 613 usable dates. Inner times scale four predictions to 49 per pass. For Ridge multiply sampled time by 12,225/512 as a conservative row-count scenario. This scales fixed work too and could substantially overestimate streaming sufficient-statistic fitting. No full fit has been measured.

| Fold | Ridge fit min | GRU epoch s | DLinear epoch s | STGCN epoch s | Five baselines including validation at cap |
|---|---:|---:|---:|---:|---:|
| F1 | 3.49 | 40.77 | 14.15 | 91.13 | 80.48 min |
| F2 | 4.64 | 54.14 | 18.79 | 121.02 | 105.58 min |
| F3 | 5.80 | 67.73 | 23.50 | 151.40 | 131.08 min |

The measured-family extrapolation totals 5.29 hours at 30 neural epochs, including 5.05 hours for neural baselines. A rough complete Tier B scenario adds 8.35 hours for PIGT v3, yielding **13.64 serial hours**. This uses a historical relative-cost assumption only. The seed-42 MPS no-skip run took 1,649.14 seconds over 23 epochs. The corresponding DLinear, GRU and STGCN runs took 64.14/13, 410.36/30 and 569.52/23 seconds per epoch respectively. Dividing the no-skip epoch cost by the sum of the other epoch costs gives 1.653. Applying that multiplier to the CPU neural baseline projection is highly uncertain. See the [audited timing record](data_provenance.json) and the matching Phase 1 and Phase 3 seed_42 histories.

Batch size, thermal throttling, caching, hardware-specific graph costs and stopping epoch can materially change runtime. This scenario excludes outer scoring, artifact export, process startup and checkpoint overhead. It provides no runtime guarantee. Keep the four-thread CPU path as the verified option. Validate batch-four memory and implement the scientific runner separately before any full evaluation. CUDA would require a compatible build and separate deterministic graph and memory checks.

## Reproduction and recovery

From the repository root with the existing virtual environment, the following commands run only diagnostics and tests.

```powershell
.venv\Scripts\python.exe -m src.models.phase5_train --device cpu --threads 4
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
```

Use the same smoke command with --resume after interruption. Run a single instance at a time. The parent monitors the cumulative worker deadline and stops an over-budget worker. The ignored data/phase5/smoke/B/F1/seed42 directory holds progress.log, graph.npz, scaler.json and model subdirectories. Each fitted model writes smoke.pt via atomic replacement. Neural checkpoints include optimizer state, completed update log and accumulated training time. Resume checks configuration and model identity, reconstructs the seeded order and continues from the next completed-step boundary. Persistence and the small Ridge solve repeat on resume. Recovery after a forced interruption was not timed. End-of-fit reload was verified for every fitted model.

The suite passed 66 tests. All 23 original audited artifact hashes and 92 Phase 4 publication hashes matched after execution. The original training scripts, results, preprocessing cache and temporal protocol remain unchanged.
