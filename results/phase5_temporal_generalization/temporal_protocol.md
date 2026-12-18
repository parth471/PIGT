# Retrospective expanding-window evaluation

All 792 observation dates have informed prior work. These folds assess historical temporal stability conditional on prior research choices. None can establish independent prospective confirmation. The [audit](MILESTONE_1_SUMMARY.md), [Phase 4 report](../phase4_reliability/FINAL_REPORT.md) and [methods](../phase4_reliability/tables/table_09_methods.md) motivate the safeguards and reporting conventions.

## Calendar fixed before fitting

All dates below are inclusive targets. Counts are calendar windows before support masking.

| Fold | Train | Inner validation | Outer evaluation | Counts in order |
|---|---|---|---|---|
| F1 | 2022-11-08 – 2023-11-12 | 2023-11-13 – 2023-12-31 | 2024-01-01 – 2024-04-30 | 370 / 49 / 121 |
| F2 | 2022-11-08 – 2024-03-12 | 2024-03-13 – 2024-04-30 | 2024-05-01 – 2024-08-31 | 491 / 49 / 123 |
| F3 | 2022-11-08 – 2024-07-13 | 2024-07-14 – 2024-08-31 | 2024-09-01 – 2024-12-31 | 614 / 49 / 122 |

Use the last complete calendar year to cover an annual cycle with nearly equal four-month blocks. January–April spans winter and pre-monsoon conditions, May–August covers the transition and southwest monsoon, September–December covers late monsoon, withdrawal and post-monsoon into winter. These calendar groups cannot isolate seasonal effects from training length or year. Seven recent weeks allow repeated weekly cycles for validation while retaining at least 365 training targets even at the first origin. This limits calibration precision, so use a single scalar per target and no architecture search.

Use all 785 possible targets after seven initial days starting 2022-11-01. Avoid the historical seven-window reconstruction loss. For target t use exactly t−7 through t−1. For example, the first F2 outer history is April 24–30. Earlier observations cross boundaries because each next-day forecast advances the origin. No target enters its own history. The manifest repeats dates across folds by design, giving 1,988 assignments.

Start each fold from scratch. The [preprocessing contract](preprocessing_requirements.md) applies before any fit. Freeze transformations at the training cutoff. Use inner labels only for scheduling, stopping, checkpoint selection and hybrid calibration. Do not refit on validation. Freeze the entire prediction pipeline before outer scoring. An earlier fold's outer dates may become observed history, training or validation in a later fold according to this fixed calendar. Never feed outer scores or earlier fitted state into later decisions. Lock all runs and resource allocations before opening any scores. Keep outer reports sealed until all planned fits and calibrations finish. Record incomplete runs without selective retries based on performance.

## Comparison contract

The [configuration](experiment_config.json) pins source revision, ordered channels, seeds and optimizer. Apply the same seven-day histories, one-day horizon, target dates, domain and observation masks to every method in each fold and wind version. Inputs may be ignored by design.

- Persistence repeats the final available input state.
- Ridge uses the predict_ridge.py encoding flattened oldest first (98 predictors). Fit one multi-output baseline per fold using all valid training rows, target-specific masks, unpenalized intercept and summed squared loss with L2 penalty 1. Accumulate sufficient statistics in float64 chunks. The fixed penalty and full training support avoid a sampling search. No historical fitted object is reused.
- Freeze phase3_baselines.py residual GRU (32 hidden), DLinear (width-three endpoint-padded trend and residual projections), and STGCN (three width-three temporal convolutions with a 32-channel neighbor-mean graph stage). Use pigt_v3.py PIGTv3 with width 32, one transformer layer, graph and gradients enabled, no linear or direction skip heads. Train fresh, without Phase 2 checkpoint conversion.
- Use train_pigt_v2.py balanced training semantics with observed-label masks. Average seven linear squared errors scaled by training delta standard deviations and one half-squared unit-vector distance equally. Add 0.05 times the scaled wave-height and speed negativity penalty. Shuffle train windows each epoch with seeded RNGs. Evaluate chronological inner loss each epoch. Use float32 AdamW, batch four, learning rate 0.0015, weight decay 0.0001, gradient norm cap one. ReduceLROnPlateau in minimum mode halves the rate after patience two down to 0.00001. Stop after six epochs without strict improvement or 30 epochs. Restore earliest minimum inner loss. Smoke overrides the cap.
- Tier C reports each neural seed and the mean daily losses of seeds 7, 21 and 42 for each standalone family. Report within-fold seed metric range and sample SD. Separately average v3 physical forecasts with equal weights, using unit-vector means for angles. Blend that ensemble with Ridge per target using ensemble share 0.00 through 1.00 by 0.01, minimizing inner mean daily MAE, favoring the largest share on ties. Use weighted unit vectors for direction and the documented degenerate-vector rule. Save and freeze weights before scoring. No extra neural fits.

## Estimands and uncertainty

For each date and target calculate spatial means of absolute and squared physical residuals on common valid nodes. Use signed wrapped direction error ((prediction − truth + 180) mod 360) − 180 degrees. Average daily MAEs equally and take the square root of mean daily MSE for RMSE. For standalone summaries average seed losses before these reductions. Report physical units as in Phase 4, date and node counts, and missing dates.

Within fold compute 100 times the equal-target mean of (1 − model MAE / persistence MAE), both across eight targets and separately across seven excluding salinity with weights reset. Flag zero denominators or absent target support as undefined. For paired daily wins compare target daily MAEs and the daily equal mean of MAEs divided by corresponding fold persistence MAEs. Use common complete dates for aggregate wins. Report wins divided by eligible days, ties within 1e-9 separately, and losses. Compare each method to persistence, standalone v3 to each standalone competitor, ensemble to standalone v3 and hybrid to ensemble where available.

Give conditional 95% percentile intervals per fold for metrics and paired differences. Draw 5,000 paired non-circular moving-block samples with seed 42, uniform overlapping seven-day starts with replacement, concatenating and truncating to fold length. Repeat at 14 days for sensitivity. Keep calendar gaps masked, all models, seeds and targets together, and recompute denominators and nonlinear summaries per draw. Report undefined draws. Intervals are descriptive and unadjusted. No node-level or seed-level replication claims.

Across folds show equal-fold macro means, individual estimates and intervals, range, sign consistency and leave-one-fold-out means. Do not form an independent-fold standard error or pooled daily interval. Training overlaps, adjacent outer blocks may be correlated and there is only one evaluation year. Fold intervals condition on trained models and omit retraining uncertainty.

## Serial Windows planning per wind version

[Budget](compute_budget.csv) rows are alternative complete tiers. Resource ranges are reservations for planning only. No laptop speeds or peak allocations have been measured.

- A uses the first 8 train, 2 inner and 2 outer F1 windows, one epoch, seed 42. Check loading, shapes, masks, chronological access, finite outputs, circular scoring and checkpoint round trip. Use synthetic fixtures for blend arithmetic. Suppress scientific scores and intervals. Reserve 5–30 minutes for startup and checks.
- B runs all three folds with seed 42, persistence, Ridge and four standalone neural methods. No ensemble or hybrid claims.
- C repeats the complete three-fold comparison across all three neural seeds with one Ridge per fold and inner calibration per fold. Persistence requires no fit. Reuse identical B runs only with matching hashes and frozen settings. A separate A-wind replication costs another budget of the chosen tier.

The [audited histories](data_provenance.json) for Phase 1 no-skip and Phase 3 use 542 windows. Seed 42 totals about 2,693 seconds per origin, all seeds about 8,874 seconds. Multiplying each by three gives 2.24 and 7.40 serial neural hours at historical MPS durations. Mean training length here is 492 windows, but stopping epochs, validation length and hardware differ. For B and C reserve roughly 1.2–10 times these references rounded up to hours, allowing for overhead and slower CPU scenarios. This heuristic includes slack for Ridge, scoring and I/O, provides no upper bound and excludes source rebuilding.

Stream daily records and process one model at a time. At 12,204 nodes a float32 13-channel day is 0.61 MiB, a batch of four encoded histories about 18 MiB and one 32-channel edge tensor over four batches and five steps about 238 MiB. Allow 8–16 GiB host RAM and optionally 4–8 GiB CUDA memory for simultaneous activations, gradients, framework and OS. Smoke retains full spatial extent. A single eight-target prediction day is 0.37 MiB. B stores six streams over 513 inner plus outer dates (about 1.12 GiB), C stores sixteen including seed outputs and blends (about 2.99 GiB). Allow extra space for masks, checkpoints, logs and temporary files. Disk estimates exclude existing sources and shared daily cache (about 0.47 GiB for features alone). Avoid duplicated window arrays.

Future Windows runner work must replace run_phase3.py's fcntl lock with portable exclusive creation, remove the MPS guard, forced MPS environment and fallback flag, and override run_phase1.py's MPS default. Use train_pigt_v2.py device selection with explicit CPU or available CUDA, matching PyTorch build, CPU checkpoint mapping and consistent graph placement. Use guarded spawn entry points, zero loader workers initially and bounded CPU threads. Seed Python, NumPy and Torch including CUDA. Configure deterministic CUDA workspace before launch and check graph reductions under deterministic mode. Fall back to CPU explicitly if unsupported. Record versions and device. Isolate fold paths from historical defaults and replace reconstructed loaders. Resolve memory constraints in smoke before locking research runs.

## Future independent protocol

Before examining compatible post-December 2024 observations, register the next unexamined full 12-month Bay of Bengal interval after lock, products, units, spatial mapping, wind version, exclusions, metrics and issue clock. For prospective confirmation require dates after registration. Fit once on available earlier compatible data with the final 49 eligible consecutive days reserved for inner selection. Freeze before the first forecast. Ensure seven real preceding days at launch, never bridge a data gap. Archive predictions at 00 UTC before target observations arrive, with as-of ledgers and delayed verification against a fixed truth vintage. If timely inputs cannot be verified, defer operational claims and register a feasible lagged protocol separately. Retrospective later archives alone cannot prove live availability. The January 2025 Arabian Sea file is incompatible. No acquisition is part of this milestone.
