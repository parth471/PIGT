# PIGT model diagnosis and implementation report

Generated from the checked-in source and local artifacts on 2026-12-07. Evaluation uses the existing arrays; no raw data was downloaded or regenerated. The test split was used once to audit the incumbent and report fixed baselines. It was not used to select or tune the new architecture.

## Executive finding

The available eight-target PIGT checkpoint is a preliminary model, not a trained production baseline. Its metadata says it saw 40 of 549 training windows for five epochs (the saved best state is epoch 4). It has a sizeable train/validation loss gap (0.259 vs 1.005), and its test MAE is worse than persistence for every target. A fixed Ridge model trained on 80,000 training node/date samples is better than the checkpoint for all targets and is the strongest measured model on this test split. That result points to failure to retain the one-day state signal and poor use of the current small training run, not a need for a larger Transformer.

No improvement is claimed for the new graph-temporal architecture: only a one-epoch, 3-train/2-validation-sample smoke run was practical to verify here. The next full training run must be selected on validation and then scored once on test.

## Existing implementation

`PIGTModel` projects 13 features to 64 hidden units, applies two GCNConv layers independently at each of seven dates, then applies a two-layer, four-head Transformer separately to each node's seven embeddings. It selects only the final Transformer token and maps it to eight standardized target values. The graph has 12,204 nodes and 97,632 directed coordinate kNN edges (`k=8`). The graph builder saves edge distances, but the model never consumes them. The edges come from geographical proximity only; there is no coast/ocean transport connectivity or learned edge relation.

Training uses equal-weight standardized squared error across linear targets and wrapped angular error for wind direction, AdamW (1e-3, weight decay 1e-5), batch size 1, gradient norm clipping at 1, and patience 5. The incumbent training loop has no learning-rate scheduler or saved epoch history. Its default output name was also rejected unconditionally by its own overwrite guard, preventing the documented default run; the default now points to a distinct filename and still refuses to overwrite an existing file. Only checkpoint-level losses are available, so an original loss curve cannot be reconstructed.

## Data audit

| Check | Finding |
|---|---|
| Split arrays | Train 549, validation 118, test 118; `X=[B,7,12204,13]`, `Y=[B,12204,8]`, float32. |
| Target order | SST, salinity, U, V, SWH, wind speed, wind direction, pressure. Metadata, scaler dictionary, and model/evaluator order agree. |
| Time order | Window targets are contiguous and chronological. Training targets are 2022-11-08–2024-05-09; validation 2024-05-10–2024-09-04; test 2024-09-05–2024-12-31. Context windows at split boundaries use only earlier observations; target dates do not overlap. |
| Normalization | Existing scalers are based on training-period data, and inverse transformation reproduces reported physical-unit metrics. The original cutoff is slightly early: it excludes the final two training target dates; it does not include validation dates. `03_build_dataset.py` now fits through the final training target, exclusive. Existing arrays/scalers were intentionally not rebuilt. |
| Missing values | All six final X/Y arrays are finite. The upstream raw audit reports some SWH missingness before common-node filtering; the builder retains nodes with complete SST/salinity/currents/SWH coverage and aborts if target NaNs remain. Short gaps in other fields are linearly filled up to three days. |
| Node order / graph | Node coordinates are the row-major common mask order saved alongside arrays; graph construction uses those same coordinate arrays. Edge indices are within `[0,12203]`, with no self loops. |
| Static inputs | Bathymetry, latitude, and longitude are repeated at all seven timesteps. Latitude/longitude use spatial min-max scaling; other channels use StandardScaler. This is safe but redundant. |
| Temporal alignment | ERA5 and wave data are daily aggregated and linearly regridded to the ocean grid. Daily timestamp alignment is via xarray coordinates. Existing preprocessing linearly interpolated wind direction in degrees and formed daily wind speed as the magnitude of daily mean components; both are corrected in source for the next rebuild. |
| Circular direction | Existing input direction is standardized as a scalar degree value, which has a discontinuity at 0/360. Existing target loss wraps angle errors, but the input representation and gridded direction are still problematic. The new model adapter encodes input direction as sine/cosine, and its output is a unit vector. |

The report does not claim that historical overlapping input windows leak future targets: windows share past context across a boundary, but target dates remain disjoint. The original verifier's hard-coded leakage assertion was not treated as evidence; dates were derived from the window construction.

## Test results: physical units

The Ridge model uses a fixed `alpha=1`, fits 80,000 randomly sampled training node/date rows, and has separate validation results in `ridge_metrics.json`. It is a transparent per-node linear baseline over all seven dates of input, with circular wind-direction features and sine/cosine direction outputs. Test results were not used for model selection.

| Target | Existing PIGT MAE | Persistence MAE | 7-day mean MAE | Train climatology MAE | Ridge MAE | Ridge RMSE | Ridge R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| SST (°C) | 0.696 | 0.098 | 0.206 | 0.779 | **0.089** | 0.125 | 0.979 |
| Salinity (1e-3) | 0.503 | 0.233 | 0.524 | 1.157 | **0.211** | 0.393 | 0.964 |
| U current (m/s) | 0.118 | 0.093 | 0.114 | 0.232 | **0.082** | 0.113 | 0.834 |
| V current (m/s) | 0.125 | 0.092 | 0.123 | 0.252 | **0.084** | 0.115 | 0.874 |
| SWH (m) | 0.343 | 0.203 | 0.362 | 0.395 | **0.178** | 0.254 | 0.799 |
| Wind speed (m/s) | 1.748 | 1.181 | 1.859 | 2.096 | **1.093** | 1.434 | 0.684 |
| Wind direction (degrees, circular) | 51.330 | 20.489 | 40.799 | 84.058 | **19.666** | 31.861 | n/a |
| Pressure (hPa) | 2.036 | 0.746 | 1.400 | 2.369 | **0.659** | 0.911 | 0.909 |

On validation, Ridge was lower-error than the saved PIGT checkpoint for every target and lower than persistence for seven targets; direction MAE was 10.74° for Ridge and 10.93° for persistence. Ridge validation MAEs in target order are 0.098°C, 0.099, 0.070m/s, 0.071m/s, 0.176m, 0.967m/s, 10.74°, and 0.750hPa. Existing PIGT validation MAEs are 1.453°C, 0.531, 0.161m/s, 0.137m/s, 0.541m, 3.043m/s, 53.68°, and 4.289hPa. Therefore Ridge is the currently selected model based on validation, before the test comparison above. The per-target validation results are in `results/diagnostics/ridge_metrics.json` and `results/diagnostics/validation/val_comparison.json`.

Existing PIGT has R² values of -0.006, 0.878, 0.685, 0.721, 0.278, 0.220, n/a, and 0.086 in target order. Its test errors exceed persistence for all eight targets. The Ridge test correlation coefficients are 0.989, 0.982, 0.913, 0.935, 0.895, 0.828, 0.848 circular, and 0.954. Wind direction is evaluated with shortest wrapped angle error and circular correlation; ordinary R² is intentionally omitted.

The train climatology is a per-node circular/linear mean computed from training targets only. The seven-day average is a diagnostic baseline, not a forecast skill benchmark. They show that static or short moving means lose skill for rapidly changing fields. Spatial node MAE and date-by-date MAE are saved for PIGT and the non-learned baselines. PIGT predictions fall within the broad physical bounds from the raw audit for all eight targets; this checks gross range only, not heat, salt, or momentum conservation.

## Root causes and design choices

1. **Undertraining and overfit risk:** the saved model sees 40/549 windows and only four effective epochs. Training loss is much lower than validation loss. The test results confirm weak generalization.
2. **Training entry-point defect:** the original trainer's default checkpoint filename was in its own reserved-name rejection set, so a normal run could not start unless the user set an alternate filename.
3. **No persistence path:** the original head predicts absolute states after graph and attention blocks. It has no explicit skip from today's observed value, despite persistence being a very strong baseline for these daily fields.
4. **Unhelpful temporal readout for a short window:** attention is computed per node over only seven points, then only the final token is retained. A compact temporal convolution with receptive field seven is a better-sized test for this data volume, though it still needs a full validation run.
5. **Direction encoding and gridding:** scalar degree normalization and angle interpolation are discontinuous. Direction is now spatially interpolated and temporally gap-filled in vector space in the preprocessing source, and is sine/cosine encoded for the new model.
6. **Limited graph semantics:** the current graph is geographical kNN. It is a reasonable local adjacency, but does not encode currents, coast barriers, bathymetry-dependent flow, or distance weights. No oceanographic connectivity graph was added without evidence or a defensible connection rule.
7. **No defensible PDE penalty from these inputs:** daily surface snapshots lack heat flux, mixed-layer depth, vertical structure, and forcing terms needed to close heat/salt/momentum budgets. Adding an arbitrary smoothness or advection penalty risks suppressing real fronts and currents. The new model uses only the justified circular geometry loss; it does not claim a PDE-informed constraint.

## Implemented model

```mermaid
flowchart LR
  A[7 days x 13 inputs] --> B[Encode wind direction as sin/cos]
  B --> C[Input projection]
  C --> D[Residual GCN x 2 per date]
  D --> E[Dilated temporal residual convolutions, dilation 1 and 2]
  E --> F[Latest + temporal mean]
  F --> G[Seven target-specific delta heads]
  H[Today's seven observed targets] --> I[Re-standardize persistence state]
  I --> J[Persistence + learned delta]
  G --> J
  F --> K[Wind direction two-component unit vector]
```

For hidden state `h_t`, spatial updates are residual: `h' = LayerNorm(h + GELU(GCN(h)))`, repeated twice. Two kernel-3 temporal convolutions with dilations 1 and 2 cover all seven input days; latest and mean pooled states are fused. For each non-angular target, `z_hat_(t+1) = z_t + delta_theta`, where `z_t` is today's value re-standardized with a scaler fitted on training targets only. This makes persistence the zero-delta solution. Wind direction is predicted as `(sin(theta), cos(theta))`, normalized to the unit circle.

The objective is an equal-target average: `L = (sum_j MSE_j + lambda_dir * (1 - cos(delta_theta))) / (7 + lambda_dir)`, with `lambda_dir=1` by default. The angular term is half the squared chord distance between unit vectors, so it measures the shortest angular discrepancy without a 0/360 jump. It has no physical units; the seven linear targets are standardized on training targets so their MSE scales are comparable. Target-specific heads avoid forcing the last projection to share one output mapping across different dynamics.

The model keeps the existing graph and node ordering. It is CPU/GPU compatible, seeded, uses AdamW, gradient clipping, validation-based ReduceLROnPlateau, early stopping, no-overwrite checkpoints, optimizer/scheduler recovery, and per-epoch JSON logs. Mixed precision is omitted because it is unnecessary for the smoke run and can destabilize circular normalization.

## Experiments and artifacts

| Experiment | Status |
|---|---|
| Existing PIGT | Evaluated all 118 test dates; preliminary 40-window checkpoint. |
| Persistence / 7-day mean | Evaluated all 118 test dates, all nodes, all eight targets. |
| Ridge(alpha=1) | Fit on 80,000 training node/date rows; validation and test scored separately. |
| Improved graph-temporal architecture | One-epoch smoke test on 3 train and 2 validation windows passed; no forecast skill claim. |
| Improved model with PDE loss | Not run: available fields do not support a valid closed-budget constraint. |

The smoke checkpoint was additionally run over all 118 validation dates to verify its saved-scaler inverse transform and inference path. Its MAE/RMSE were SST 0.111/0.167°C, salinity 0.374/0.442, U 0.107/0.134m/s, V 0.085/0.110m/s, SWH 0.213/0.286m, wind speed 1.083/1.451m/s, wind direction 96.25/102.51°, and pressure 0.952/1.209hPa. This checkpoint was fit to three windows and is intentionally not a fair trained-model comparison; the poor direction result especially demonstrates why it must not be presented as an improvement.

Key files under `results/diagnostics/`: `test_comparison.json`, `validation/val_comparison.json`, `ridge_metrics.json`, split prediction arrays, node and date error arrays, the sampled Ridge training row indices, and the plots below. The fitted Ridge model is saved at `results/checkpoints/ridge_baseline.pkl`. `results/training/pigt_improved_history.json` records only the smoke run. Existing original checkpoints were not modified. Smoke checkpoints use explicit `pigt_improved_smoke_*.pt` names.

Ridge physical-unit test predictions were regenerated through the saved inference artifact and scalers. They match the evaluation predictions exactly for all seven linear targets; circular direction differs by less than `3.1e-5` degrees after unit-vector decoding.

![Test baseline comparison](diagnostics/baseline_comparison.png)

![Existing PIGT actual versus predicted](diagnostics/pigt_actual_vs_predicted.png)

![Selected Ridge actual versus predicted](diagnostics/ridge_actual_vs_predicted.png)

![Existing PIGT spatial test errors](diagnostics/pigt_spatial_error.png)

![Test date-by-date errors](diagnostics/temporal_error_distribution.png)

![Observed and forecast maps for the final test date](diagnostics/bay_of_bengal_prediction_maps.png)

## Run commands

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe 04_verify_final_dataset.py
.\.venv\Scripts\python.exe src/models/diagnose_forecasting.py
.\.venv\Scripts\python.exe src/models/evaluate_linear_baseline.py
.\.venv\Scripts\python.exe src/models/plot_diagnostics.py
$env:PIGT_EVAL_SPLIT = 'test'
.\.venv\Scripts\python.exe src/models/predict_ridge.py
```

For a full improved training run, leave the sample caps unset (or remove them from the environment):

```powershell
$env:PIGT_IMPROVED_EPOCHS = '40'
$env:PIGT_IMPROVED_PATIENCE = '6'
$env:PIGT_SEED = '42'
.\.venv\Scripts\python.exe src/models/train_improved_pigt.py
```

The best checkpoint is selected by validation loss. Evaluate validation first, review it, then evaluate test once after model selection:

```powershell
$env:PIGT_EVAL_SPLIT = 'val'
.\.venv\Scripts\python.exe src/models/evaluate_improved_pigt.py
$env:PIGT_EVAL_SPLIT = 'test'
.\.venv\Scripts\python.exe src/models/evaluate_improved_pigt.py
```

To resume the latest saved best state, set `$env:PIGT_IMPROVED_RESUME = '1'`. To run a smoke test, set `PIGT_IMPROVED_MAX_TRAIN_SAMPLES`, `PIGT_IMPROVED_MAX_VAL_SAMPLES`, and a distinct `PIGT_IMPROVED_CHECKPOINT` filename. The trainer refuses to overwrite a checkpoint.

## Limitations and next experiments

- The new graph-temporal network has not been trained on all 549 windows, so its test performance is unknown. The Ridge and persistence baselines are presently better-supported choices.
- The existing arrays preserve the old spatially interpolated wind-direction field. The preprocessing fix affects only a future rebuild from the already-present raw data; the arrays were not silently regenerated.
- One test period covers only September–December 2024. A longer historical span or blocked rolling-origin evaluation is needed to establish seasonal robustness.
- Compare the improved model against Ridge and persistence on validation first. If it still loses, test a smaller residual MLP or node-wise linear model before adding graph complexity. Then test distance-weighted/bidirectional edges and oceanographic connectivity as isolated ablations.
- Evaluate event subsets (monsoon transitions, storms, calm periods), uncertainty calibration, and neighborhood consistency. Add conservation losses only when the required forcing and vertical variables are available and the discretized residual can be unit-checked.

## References

- GraphCast demonstrates graph message passing for global weather forecasting, but uses a multi-scale mesh and extensive reanalysis training; it does not validate coordinate kNN as ocean connectivity here: [Lam et al., *Learning skillful medium-range global weather forecasting*](https://doi.org/10.1126/science.adi2336).
- Temporal convolutions are a well-established alternative to recurrent sequence encoders; the present short-window TCN is a modest architecture hypothesis, not a claimed transfer of benchmark results: [Bai, Kolter & Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*](https://arxiv.org/abs/1803.01271).
