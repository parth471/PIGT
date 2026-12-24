# Phase 9 technical handoff · Phase 8 final

**Ready for offline inference verification.** Evaluate the shared T+1 PIGT v3 and three separately trained direct PIGT v3 models for days 3, 5 and 7. There is no jointly trained multi-head checkpoint. Direct PIGT leads by macro eight-target skill, especially at seven days. Retain STGCN for wind and salinity-excluded comparisons and direct Ridge for low-cost testing. This is a recommendation for engineering evaluation. Live deployment and a production refit are unapproved. F1–F3 are historical benchmark models with distinct cutoffs. Do not present F3 as a final operational fit.

## What to transfer

Start with the repository at 8c0ebc7ae92499d1e0a0f99f71fe41429675b693 plus the exact Phase 8 [publication allowlist](publication_allowlist.txt). No publication was performed. Copy relative paths, preserving bytes and line endings. Git alone omits the binary assets. Use [transfer_manifest.csv](transfer_manifest.csv) for every required path, purpose, distribution, size and SHA-256. Obtain the inventory through a trusted channel. Check redistribution rights before moving any data. The manifest and artifact inventory are separate integrity roots. The latter includes the manifest.

For the compact inference bundle add the external rows whose purpose is **inference** or **code**. This includes config.json with machine metadata, sample.npz, evaluation_7/expected.npz, all three fold graphs, scalers, selected weights, node IDs, configurations, histories and Ridge matrices. Keep credentials and source data outside the release. For exact research replication transfer all other external rows as well. Reproduction rows include daily observations, age codes, imputation means, usable dates, support, spatial weights and frozen reference and Phase 8 arrays. Evidence includes logs and provenance. Archive rows include both resume generations, pilot, smoke and historical snapshots. None of these archive checkpoints should be used for inference.

The checkpoint column in [training_summary.csv](training_summary.csv) is named path. It lists all 18 direct paths and SHA-256 digests, selected epochs and validation losses. The manifest also lists the following exact path families, where f is F1/F2/F3 and h is 3/5/7.

- data/phase5/pigt_v3/B/seed42/{f}/best.pt and data/phase5/full_fold/B/seed42/{f}/{stgcn,ridge,persistence}/best.pt hold one-day references. Verify config.json, frozen.json, history.json and nodes.npy. Persistence simply repeats the latest observed physical fields.
- results/phase8_multiday_forecasting/train/{f}/{pigt_v3,stgcn}/{h}/best.pt contains weights, job, epoch and signature. Match complete.json, then load the state dict strictly into the corresponding Phase 5 constructor. The direct models use seven-day observed input and predict their own lead in one forward pass. Use the same original observed anchor for each lead.
- results/phase8_multiday_forecasting/{f}/ridge_coefficients.npy contains unit-penalty full-row solutions for 3, 5 and 7 in consecutive nine-column groups. Column 99 of the design is the intercept.
- data/phase5/B/{f}/graph.npz and scaler.json must travel together. Never mix across folds. Use indices to read raw daily columns and nodes as spatial identities. See results/phase5_temporal_generalization/PREPROCESSING_REPORT.md and preprocessing_manifest.json for source provenance.

## Second-machine acceptance

Tested Windows, Python 3.10.11, Ryzen 7 5800H, 16.48 GB RAM and RTX 3050 Ti Laptop (4 GiB), NVIDIA driver 610.91. Recreate environments from [CUDA](environment_cuda.txt) and [CPU](environment_cpu.txt) package snapshots with a compatible PyTorch wheel source. Use PyTorch 2.13.0+cu130, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, xarray 2025.6.1 and threadpoolctl 3.6.0 for the validated CUDA path. CPU analysis uses Matplotlib 3.10.9. Do not copy virtual environment directories. Validate the GPU driver/runtime before comparing outputs.

Run from the repository root with the compact bundle. The first check validates code and inference file hashes. The second replays the saved example with the original limits and exits nonzero on any discrepancy.

~~~powershell
.venv_cuda\Scripts\python.exe -B -m src.models.phase8_release --inference
.venv_cuda\Scripts\python.exe -B -m src.models.phase8_examples --device cuda
~~~

sample.npz contains x, nodes, issues (2023-12-31 and 2024-01-01), valid_dates and expected recursive PIGT forecasts. evaluation_7/expected.npz contains persistence [2,N,8], ridge and stgcn [2,4,N,8], plus ridge_direct, stgcn_direct and pigt_v3_direct [2,3,N,8] for days 3/5/7. T+1 comes from each family's shared reference. Inputs are already assembled. The sample checker runs all strategies offline without loading the historical daily cache.

For the full research bundle also run the following.

~~~powershell
.venv\Scripts\python.exe -B -m src.models.phase8_verify --check
.venv_cuda\Scripts\python.exe -B -m unittest discover -s tests -p test_phase8*.py -v
.venv_cuda\Scripts\python.exe -B -m src.models.phase8_sample
~~~

The supplementary CPU diagnostic is `.venv\Scripts\python.exe -B -m src.models.phase8_examples --device cpu`. Expect failure on this machine. All 28 CUDA model/lead sample comparisons were exact. CPU exceeded the original tolerance in 11/28, specifically all PIGT rows (including the duplicated T+1 reference) and recursive STGCN at 3, 5 and 7. This repeated in both local PyTorch environments. Direct STGCN and Ridge passed this sample. CPU and CUDA encoded PIGT inputs are identical. The repeated CPU trace was exact. Float32 differences first appear in spatial gradients (1.49e-8 maximum) and input projection (1.91e-6), reaching 3.62e-4 after the temporal transformer. This localizes divergence to backend model computations without isolating a single kernel. Maximum seven-day direction differences were 0.02341° recursive and 0.01622° direct PIGT. Retain absolute tolerances [1e-5, 1e-5, 2e-6, 2e-6, 2e-6, 1e-5, 0.002, 0.00013] with angular wrapping. See [per-device evidence](evaluation_7/portability.json). Do not certify CPU parity or another machine before testing.

## Data contract

Physical history x has float32 shape [batch,7,12225,13] ordered oldest to newest, days t−6 through t inclusive. Use UTC daily valid dates, frozen node IDs and full graph support. First eight physical fields in order are also target order.

| Index | Field | Units | Recursive update |
|---|---|---|---|
|0|Sea surface temperature|°C|predicted SST|
|1|Salinity|1e-3|predicted salinity|
|2|Eastward surface current|m/s|predicted u|
|3|Northward surface current|m/s|predicted v|
|4|Significant wave height|m|predicted SWH|
|5|Wind speed|m/s|predicted speed|
|6|Wind direction from north, clockwise|degrees|decoded predicted direction|
|7|Pressure|hPa|predicted pressure|
|8–10|Bathymetry, latitude, longitude|m, degrees north, degrees east|fixed graph static columns|
|11–12|Day-of-year sine and cosine|unitless|advance date using phase5_dataset.calendar|

Configuration B averages 00/06/12/18 UTC wind magnitudes. Meteorological direction uses mean vector components. Reproduce the upstream daily products and causal fill rules in Phase 5 PREPROCESSING_REPORT.md. Carry observed values up to seven days, then use supported same-day spatial means with circular direction. Imputations cannot reset age. Reject unresolved input histories. No observed future weather, pressure or ocean values enter a recursive step. At each step shift by one day, append all eight predictions in physical units, retain geography and advance the deterministic calendar. Repeat through day seven. No clipping was used. Persistence repeats the last observed grid. Direct models instead use the same observed history separately for each lead.

Use phase5_baselines.encode to standardize features with the matching fold scaler. Direction uses identity scaling before sine/cosine expansion, producing 14 input channels. Persistence anchors use target moments. Graph input uses edge_index [2,97800], edge_attr and grad_weights with exact training order. PIGT v3 is phase5_device_benchmark.SmokeV3, the Phase 5 worker constructor with hidden width 32, one transformer layer and skip heads removed. STGCN uses phase3_baselines.STGCN with gated temporal convolution and neighbor aggregation. Ridge flattens 7 × 14 channels per site and adds an intercept.

phase5_metrics.physical inverts the seven linear channels [0,1,2,3,4,5,7], decodes atan2(sin,cos) modulo 360 and falls back to the last angle below pair norm 1e-6. Return physical predictions [batch,4,12225,8] in lead order [1,3,5,7], plus issue dates, valid dates, nodes and validity. On disk F*/{model}.npy is float32. Persistence stores a singleton lead and valid.npy is a broadcastable all-true mask [1,1,12225,8] verified against every evaluation label. dates.npy is [origins,4]. Recover truth by valid-date index relative to 2022-11-01 and graph indices, never by assuming node IDs equal raw column positions.



## Computational needs and safeguards

On this host, all four lead checks across 348 origins took 67.83 seconds for direct PIGT including shared T+1, 111.05 seconds recursively, 41.30 seconds for direct STGCN, 58.77 recursively, 31.59 seconds for direct Ridge, 50.17 recursively and 2.21 for Persistence. These are replay benchmarks including data preparation and comparison, with cached models and different batch sizes. They do not predict end-to-end service latency. Peak neural replay allocations were 278.5 MB for PIGT batch two and 624.2 MB for STGCN batch four. Training used up to 2.014 GB allocated and 2.751 GB reserved. The full queue ran one GPU worker for just over two hours. See [costs](evaluation_7/inference_cost.csv) and [shared Ridge timing](evaluation_7/ridge_shared_t1.csv).

The next team should perform the following acceptance steps.

1. Verify all transferred hashes and reproduce the sample on the target runtime. Keep raw outputs and log device, latency, memory, axes and discrepancies. Investigate any mismatch before promotion.
2. Freeze a separately reviewed model choice and fit cutoff. Validate on an untouched period, with more seeds, actual publication/ingestion timestamps, missing-slot and revision policies. This retrospective 2024 evaluation only tests seed 42.
3. Check temporal continuity, full graph coverage, node order, fill ages, calendars, unit conversions and scaler identity. Require a valid seven-day input with no future information and finite forecasts. Verify headings in [0,360), nonnegative wave height and wind speed, and plausible physical ranges. Explicitly flag violations and define a reviewed abstention or fallback policy. Preserve original predictions. At F3 T+7 direct PIGT retained 12 negative waves, and at F3 T+5 it produced 879 negative waves and 73 negative winds.
4. Agree on service latency, failure handling, observability and rollback criteria. The next team owns ingestion, inference service, monitoring and deployment. No API, dashboard or service was implemented in Phase 8.

Use [reproducibility_manifest.json](reproducibility_manifest.json) for isolated reconstruction and [FINAL_REPORT.md](FINAL_REPORT.md) for uncertainty and scientific limitations.

