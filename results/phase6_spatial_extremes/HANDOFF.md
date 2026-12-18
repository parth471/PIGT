# Phase 6 handoff and external artifact transfer

## Repository and reproduction

Phase 6 is on `parth_phase6`, based on Phase 5 publication commit `0157f4741c9e76b17d46e7038ea140a1aa4f109d`. Run these commands in Windows PowerShell from the repository root:

```powershell
.venv\Scripts\python.exe -m src.models.phase6_final_verify
.venv\Scripts\python.exe -m src.models.phase6_visualize
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase*.py" -v
```

The verifier checks manifests, checksums and frozen analysis outputs without writing to them. The visualization command regenerates only figures and tables from saved sufficient statistics and source metrics. It performs no model training, tuning or new hypothesis tests. CPU execution is sufficient. The tested local environment is Python 3.10.11 with NumPy 2.2.6, pandas 2.3.3, Matplotlib 3.10.9, SciPy 1.15.3, xarray 2025.6.1, PyTorch 2.13.0+cpu, Pillow 12.3.0 and psutil 7.2.2. No CUDA device or package installation is needed for Phase 6 analysis.

## Required scientific artifacts

`external_artifact_inventory.csv` is the authoritative file-by-file transfer list, including exact relative paths, byte sizes, SHA-256 checksums, role and whether optional. It contains 480 required files (about 3.86 GB) and 7 optional raw-source files (about 1.01 GB). The inventory labels every file as a frozen result, reproducible preprocessing cache, reproducible derived statistic, deterministic bootstrap index matrix, or optional raw source. Required caches/derived files can be regenerated from upstream inputs and frozen code, but are retained to reproduce the exact analysis quickly. Frozen experiment checkpoints and forecasts should be transferred intact; reproducing predictions requires checkpoint inference, while reproducing model weights would require training and is outside this handoff.

The required set includes:

- Configuration B Phase 5 daily input, source/geography metadata, fold graph, scaler, training means, age and usable-day arrays.
- All 18 completed forecasting experiments and their 360 manifest-listed artifacts: best checkpoints, histories/configuration/runtime, inner validation outputs and outer prediction/truth/validity/date/node exports.
- All Phase 6 data arrays: fold-specific thresholds/event masks and support, geographic node/static/weight data, daily spatial sufficient statistics, event-conditioned/error/confusion sufficient statistics, and 7-/14-day bootstrap date-count matrices.
- Files are memory-mapped NumPy arrays where the analysis uses large data. Do not replace event masks, observations, model predictions or sufficient statistics with recomputed approximations.

Raw NetCDF inputs are optional when reproducing Phase 6 from the frozen arrays and saved predictions. They are useful to rerun the upstream preprocessing/geographic audit. Optional paths and checksums are recorded separately in the transfer inventory.

## Transfer without duplicating existing files

1. Ask the receiving team for the SHA-256 inventory of files already present; transfer only paths whose size or digest is missing/mismatched.
2. Preserve repository-relative paths for each file. Place large data/checkpoint bundles in an approved shared artifact store or direct team transfer, outside ordinary Git. Keep one copy per identical SHA-256 and restore required paths through links/copies on the receiving system.
3. Transfer in manageable bundles (for example, `data/phase5/B`, each fold/model subtree in `data/phase5/full_fold/B/seed42`, then `data/phase6`). Do not put raw datasets, predictions, checkpoints or NumPy caches in a normal Git commit.
4. On receipt, verify with `Get-FileHash -Algorithm SHA256 <path>` and the matching rows of `external_artifact_inventory.csv`; compare byte size and digest exactly before running analysis.
5. Keep all saved forecasts and masks immutable. Phase 7 should consume them read-only.

The required transfer set is approximately 3.86 GB; optional raw sources add approximately 1.01 GB. Reuse files already present in a teammate's verified artifact store rather than sending duplicate copies. Do not use ordinary Git or Git LFS as a substitute for the external artifact handoff unless the team explicitly configures an artifact store for those data.

## Scientific directory map

- `data/phase5/B/`: Configuration B preprocessing and spatial caches.
- `data/phase5/full_fold/B/seed42/{F1,F2,F3}/{model}/`: all 18 baseline/PIGT completed runs and aligned forecasts.
- `data/phase6/F{1,2,3}/`: frozen threshold arrays, event masks and fold dates/support.
- `data/phase6/spatial/`: geographic coordinates/weights and daily/node sufficient statistics.
- `data/phase6/extremes/`: event error, paired comparison and weighted confusion sufficient statistics.
- `data/phase6/reliability/`: bootstrap date-count matrices for 7- and 14-day resampling.
- `results/phase6_spatial_extremes/`: reports, inventories, statistical tables, figures and publication tables.

`reproducibility_manifest.json` records the parent commit, verified results, environment, metric headline checks, and every required/optional transfer artifact. The manifest intentionally does not checksum itself.

## Phase 7 required inputs and priorities

Phase 7 needs the frozen forecasts/observations/masks/dates/nodes, geographic metadata/weights, training-only thresholds, event masks, regional support, daily spatial/event sufficient statistics, original and post hoc bootstrap matrices/results, and exact Phase 5 model/checkpoint metadata. Do not refit thresholds with evaluation data or select regions by model performance.

Recommended research priorities from Phase 6 evidence:

1. Improve pressure forecasting and validate atmospheric dependencies.
2. Improve circular wind-direction forecasting with explicit calm/strong-wind regimes.
3. Improve significant wave-height error in high-wave conditions.
4. Address shallow-water current and strong-current weaknesses.
5. Evaluate extreme-SST reliability with longer training history and independent event definitions.
6. Improve compound-event detection and temporal reliability with adequate date support.
7. Require improvements that persist without salinity while retaining existing salinity and SST strengths.
8. Add multi-seed training and an untouched later temporal holdout; respect spatial/temporal dependence.
9. Measure complete resumed-session runtime, GPU memory and isolated inference cost.

No Phase 7 model changes or training are authorized by this handoff.

