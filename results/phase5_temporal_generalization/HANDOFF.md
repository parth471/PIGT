# Phase 5 handoff

## Restore the working tree

Start with repository base fd38dbc8abe85bf4e12b06a7a03ebf6bc5aa1146 and the [listed Phase 5 files](publication_allowlist.txt). Keep the exact working-tree bytes including BOM and LF or CRLF. A Windows checkout with automatic translation may change hashes. Preserve a byte-for-byte archive of the listed files and restore those bytes after checkout if necessary. Retain the original base modules, including phase3_baselines.py and pigt_v2.py, in their recorded form. Use the inventory to identify mismatches. Never edit a frozen signature to accept altered data.

The [inventory](reproducibility_manifest.json) uses repository-relative paths, byte lengths and SHA-256. Its own digest is excluded to avoid recursion. Obtain the manifest from a trusted copy before loading any checkpoint.

- external contains 424 files (3,885,802,724 bytes). These include six original raw products under data/raw, the data/phase5/B cache with daily arrays, missingness, samples and F1–F3 graph.npz, scaler.json, age, means and usable-day files, plus the F1 smoke graph and scaler for regression tests.
- dependencies contains 118 additional files (4,642,423,294 bytes) for historical verification and source identity. Reuse matching files from the base and original Phase 4 handoff. Restore any missing Git LFS objects as real files. Historical audit inputs may include other regions and archived predictions. Their presence is solely for verification.
- data/phase5/full_fold/B/seed42/{F1,F2,F3}/{persistence,ridge,gru,dlinear,stgcn} and data/phase5/pigt_v3/B/seed42/{F1,F2,F3} contain 18 completed runs. Preserve complete.json, progress.log, config.json, frozen.json, history.json, runtime.json, best.pt and nodes.npy. Both inner_validation and outer_evaluation require dates, predictions, truth, valid, daily_mae and daily_mse NPY files plus metrics.json. The selected checkpoint is sufficient for the handoff. Keep recovery snapshots locally.

Use an access-controlled external drive or authorized object store under applicable data licenses. The following optional PowerShell copy uses a new destination on an attached drive. Replace the drive path as needed. Verify before removing any source media. No transfer is part of the analysis.

~~~powershell
$r = 'results/phase5_temporal_generalization'
$m = Get-Content "$r/reproducibility_manifest.json" -Raw | ConvertFrom-Json
$dest = 'E:\PIGT-phase5-transfer'
New-Item -ItemType Directory -Path $dest -ErrorAction Stop
foreach ($item in ($m.external + $m.dependencies + $m.publication)) {
    $to = Join-Path $dest $item.path
    New-Item -ItemType Directory -Path (Split-Path $to) -Force | Out-Null
    Copy-Item -LiteralPath $item.path -Destination $to -ErrorAction Stop
    if ((Get-FileHash -LiteralPath $to).Hash -ne $item.sha256) { throw $item.path }
}
Copy-Item "$r/reproducibility_manifest.json" (Join-Path $dest $r)
~~~

## Environment and exact replay

Use the repository root, Windows, Python 3.10, the existing CPU environment with PyTorch 2.13.0, NumPy 2.2.6, pandas 2.3.3, Matplotlib 3.10.9, SciPy 1.15.3, xarray 2025.6.1, a NetCDF backend and psutil 7.2.2. See cuda_environment.json for CUDA worker details (PyTorch 2.13.0+cu130 and compatible NVIDIA driver). CPU replay loads weights on CPU and needs no GPU. CUDA regressions require the separate GPU environment. Without CUDA report those four skips. Do not launch experiment queues to reproduce analysis.

~~~powershell
.venv\Scripts\python.exe -m src.models.phase5_verify
.venv\Scripts\python.exe -m unittest discover -s tests
$env:PYTHONPATH = "$PWD\tests"
.venv_cuda\Scripts\python.exe -m unittest -v test_phase5_device_benchmark.BenchmarkTests.test_cuda_deterministic_reduction test_phase5_full_fold.FullFoldTests.test_cuda_integration test_phase5_pigt.PigtTests.test_cuda_recovery test_phase5_pigt.PigtTests.test_cuda_smoke_only
~~~

The verifier checks file lengths and SHA-256, frozen protocol hashes, experiment manifests and alignment. It recomputes daily losses, bootstrap draws and tables in temporary storage, compares all nine analysis CSVs and rendered table bytes and checks figure formats and counts. Original figure hashes cover stored exports. Rendered graphics can vary across environments. To regenerate derived files in a separate working copy use:

~~~powershell
.venv\Scripts\python.exe -m src.models.phase5_temporal
~~~

## Next research

Phase 6 needs native date × node × target forecasts, observations and masks for all six models, graph node IDs and coordinates, spatial support, dates, physical units, wind conventions, training-only moments and raw fields. Join on geographic IDs and dates, retain fold boundaries and use circular direction errors. Define spatial strata and event thresholds using training data or external physical definitions before evaluating. Report event counts and uncertainty accounting for spatial and temporal dependence. Existing outer data have already been examined.

For Phase 7 prioritize wind direction and calm-wind handling, wave and atmospheric errors, and robustness outside salinity. Examine salinity gains by geography and event intensity. Evaluate multiple seeds, preregistered ablations and a genuinely untouched later period with issue-time provenance. Compare accuracy against compute costs. These are proposals only.
