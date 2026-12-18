# Milestone 3 | Descriptive spatial analysis complete

[Report](SPATIAL_ANALYSIS_REPORT.md) · [Inventory](spatial_analysis_inventory.json) · [Regional metrics](regional_model_metrics.csv) · [Aggregate skill](regional_aggregate_skill.csv) · [Salinity sensitivity](regional_salinity_sensitivity.csv)

Annual cosine-weighted skill was 11.119% for PIGT and 9.209% for STGCN. Excluding salinity gave 8.190% and 9.460%. PIGT lowered salinity MAE over 98.84% and SST MAE over 95.63% of area compared with STGCN. Shallow current skills were negative. STGCN had lower direction, wave and pressure MAE across most of the domain. These results are descriptive.

## Reproduction

Use the existing CPU environment and original Phase 5 and 6 data. Run from the repository root.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
.venv\Scripts\python.exe -m src.models.phase6_spatial
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[456]*.py"
~~~

The generator rechecks the Milestone 1 inventory and both historical reproducibility manifests, 18 experiments with 360 checksums, 24 Milestone 2 arrays and frozen geographic definitions and weights. It reads one model at a time from memory maps with seven-day chunks. One float32 input slab is 2,738,400 bytes. Node statistics use float64. The 51 ignored arrays total 142,038,912 bytes. Six CSVs and nine preliminary PNGs total 2,981,856 bytes. No prediction copies are needed. Keep data/phase6/.gitignore in place.

All 192 equal-node domain rows matched Phase 5 within tolerance. Repeat generation reproduced the original 50 NPY files, six CSVs and nine maps byte for byte. The additional daily_metrics.npy was independently reconstructed exactly from daily.npy. Reprocessing PIGT F1 with eleven-day chunks matched seven-day node and daily results within 1e−10. The inventory covers all 51 arrays. The narratives are separate from generated outputs.

Combined CPU regression discovery ran 121 tests with 117 passing and four CUDA skips. The NumPy ndarray size compatibility warning recurred (expected 16, got 96) alongside the PyTorch nested-tensor warning. Milestone 1 had cross-checked the geographic fields using two NetCDF readers. No dependencies changed. The ABI warning remains unresolved.

Event masks were verified only by digest. No extreme-event performance analysis or inference has begun.
