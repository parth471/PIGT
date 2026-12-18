# Milestone 4 | Extreme-event forecasting analysis

[Detailed report](EXTREME_EVENT_ANALYSIS_REPORT.md) · [Numerical inventory](extreme_analysis_inventory.json) · [Frozen protocol](SPATIAL_EXTREME_PROTOCOL.md)

PIGT achieved 36.77% and 19.96% pooled primary skill for low and high salinity. Its high-SST skill was 2.49% and turned negative at the strict threshold. Shallow strong-current skill was −14.05%. Compound wind skill reached 14.52%, with CSI 0.5114 compared with GRU at 0.5141. F1 had no compound events. F2 contributed 87.7% of exposure and F3 supplied only 13 dates. Calm direction has five dates. All results are descriptive. No storm attribution is available.

## Outputs

- [Event and control scores](extreme_event_model_metrics.csv) include separate support gates, counts, valid weights, MAE, RMSE and skill.
- [Detection](extreme_event_detection_metrics.csv) includes weighted and raw confusion counts. [Paired comparisons](extreme_event_model_comparisons.csv) use positive values for PIGT advantages. CSI is given once on the event row for the full eligible population.
- [Event minus control](event_non_event_comparisons.csv) and [compound diagnostics](compound_event_metrics.csv) preserve missing estimates. The seven additional compound fields are descriptive only.
- [Sensitivity](extreme_threshold_sensitivity.csv) and [regional results](extreme_regional_performance.csv) summarize pooled settings and primary results respectively.
- [Skill](preliminary_extremes/skill_pct_event.png) and [CSI](preliminary_extremes/csi.png) figures summarize the primary domain comparisons.

## Verification and reproduction

Run in the existing CPU environment from the repository root.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
.venv\Scripts\python.exe -m src.models.phase6_extremes
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[456]*.py"
~~~

The module verifies the original 18 experiments and 360 file hashes, historical inventories, aligned observations, all 24 protocol arrays, and the spatial inventory. It independently reclassifies truth and requires exact mask agreement. Four-day and six-day passes produced identical inventory hashes covering four daily NPY files, seven CSVs and two PNGs. The six-day verification and analysis pass took 90.48 seconds with peak working set 578,674,688 bytes, excluding interpreter imports. The four arrays use 135,274,112 bytes in ignored data/phase6/extremes. Tables and figures use 14,761,008 bytes. Forecast files remain memory-mapped and are never duplicated.

CPU discovery ran 128 tests in 24.45 seconds, with 124 passes and four CUDA skips. Seven new tests passed. Existing NumPy ndarray size (expected 16, got 96) and PyTorch nested-tensor warnings recurred. No packages changed. Earlier geographic cross-checks agreed across NetCDF readers. The compatibility warning remains unresolved.

Daily statistics preserve 366 dates with fold offsets 0, 121, 244 and 366. Keep conditional.npy and confusion.npy for subsequent paired resampling. paired_errors.npy and paired_csi.npy contain daily descriptive contrasts. No statistical tests have been performed. Milestone 5 remains pending.
