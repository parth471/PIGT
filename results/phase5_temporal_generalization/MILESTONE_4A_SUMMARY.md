# Milestone 4A complete | Engineering diagnostics only

All five baselines completed in 41.36 seconds of the 900-second runner budget. Only F1, seed 42, eight usable training targets and four inner validation targets were used. No full-fold training, PIGT execution or outer assessment occurred.

The [hardware profile](hardware_profile.json) confirms CPU-only PyTorch despite a physical NVIDIA GPU. The [execution configuration](baseline_execution_config.json) records smoke-only statistics and the full 12,225-node graph. The [results](smoke_test_results.csv) show finite forecasts for every method, successful backward passes for all three neural baselines and exact reload forecasts for all four fitted methods. The largest worker peak was 552.8 MiB for STGCN.

All 66 tests passed. The [integration report](BASELINE_INTEGRATION_REPORT.md) describes reproducibility, dates, units, checkpoint recovery and limitations. The [runtime estimates](training_runtime_estimates.csv) project 5.29 hours for the five baseline families across all folds at the neural epoch cap. Including an unverified historical relative-cost assumption for PIGT gives roughly 13.64 hours for Tier B. Neither estimate is a full-fold measurement.

The next decision is whether to authorize separate full-fold baseline work. Keep batch-four scientific settings distinct from smoke, use streaming all-row Ridge and verify resource limits before longer jobs. CUDA remains untested. Smoke metrics cannot support scientific comparisons.
