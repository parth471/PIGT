# Phase 4 forecast inputs

Start with [PIGT_daily.zip](PIGT_daily.zip). Extract it outside the checkout. This small archive is in regular Git and includes its own README, checksums and export script.

- `daily_mae/{val,test}/` contains CSV and NumPy arrays of daily spatial MAE for GRU, DLinear, STGCN and PIGT v3 at seeds 7, 21 and 42, plus persistence, Ridge, the v3 ensemble and its Ridge hybrid. CSV files include the target date. Each array has 118 rows and eight targets.
- `phase3_baselines/experiments/<model>/seed_NN/` contains all nine baseline checkpoints with configuration and history in history.json and evaluation metrics. These are copies of the original best.pt files. The original paths remain ignored.
- `metadata/` contains split dates, node indices and coordinates, target order, units, dataset metadata and blending weights. Forecast dates were derived from the dataset calendar and split lengths after checking window alignment.
- `verification.csv` compares all 256 mean errors with the saved metrics at c30feb9. The largest absolute difference was below 0.000002. Baseline forecasts were regenerated from saved weights. Loading the saved scaler emitted a scikit-learn 1.7.2 to 1.9.1 version warning.

## Full PIGT v3 predictions

From the repository root, run `git lfs pull --include="results/phase4_handoff/predictions/**"` after updating tpaul.

Each of [validation](predictions/val/) and [historical test](predictions/test/) contains v3-7.npy, v3-21.npy, v3-42.npy, v3-ensemble.npy and v3-ensemble-hybrid.npy. These arrays use physical units in [118 target dates, 12204 nodes, 8 targets] order. Map indices with the extracted metadata. Use wrapped wind-direction errors. The ensemble averages directions as unit vectors. The hybrid uses validation-selected Ridge weights.

For the optional rebuild described in the archive, use these two prediction folders as the node archive sources. The CSVs alone suffice for paired daily comparisons.
