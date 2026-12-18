# Milestone 5 | Standalone PIGT v3 ready for approval

**Three pending folds. Zero scientific PIGT runs launched.** The [launcher protocol](PIGT_TEMPORAL_TRAINING_PROTOCOL.md) includes CMD commands, scientific settings, projections, stopping and handoff. See the [execution configuration](pigt_temporal_execution_config.json) and [status snapshot](pigt_experiment_status.csv).

## Verification

- Read-only verification passed for 15 baseline manifests and their 300 final file entries. All five models in each fold agreed on node IDs and both splits' dates, truth and masks. The PIGT completion gate requires the same hashes. Existing baseline status and artifacts were not rewritten.
- CUDA preflight passed with 3,281 MiB available after the graph probe. CPU fallback preflight also passed. Disk checks require 1.51 GiB for all pending jobs including reserve, with 7.96 GiB free.
- The limited CUDA smoke check used one accumulated update on four smoke training windows followed by the four smoke inner dates. No real outer forecasts were generated. Synthetic CPU and CUDA tests stopped after an epoch, recreated the worker state, resumed and matched uninterrupted final parameters, optimizer tensors, scheduler, selected epoch and exported predictions. Tests also covered short masked groups, split guards, wrong-fold checkpoints, tampering and overwrite prevention.
- CPU discovery ran 94 tests with 90 passes and four CUDA skips. CUDA runs passed six PIGT, nine baseline runner and eight device tests, including every skipped case. All 94 distinct tests passed. The transformer optimization warning was expected for the frozen norm-first architecture.
- All 23 original audit and 92 Phase 4 publication checksums matched. No dependency changes or package installations were needed.

## Runtime and remaining work

Allow approximately 116 minutes at the 30-epoch cap using measured PIGT smoke throughput, plus overhead. The baseline queue's recorded worker durations total 68.83 minutes. Extrapolating the faster observed GPU baseline throughput to PIGT gives an optimistic 42-minute scenario. No sustained PIGT timing or scientific score exists yet. Full-fold memory stability and actual runtime remain unverified.

Run preflight again before launch. Explicit authorization remains the gate. Do not inspect outer scores to change later fits. This milestone includes one standalone seed only.

## Regression commands

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
.venv_cuda\Scripts\python.exe -m unittest discover -s tests -p test_phase5_pigt.py
.venv_cuda\Scripts\python.exe -m unittest discover -s tests -p test_phase5_full_fold.py
.venv_cuda\Scripts\python.exe -m unittest discover -s tests -p test_phase5_device_benchmark.py
```
