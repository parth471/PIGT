# Milestone 4B | Ready for baseline execution approval

**All 15 scientific jobs remain pending.** No full-fold model was fitted or scored. The [status snapshot](experiment_status.csv) contains no performance values. The [execution plan](full_fold_execution_config.json) pins the calendar, support counts, settings and input hashes. See the [standalone protocol](FULL_FOLD_BASELINE_PROTOCOL.md) for exact Windows CMD commands, monitoring, recovery and handoff.

The standalone phase5_baselines.cmd launcher passed preflight with Python 3.10 CPU PyTorch 2.13.0+cpu and CUDA PyTorch 2.13.0+cu130 on the RTX 3050 Ti. It assigns persistence, Ridge and DLinear to CPU and GRU and STGCN to CUDA. All data cache hashes matched. The queue excludes PIGT, ensembles and hybrids.

## Evidence

- CPU discovery ran 88 tests with 86 passes and two CUDA skips. All nine full-fold runner tests and eight device tests passed in the CUDA environment, including the skipped cases. All 88 distinct tests passed across the environments.
- A subprocess deliberately exited with code 73 after committing the first synthetic DLinear epoch. A fresh runner resumed and exactly matched the uninterrupted final weights, AdamW tensors, scheduler state, selected epoch and predictions. The corrupt latest-generation fixture recovered the prior valid checkpoint.
- Temporary synthetic experiments exercised all five families, export ordering, score masks, manifest verification, tamper detection and refusal to overwrite completed results. Additional tests checked GPU GRU and STGCN, Ridge against a direct masked least-squares solve, low disk, stopping, skip behavior, invalid inputs and split isolation.
- A real F1 integration check encoded four training histories and one inner history without fitting. No real outer targets were scored. CUDA forced-termination recovery, sustained throughput and real full-fold results remain unverified.
- All 23 original audit hashes and 92 Phase 4 publication hashes matched. Both environments and local data paths remain ignored.

## Planning

Projected baseline training and inner validation at the neural cap total approximately 3 hours 10 minutes across the three folds, excluding outer scoring, export, startup and checkpoint overhead. F1, F2 and F3 account for about 48, 63 and 78 minutes. Reserve additional time for overhead. The disk guard requires 3.57 GiB for all pending jobs including a 1 GiB reserve. About 9.85 GiB was free during the check.

Run preflight again before execution. The remaining gate is explicit approval to launch. Leave all outer metrics sealed under the retrospective protocol. No forecast quality claims can be made from these checks.
