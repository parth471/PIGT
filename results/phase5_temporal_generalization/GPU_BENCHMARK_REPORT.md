# Milestone 4A.1 | CPU and CUDA smoke benchmarks

**Engineering diagnostics only.** All 12 CPU records were reused. All 12 CUDA trials completed with finite loss, gradients and predictions. Combined runner time was 214.98 seconds of 900, including 103.68 seconds for CUDA. The [timings](device_benchmark.csv) contain measured results. The [budget](revised_compute_budget.csv) contains extrapolations only.

## Environment

The [environment record](cuda_environment.json) distinguishes driver 610.91 (CUDA UMD 13.3) from the PyTorch CUDA 13.0 runtime. Windows Python 3.10.11 uses torch 2.13.0+cpu in .venv and torch 2.13.0+cu130 in .venv_cuda. The GPU is an NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4,096 MiB dedicated memory. CUDA reported approximately 3,200 MiB free after preflight initialization. Availability changes with other applications. The cached wheels remain in data/phase5/device_benchmark/wheelhouse.

CUDA detection, identity matrix multiplication with gradient verification and repeated-index graph reductions passed. Under strict deterministic algorithms the graph probe produced identical values and gradients twice. Each isolated model trial also completed backpropagation. This does not establish bitwise agreement across devices.

## Method

Each trial starts a fresh process with four CPU threads, strict deterministic algorithms, seed 42 and float32. The same F1 smoke-only B statistics and graph are checked against the Milestone 4A execution record. All 12,225 nodes and 97,800 edges are retained. Use the same shuffled eight training dates (November 9–16, 2022) for one epoch and the first four inner dates (November 13–16, 2023) in order. No outer scoring or full-fold fitting occurred. Neural updates use AdamW, learning rate 0.0015, decay 0.0001, gradient norm cap one, balanced delta losses and physics weight 0.05. The standalone v3 adapter uses the historical PIGTv2 constructor with hidden size 32, one transformer layer, active graph and gradients and both inactive skip heads deleted. It has 27,481 parameters. No historical weights were loaded.

Timings include lazy data access, encoding and optimizer updates. Validation includes data access and physical conversion, excluding metric arithmetic. A single short pass includes first-use costs. Batch sizes one and two are diagnostic probes. Only batch four enters the scientific planning estimate. No model or seed decisions use accuracy.

| CPU model | Batch | Train s/window | Epoch s | Four inner dates s | Peak worker MiB |
|---|---:|---:|---:|---:|---:|
| GRU | 1 | 0.2571 | 2.057 | 0.739 | 467.8 |
| GRU | 2 | 0.1229 | 0.983 | 0.236 | 570.4 |
| GRU | 4 | 0.1349 | 1.079 | 0.323 | 764.3 |
| DLinear | 1 | 0.0642 | 0.514 | 0.153 | 419.3 |
| DLinear | 2 | 0.0429 | 0.343 | 0.146 | 443.9 |
| DLinear | 4 | 0.0395 | 0.316 | 0.130 | 516.9 |
| STGCN | 1 | 0.4237 | 3.389 | 0.324 | 572.7 |
| STGCN | 2 | 0.2291 | 1.833 | 0.330 | 721.1 |
| STGCN | 4 | 0.2127 | 1.701 | 0.297 | 1,118.8 |
| PIGT v3 | 1 | 1.0961 | 8.769 | 0.995 | 903.8 |
| PIGT v3 | 2 | 1.1080 | 8.864 | 0.944 | 1,459.4 |
| PIGT v3 | 4 | 0.9497 | 7.598 | 0.769 | 2,521.7 |

All CPU probes passed finite loss, gradient norm and forecast checks. Worker peak RAM includes mapped pages and excludes the supervisor. It cannot establish GPU memory fit. The norm-first transformer emitted a nested tensor optimization warning. Its architecture was retained.


## GPU measurements

All times are seconds. Memory is MiB. Speedup is CPU epoch time divided by matched CUDA epoch time. Values below one favor CPU. RAM is peak Windows worker working set. Allocated and reserved are peak PyTorch CUDA allocator counters, not measurements of physical residency. Synchronization brackets timing.

| Model | Batch | Train/window | Epoch | Inner (4) | RAM | Allocated | Reserved | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | 1 | 0.0926 | 0.7409 | 0.1586 | 1578.9 | 214.7 | 230.0 | 2.78x |
| DLinear | 1 | 0.0655 | 0.5244 | 0.1138 | 1464.8 | 30.9 | 46.0 | 0.98x |
| STGCN | 1 | 0.1087 | 0.8698 | 0.1961 | 1714.2 | 228.0 | 296.0 | 3.90x |
| PIGT v3 | 1 | 0.2016 | 1.6130 | 0.2877 | 1660.7 | 994.2 | 1360.0 | 5.44x |
| GRU | 2 | 0.0779 | 0.6228 | 0.1421 | 1587.3 | 360.6 | 420.0 | 1.58x |
| DLinear | 2 | 0.0569 | 0.4553 | 0.1257 | 1468.8 | 58.4 | 68.0 | 0.75x |
| STGCN | 2 | 0.1045 | 0.8360 | 0.1548 | 1720.8 | 384.0 | 506.0 | 2.19x |
| PIGT v3 | 2 | 0.2143 | 1.7142 | 0.2715 | 1694.2 | 1918.9 | 2624.0 | 5.17x |
| GRU | 4 | 0.0855 | 0.6843 | 0.1821 | 1612.8 | 645.0 | 672.0 | 1.58x |
| DLinear | 4 | 0.0627 | 0.5018 | 0.1313 | 1488.0 | 113.9 | 136.0 | 0.63x |
| STGCN | 4 | 0.1021 | 0.8172 | 0.1400 | 1752.4 | 692.5 | 956.0 | 2.08x |
| PIGT v3 | 4 | 0.4117 | 3.2933 | 0.2280 | 3360.2 | 3772.6 | 5102.0 | 2.31x |

## Tier B planning

At the frozen batch size of four, use CUDA for GRU and STGCN. Use CPU for DLinear because it was faster. PIGT v3 finished on CUDA and was 2.31 times faster in this short run, but allocated 3,773 MiB and reserved 5,102 MiB. Allocation exceeded preflight free memory and reservation exceeded physical capacity. Windows may have used shared memory. No out-of-memory exception occurred and actual spill was not measured. Retain CPU for PIGT v3 under the available-memory rule. Batch two fit during smoke, but changing the scientific batch size is outside this milestone.

For each fold multiply measured training time per window by usable dates and inner time per date by 49. Multiply their sum by the 30-epoch cap. Add Milestone 4A CPU estimates for persistence and all-row Ridge once per fold. The recommended column selects one device per model per fold. Rows outside the memory budget remain visible for diagnosis.

| Fold | Usable training dates | CPU only hours | Recommended hours |
|---|---:|---:|---:|
| F1 | 369 | 4.32 | 3.80 |
| F2 | 490 | 5.69 | 5.01 |
| F3 | 613 | 7.08 | 6.23 |
| Total | 1,472 | 17.10 | 15.04 |

Across three folds the recommended projection is 1.11 h GRU, 0.52 h DLinear, 1.30 h STGCN, 11.89 h PIGT v3 and 0.23 h combined persistence and Ridge. Totals use unrounded values. Serial, resumable sessions appear practical. Early stopping, first-use costs, thermal throttling, partial final batches and available memory can change runtime. Estimates exclude outer scoring, process startup, checkpoints and export. They are neither sustained throughput guarantees nor scientific results.

## Verification and reproduction

The CPU suite discovered 74 tests, with 73 passing and one CUDA-only skip. All eight device tests passed in .venv_cuda, including the live deterministic reduction. The union covers 74 distinct passing tests. The norm-first transformer issued an optimization warning and retained its frozen structure.

From the repository root the GPU runner consumes data/phase5/device_benchmark/cpu.json, checks smoke statistics and graph identity and launches separate processes. The following commands document reproduction in an independently authorized run. No installation is needed.

```powershell
.venv_cuda/Scripts/python.exe -m src.models.phase5_device_benchmark --device cuda
.venv_cuda/Scripts/python.exe -m unittest discover -s tests -p test_phase5_device_benchmark.py
.venv/Scripts/python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
```

No full-fold training, outer scoring or Milestone 4B work was performed.
