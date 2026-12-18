# Phase 5 milestone 4A.2 | PIGT v3 gradient accumulation

**Recommendation.** Use two CUDA microbatches of two per optimizer update on the tested RTX 3050 Ti. This preserves the effective batch of four and the masked objective. It was faster than CPU and stayed inside the observed memory budget. It does not guarantee the same stochastic trajectory or forecasting quality. Keep conventional CPU batch four available for machines without verified CUDA headroom.

## Scope and controls

The isolated runner completed in 26.52 seconds against 300 seconds allowed, excluding interpreter startup. It used the existing .venv_cuda environment, PyTorch 2.13.0+cu130, float32, seed 42, four host threads, deterministic algorithms and the unchanged 27,481-parameter SmokeV3. SmokeData checked Milestone 4A statistics and graph identity. All 12,225 nodes and 97,800 edges were included. Six passes reused only F1 targets November 9–16, 2022 and four inner dates November 13–16, 2023. These are engineering repeats with 12 measured updates. No full fold or outer evaluation was run.

## Objective and scheduling

For each group of up to four windows, count valid node-target pairs separately for each field before backpropagation. Each microbatch contributes its seven sums of squared delta-scaled errors divided by the respective whole-group counts, plus the half squared direction-vector distance divided by the whole-group angular count. Divide the combined sum by eight. Add 0.05 times the negative wave and speed penalty divided by their combined whole-group count. Mask unsupported labels before reduction. A field can be absent in a microbatch. A field absent from the entire optimizer group raises an error, consistent with balanced_loss.

Zero gradients once, backpropagate each contribution immediately, check finiteness, clip the combined norm once to one, and step AdamW once at learning rate 0.0015 and weight decay 0.0001. A short group uses its own valid counts with no padding or dropped examples. F1, F2 and F3 would end with one, two and one windows. The 49th validation date would be evaluated alone. Advance ReduceLROnPlateau once per epoch on the mean inner loss, factor 0.5, patience two, floor 0.00001. The four smoke validation dates all have identical complete support. The timing probe does not perform scientific checkpoint selection or early stopping.

## Numerical verification

Temporal attention runs per node within each example. Spatial reductions operate within each graph. LayerNorm does not use other examples and no BatchNorm is present. Transformer attention, feed-forward layers, spatial fusion, message passing and prediction heads use dropout. A fixed seed does not force identical draws when call shapes and order change.

To isolate summation effects, the comparison used identical initialization, the same first four shuffled windows and the full CUDA graph with evaluation mode but gradients enabled. This disables dropout only for the comparison. Conventional batch four used the original balanced_loss and saved backward activations on CPU to avoid the prior VRAM overrun. This leaves the computation on CUDA and is excluded from timings. The accumulated branch used two independent backward calls. Both then clipped and applied one AdamW update.

| Quantity | Result |
|---|---:|
| Both losses | 1.2528618574 |
| Reference / accumulated pre-clip gradient norm | 1.924847126 / 1.924847007 |
| Gradient maximum absolute difference | 7.451e-8 |
| Gradient relative L2 difference | 1.890e-7 |
| Parameter update maximum absolute difference | 6.407e-7 |
| Parameter update relative L2 difference | 5.361e-6 |

Relative differences divide by the conventional vector norm. Updates compare post-step minus initial weights. The reporting checks use relative tolerances 1e-5 for gradients and 1e-4 for updates. These are engineering checks on one controlled group. Floating-point reduction order and AdamW sensitivity near zero prevent exact equality. Training probes retained normal dropout. Use the same accumulation policy across research runs and record it with the seed and hardware.

## Throughput and memory

[New timing rows](gradient_accumulation_benchmark.csv) include the common numerical comparison and total runtime on every row. The [earlier measurements](device_benchmark.csv) were reused. Times include lazy loading and transformations. Validation times include physical prediction conversion for four dates and exclude metric and loss arithmetic. CUDA synchronization bounds training. Memory is in MiB. VRAM counters are PyTorch allocation and reservation peaks, not physical residency.

| Configuration | Eight-window pass s | Inner s | Peak worker RAM | Allocated | Reserved |
|---|---:|---:|---:|---:|---:|
| CPU batch four | 7.598 | 0.769 | 2,522 | — | — |
| CUDA batch four | 3.293 | 0.228 | 3,360 | 3,773 | 5,102 |
| CUDA batch two, effective two | 1.714 | 0.271 | 1,694 | 1,919 | 2,624 |
| CUDA two by two, first pass | 1.777 | 0.258 | 1,690 | 1,920 | 2,626 |
| CUDA two by two, six-pass mean and overall peaks | 1.208 | 0.239 | 1,713 | 1,920 | 2,626 |

The first-pass training speedup was 4.28 times over CPU and 1.85 times over direct CUDA batch four. The six-pass mean was 151.0 ms/window, with 136.8 ms/window over passes two through six. The earlier single-pass measurements include first-use costs. Comparing them to warm throughput would exaggerate the acceleration.

All six passes peaked at the same 1,920.43 MiB allocated and 2,626 MiB reserved. End-of-pass live allocation was 68.61 MiB throughout. Initial free VRAM was 3,295.7 MiB, leaving about 670 MiB above peak reservation. Worker peak RAM rose from 1,690 to 1,713 MiB. This is a process high-water mark. The short run showed no GPU growth, OOM, unstable loss or nonfinite gradients. Microbatch one was unnecessary. Sustained thermal behavior and other applications can change available memory.

## Recovery

An atomic checkpoint after pass one stored weights, optimizer moments and counters, scheduler, epoch and CPU/CUDA RNG states. Epoch-specific window ordering derives from seed 42 plus the pass index. A fresh instance reproduced all four validation forecasts exactly and replayed pass two with identical losses, gradient norms, final parameters and predictions. Recovery is at completed epoch boundaries. No partial gradients are serialized. Checkpoint and replay work is excluded from the timing rows.

## Tier B projection

[Final budget](final_compute_budget.csv) retains Milestone 4A.1 choices for GRU and STGCN on CUDA, DLinear, Ridge and persistence on CPU. For PIGT use the mean per-window training duration times usable dates plus the mean inner duration scaled to 49 dates, multiplied by 30 epochs. No architecture, optimizer or effective batch was tuned.

| Fold | PIGT train s/epoch | Previous Tier B hours | Revised hours |
|---|---:|---:|---:|
| F1 | 55.72 | 3.80 | 1.29 |
| F2 | 73.99 | 5.01 | 1.69 |
| F3 | 92.56 | 6.23 | 2.10 |
| All | — | 15.04 | 5.08 |

PIGT accounts for 1.93 projected hours across the folds. Substituting its first-pass timing yields 5.96 hours for all models. Using passes two through six gives 4.91 hours. These scenarios are extrapolations, not confidence bounds. Short final batches, early stopping, sustained device speed and memory contention may affect runtime. Checkpoint I/O, startup, outer scoring and export are excluded.

## Reproduction

Run from the repository root with the existing smoke cache. Local checkpoint and diagnostic intermediates are ignored under data/phase5/device_benchmark/accumulation. The benchmark command only repeats the smoke protocol.

```powershell
.venv_cuda/Scripts/python.exe -m src.models.phase5_accumulation
.venv_cuda/Scripts/python.exe -m unittest discover -s tests -p test_phase5_accumulation.py
.venv_cuda/Scripts/python.exe -m unittest discover -s tests -p test_phase5_device_benchmark.py
.venv/Scripts/python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
```

The CPU suite passed 78 tests with one CUDA-only skip. The five accumulation and eight device tests passed under CUDA, including the skipped test. All 79 distinct tests passed. Synthetic regressions cover uneven masks, missing microbatch fields, short groups, gradients, scheduler and checkpoint state. No historical artifacts or dependency requirements were changed.
