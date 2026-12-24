# F1 direct T+7 GPU pilot · 24 December 2026

The authorized command was `.venv_cuda\Scripts\python.exe -B -m src.models.phase8_direct pilot --approved`. Exit 0, 66.316 s including startup and saving. Each model ran one complete epoch, 91 AdamW steps and one full inner pass. No outer forecasts or queue training. The process used scoped instrumentation via PYTHONPATH containing pilot/telemetry and the repository root with PIGT_PILOT_TIMING=1. The hooks synchronize CUDA around existing passes and sample nvidia-smi about once per second. No source or model changes. See timing.jsonl, gpu.csv, wall_seconds.txt and verification.json.

Preflight confirmed CUDA, 3.456 GB GPU free, 3.867 GB disk free, 0% GPU activity and no competing Python or torch process. RTX 3050 Ti Laptop GPU, 4 GiB nominal, driver 610.91. Configuration B, seed 42, matched F1 T+7, effective batch four, PIGT microbatch two, warm starts from same-fold T+1. Original data constructor verified cache and protocol digests. Issue and valid-date arrays matched origins.csv.

| Split | Origins | Issue dates | T+7 dates |
|---|---:|---|---|
| Train |363|2022-11-08 to 2023-11-05|2022-11-15 to 2023-11-12|
| Inner |43|2023-11-12 to 2023-12-24|2023-11-19 to 2023-12-31|
| Outer, calendar only |115|2023-12-31 to 2024-04-23|2024-01-07 to 2024-04-30|

| Measurement | STGCN | PIGT v3 |
|---|---:|---:|
| Train seconds |12.238|43.786|
| Validation seconds |0.922|2.073|
| Train seconds per 12,225-site origin |0.03371|0.12062|
| Validation seconds per origin |0.02144|0.04820|
| Training loss |4.121646|3.940467|
| Validation loss |3.982541|3.740162|
| Peak allocated / reserved GB |0.726 / 1.002|2.014 / 2.751|
| Training GPU mean / peak |37.1% / 52%|86.6% / 100%|
| Training GPU samples / peak °C |11 / 64|41 / 77|
| Best / recovery bytes |51,683 / 216,677|133,467 / 567,649|

Validation GPU means were 47% and 59% from just one and two readings respectively. Loss is the existing balanced training objective. PIGT maximum pre-clip gradient norm reached 19.75 with norm clipping at 1. STGCN did not log a maximum. Both workers enforce finite losses and finite gradient norms. The checkpoint scan initially flagged the ReduceLROnPlateau mode_worse positive infinity sentinel. Both schedulers use minimization. The checker asserts this specific sentinel and scans the remaining state, including optimizer moments and model weights. No other nonfinite state, loss or decoded output was observed.

## Raw validation and recovery

Each model produced 525,675 validation node-days. No physical clipping was applied. Negative current components are valid. All wind angles were in range. See verification.json for every field range.

| Model | Negative SWH | Minimum m | Negative wind | Minimum m/s |
|---|---:|---:|---:|---:|
| STGCN |1,218 over 4 days (0.232%)|−1.043|1,159 over 5 days (0.220%)|−2.519|
| PIGT |6 over 4 days (0.0011%)|−0.186|0|0.753|

Numerical execution passed this short check. Physical validity is unresolved. Do not compare rates with F3 recursive outer results on different dates. Recheck raw ranges and counts at the selected epochs on each fold. No convergence or superiority conclusion follows from one epoch.

Run `.venv_cuda\Scripts\python.exe -B -m results.phase8_multiday_forecasting.pilot.check_pilot` in a separate copy to regenerate verification.json. The checker used a fresh process to load the hashed resume generation, validate identity, restore optimizer tensors, scheduler and RNG states, reproduce random sequences and validate the stored loss exactly. Best and recovery predictions matched exactly across all validation cells. Eight Phase 8 tests passed including simulated latest-generation corruption and signature rejection. Multi-epoch continuation after an actual interruption remains untested. Pilot and production training signatures are separate. Do not transplant pilot checkpoints into train/.

## Remaining 18 fits

Assume cost per training origin stays constant across leads and folds. Each epoch takes training seconds per sample × 363/484/607 plus the same 43-date validation time. F1/F2/F3 epoch estimates in seconds are 13.16/17.24/21.39 for STGCN and 45.86/60.45/75.29 for PIGT. The plateau scheduler lowers LR, and six epochs without a new minimum stop the job. Seven epochs is the earliest stop. A single epoch cannot predict the selected epoch.

| Average epochs per fit | STGCN hours, 9 fits | PIGT hours, 9 fits | Combined hours |
|---|---:|---:|---:|
|7|0.30|1.06|1.36|
|15|0.65|2.27|2.92|
|20|0.86|3.03|3.89|
|25|1.08|3.78|4.86|
|30 cap|1.29|4.54|5.83|

Allow about 4.6–5.8 hours for a 20–25 epoch scenario with 15% overhead and ten minutes for export and checks. Reserve 7.5 hours at the epoch cap with 25% slowdown and ten minutes for export. Neither estimate bounds interruptions or severe thermal throttling. The T+7 six-fit stage alone takes 1.30–1.62 hours of epoch time at 20–25 epochs.

Recommended sequence after separate approval is T+7 across F1–F3, then T+3 and T+5, one GPU worker, same data and criteria. Monitor checkpoint history and invalid predictions before extending. The existing train command runs all 18, with no single-lead switch. Use PAUSE for an epoch-boundary review or arrange a lead-specific guard before authorizing only six fits. No automatic launch. Avoid parallel GPU jobs given combined reserved memory and system overhead. Retain T+1 forecasts. The next full-queue command after explicit approval is `.venv_cuda\Scripts\python.exe -B -m src.models.phase8_direct train --approved`.

Two direct neural exports require 1,089,100,800 float32 payload bytes. Best plus two alternating resume files for 18 fits cost about 15.8 MB at measured sizes. Allow 1 MB for checkpoint replacement, 184 MB conservative headroom for an in-progress forecast, plus logs, tables, figures and filesystem overhead. Reserve 1.5 GB additional, maintain the 2.5 GB preflight floor and recheck free space. About 3.86 GB remained after verification. Laptop free space, thermals and background activity may vary.
