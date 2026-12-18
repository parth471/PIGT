# Milestone 5A | Post hoc bootstrap resolution sensitivity

**This is a post hoc sensitivity analysis. Milestone 5 remains the preregistered primary analysis.**

The requested fixed 50,000-repetition analysis was completed for all 2,450 hypotheses and the frozen sensitivity settings. It preserved seed 42, paired 7- and 14-day non-circular blocks, fold boundaries, complete daily spatial fields and all six Holm families. Each new draw batch contains at most 1,000 replicates. The resampling and analysis code does not read prediction tensors.

## Main findings

- The 50,000-draw minimum raw p-value is 0.0000200, sufficient to resolve Holm families of 280 and 770 hypotheses when their evidence warrants rejection.
- Among 2,365 supported primary hypotheses, 759 adjusted decisions were resolved in this post hoc analysis. There were 740 PIGT wins and 19 baseline wins. The original 5,000-draw analysis resolved 38 aggregate hypotheses.
- PIGT's eight-target domain advantage over STGCN remains supported at +1.910 pp [0.971, 3.070], Holm p = 0.0028.
- Excluding salinity, PIGT's domain advantage over STGCN remains unresolved at −1.270 pp [−2.323, −0.044], Holm p = 0.6531.
- All 35 regional salinity MAE intervals and all 35 regional SST MAE intervals favor PIGT over STGCN. High-resolution regional MAE family results reject 35 salinity and 34 SST comparisons in PIGT's favor.
- Low- and high-salinity detection against STGCN resolve at Holm p = 0.00014 for each. These findings are post hoc.
- High-resolution results support shallow current weaknesses against Persistence and STGCN across selected frozen comparisons.
- Pressure disadvantages gain some regional and RMSE resolution. Wave and direction weaknesses remain less uniform.
- Compound wind-speed and compound CSI comparisons remain unresolved. Zero-support F1 and sparse F3 are still withheld.

The Holm limitation has moved from bootstrap resolution to the actual evidence. Non-significance still does not establish equivalence.

## Sensitivity

The 14-day domain eight-target result versus STGCN remains positive. The seven-target result remains unresolved. Some regional and conditional conclusions change with block length, so local findings require that qualification.

Broad and strict threshold results preserve the frozen event definitions. They do not replace the primary threshold setting. The confidence intervals are marginal and event support remains governed by the original gates.

## Verification and execution

All recorded Milestone 5 output hashes, source and test hashes, configuration, inputs, count matrices, tables and reports were verified before and after this run. Original milestone files were not rewritten. New inventory records hashes for the high-resolution outputs and configuration.

The bounded analysis took 42.06 seconds for all 10,990 pooled rows, plus the benchmark and verification. Total runtime was 61.10 seconds. Peak recorded working set was 398,430,208 bytes. The benchmark processed 350 contrasts in 1.29 seconds. Count matrices were generated reproducibly in chunks and use about 3.66 MB each.

The complete Phase 4–6 CPU suite ran 142 tests: 138 passed, zero failed and four CUDA-specific tests skipped. The four new sensitivity tests passed. Existing NumPy binary-size and PyTorch nested-tensor warnings recurred; no packages changed.

Files in this directory are separate from the primary outputs. See the [post hoc report](BOOTSTRAP_RESOLUTION_REPORT.md), [comparison table](resolution_comparison.csv) and [reproducibility inventory](reproducibility_inventory.json).

Milestone 6 publication visualization has not started.
