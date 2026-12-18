# Phase 6 | Milestone 5 complete

[Statistical reliability report](STATISTICAL_RELIABILITY_REPORT.md) · [Preregistered protocol](SPATIAL_EXTREME_PROTOCOL.md) · [Inventory](statistical_analysis_inventory.json)

PIGT v3's pooled eight-field skill exceeded STGCN by 1.910 pp [0.957, 3.077], Holm p = 0.0216. Without salinity the difference was −1.270 pp [−2.358, −0.032], Holm p = 0.7013. All 38 adjusted rejections were in the aggregate family. Five families could never reject under 5,000 plus-one draws because 1/5,001 exceeds the first Holm cutoff for 280 or 770 tests. Interpret marginal intervals separately. No thresholds or test families were changed.

## Files

- [Regional intervals](regional_bootstrap_intervals.csv) and [regional primary tests](regional_significance.csv).
- [Aggregate results](aggregate_skill_significance.csv), including descriptive folds.
- [Conditional intervals](extreme_bootstrap_intervals.csv) and [conditional primary tests](extreme_significance.csv).
- [Detection results](detection_significance.csv), including descriptive folds.
- [Support](statistical_support_summary.csv) and [secondary sensitivity](statistical_sensitivity.csv).

Select scope pooled and setting primary for confirmatory rows. The four significance files together contain 2,450 such rows. Interval exports repeat primary point estimates and add descriptive fold intervals. Positive effect favors PIGT. The decision field is PIGT or baseline for adjusted rejections, unresolved for no rejection and withheld for inadequate support. Secondary decisions are for robustness comparisons only. The 85 withheld primary rows retain family_p = 1. All 2,365 eligible rows have 5,000 valid draws.

## Reproduction

Use the existing CPU environment from repository root.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.venv\Scripts\python.exe -m src.models.phase6_reliability
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[456]*.py"
~~~

A one-region benchmark used 350 contrasts and 5,000 draws in 0.18 s after verification, with 227 MB peak process working set. Scaling by 18,340 primary, fold and sensitivity rows gives a rough 9.5 s compute estimate before input checks. A 0.5 GiB process allowance accommodates the measured matrices and bounded batches. The first full run used 8.68 s for analysis and tables, 24.70 s including verification and benchmark, and a 310.5 MB peak. The repeat used 8.12 s, 24.19 s and 312.3 MB respectively. Timings exclude imports and final inventory writing. The single-thread limit applies to numerical thread pools. Runs batch one region and outcome group at a time.

Two reusable 5,000 × 366 uint8 date-count matrices in ignored data/phase6/reliability use 3,660,256 bytes. The eight CSVs use 5,637,000 bytes. No replicate forecast arrays are retained. SHA-256 verification streams experiment bytes. Inference uses daily sufficient statistics exclusively. Frozen masks supply the observed support checks.

Both runs verified Phase 5 identities and 360 exports, the historical inventories and Milestone 1–4 inputs. Direct reconstruction matched 33,264 original table rows. Dates, six families, validity filters, nonlinear metrics, circular residuals, centered p-values and Holm behavior have regression coverage. The regenerated inventory was byte-identical and all recorded CSVs and matrix hashes were checked. CPU discovery ran 137 tests in 30.59 seconds with 133 passing, zero failures and four CUDA skips. All nine new tests passed. Existing NumPy ndarray size and PyTorch nested tensor warnings recurred without dependency changes.

Milestone 6 visualization remains pending. No Git publication actions were taken.
