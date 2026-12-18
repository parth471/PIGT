# Phase 6 Spatial and Extreme-Event Reliability: Final Report

## Executive summary

Phase 6 evaluated spatial and extreme-event reliability of six frozen Configuration B forecasters across three expanding-window folds covering every day of 2024 exactly once, 12,225 retained ocean nodes and eight targets. It reused the seed-42 Phase 5 predictions; it did not train or tune models. Geographic and event analyses are descriptive unless a result is explicitly identified as the preregistered 5,000-repetition inference or the separate post hoc 50,000-repetition sensitivity analysis.

Cosine-latitude-weighted domain aggregate persistence-relative skill was 11.12% for standalone PIGT v3 and 9.21% for STGCN. Excluding salinity, the scores were 8.19% and 9.46%, respectively. PIGT's node-level MAE was lower than STGCN over 98.84% of retained area for salinity and 95.63% for SST. These gains do not imply universal superiority: wind direction, atmospheric and wave conditions, shallow-water currents and event populations show materially different behavior.

The preregistered bootstrap covered 2,450 hypotheses. Its 5,000-replicate p-value floor could not resolve Holm rejection in families of 280 or 770 hypotheses. Thirty-eight adjusted rejections occurred in the 70-member aggregate-skill family; 85 hypotheses were withheld by the frozen support gates. A separate, post hoc 50,000-replicate analysis resolved 759 adjusted decisions (740 favoring PIGT, 19 favoring a baseline). It supplements, and does not replace, the primary analysis.

## Research objectives

The study tested whether Phase 5 forecast quality generalizes across physical geography and distributional extremes, whether spatially broad improvements survive salinity exclusion, and which targets or regimes remain unreliable. It also checked the statistical resolution and computational requirements for these analyses. The frozen forecasts, thresholds, regions, endpoints, support gates and hypothesis families were not changed in response to results.

## Dataset and geographic coverage

The retained domain is a 10?20?N by 80?90?E, 121 ? 121 grid with nominal 1/12? spacing. The model graph retains 12,225 ocean nodes from 12,402 wet cells; 177 wet cells are excluded from graph support and remain distinct from 2,239 non-water/missing cells. Depth spans approximately 7.93?3,992.48 m. No validated shoreline-distance geometry is available. Predictions, observations, validity masks, dates and node order align across all six models within each fold.

Outer target dates are F1: 1 Jan?30 Apr (121 days), F2: 1 May?31 Aug (123 days) and F3: 1 Sep?31 Dec (122 days). The folds cover all 366 days of leap-year 2024 exactly once. Training histories expand and overlap: the usable training target period ends 12 Nov 2023 for F1, 12 Mar 2024 for F2 and 13 Jul 2024 for F3. F3's final training feature date is 12 Jul and its final training target date is 13 Jul 2024.

Targets are SST (?C), salinity (10??), east and north currents (m/s), significant wave height (m), wind speed (m/s), wind direction (degrees) and pressure (hPa). The six models are Persistence, Ridge, GRU, DLinear, STGCN and standalone PIGT v3. Configuration B preprocessing, fold-specific training-only scaling and seed 42 were frozen in Phase 5.

## Temporal leakage audit and training methodology

The Phase 5 historical audit found no confirmed direct use of future targets in the forecast path, while identifying two-sided interpolation, delayed/revised products and prior test inspection as limitations of historical evidence. This is therefore retrospective valid-time evaluation. For a target on day *t*, the input history is days *t?7* through *t?1*. No outer score informed checkpoint or hyperparameter selection. Fold-specific scalers and target/change statistics use observed training support only; feature fitting stops one day before the final training target. Imputed inputs are never treated as observed labels.

Configuration B aligns six source products. Wind speed averages magnitudes of four interpolated component pairs; direction uses a daily vector mean and masks calm cases. Input gaps allow at most seven days of carry from actual observations, followed by same-day spatial means where available; angular means use circular coordinates. These choices differ from historical Phase 4 wind preprocessing and spatial coverage, so Phase 4/5 changes cannot be assigned solely to temporal generalization.

All 18 experiments (six models ? three folds) use seed 42 and frozen plans. Persistence repeats the latest input; Ridge uses chronological float64 normal equations (98 predictors, unit L2 and unpenalized intercept); GRU, DLinear, STGCN and standalone PIGT v3 use their frozen architectures. Neural training used float32 AdamW (learning rate 0.0015, weight decay 0.0001), gradient clipping, plateau scheduling, up to 30 epochs and patience six. Lowest inner-validation loss selected the earliest tied checkpoint. PIGT used GPU gradient accumulation of two microbatches of two to form effective batch four; valid counts were accumulated across groups before optimizer steps. The masked objective balances seven change-scaled linear fields and circular direction, with a 0.05 negative wave-height and wind-speed penalty. Physical-unit errors were computed after decoding.

## Frozen geographic regions and weighting

Seven geography-only regions were used: entire retained domain; shallow water (depth ?200 m); deeper water (>200 m); south (<15?N); north (?15?N); west (<85?E); and east (?85?E). Shallow/deeper is a bathymetric division and is not called coastal/offshore. Cosine(latitude) area weights are primary; equal-node weighting is a sensitivity analysis. Regional definitions were fixed before evaluation-error comparisons.

## Training-only extreme-event definitions

Fold- and node-specific quantiles use only valid, non-imputed training target observations. The primary cutoffs are the 95th/5th percentiles; broad and strict sensitivities use 90th/10th and 97.5th/2.5th. Thresholds are applied unchanged to outer observations and predictions. Quantiles use the frozen linear interpolation rule, strict inequalities, explicit tie/constant-distribution behavior, and the frozen calm-wind and missingness rules. Compound extremes require simultaneous high wind, high waves and low pressure. These are relative distributional definitions: they do not independently verify cyclones or marine heatwaves.

## Spatial forecasting performance

**Descriptive spatial result.** The pooled cosine-weighted eight-target domain score is 11.118975% for PIGT and 9.209345% for STGCN (difference 1.909630 percentage points). In the seven-target aggregate that excludes salinity, PIGT scores 8.189893% and STGCN 9.460261%. Equal-node sensitivity gives 11.103794% versus 9.200831% for all targets and 8.171267% versus 9.446255% without salinity.

PIGT's MAE was lower than STGCN over 98.844817% of retained area for salinity and 95.632589% for SST. Those are area fractions of dependent grid cells, not independent trials. SST and salinity are the clearest spatial strengths. Wind direction remains difficult, particularly under calm/low-speed conditions. Current skill varies geographically; shallow-water current forecasting is a preregistered weakness to address. Wave and pressure errors also remain important. No favorable region was selected after seeing performance.

The pooled regional aggregate scores below are persistence-relative percentages, calculated from the saved sufficient statistics. The first pair is the eight-target score; the second pair excludes salinity. Fold values are descriptive because expanding training histories overlap.

|Region|PIGT, 8 targets|STGCN, 8 targets|PIGT, 7 targets|STGCN, 7 targets|
|---|---:|---:|---:|---:|
|Domain|11.12|9.21|8.19|9.46|
|Shallow|3.87|3.61|2.50|3.76|
|Deeper|11.39|9.40|8.38|9.64|
|South|12.06|9.60|9.33|10.17|
|North|9.43|8.05|6.21|7.93|
|West|10.77|7.60|7.88|7.83|
|East|11.32|10.27|8.36|10.52|

Domain fold scores were: F1 10.19% PIGT / 7.58% STGCN (7.57% / 7.78% without salinity); F2 10.23% / 8.04% (8.06% / 9.09%); F3 12.24% / 10.94% (8.83% / 10.89%). These fold summaries do not constitute independent training replications.

**Regional inference.** The 5,000-repetition, seven-day primary bootstrap compared all five PIGT/baseline pairs over all seven frozen regions and eight targets. Marginal intervals and Holm decisions are in `regional_bootstrap_intervals.csv` and `regional_significance.csv`; geographic seven-target and eight-target aggregate inference is in `aggregate_skill_significance.csv`. The original analysis found 38 adjusted aggregate-skill rejections, all favoring PIGT; no regional MAE/RMSE rejection was possible at the frozen bootstrap resolution. The seven-target aggregate does not establish PIGT superiority, and the full-target advantage depends on salinity.

## Salinity exclusion sensitivity

Salinity accounts for a substantial part of the aggregate advantage. Removing it changes the domain PIGT?STGCN estimate from +1.91 to ?1.27 percentage points. In the preregistered domain aggregate family, PIGT's eight-target advantage over STGCN had a marginal 95% interval of [0.957, 3.077] pp and Holm p=0.0216. Excluding salinity gave ?1.270 pp [?2.358, ?0.032], Holm p=0.7013. Only the comparison with Persistence remained statistically supported after salinity exclusion. Thus the result is not evidence of general seven-target superiority.

## Extreme-event forecasting and detection

PIGT was strongest in the two salinity tails: pooled event-conditioned MAE was 0.2038 (skill 36.77%) for low salinity and 0.0864 (skill 19.96%) for high salinity. Its pooled high-SST MAE was 0.1143?C (2.49% skill), weaker than its all-day SST result; event-conditioned high-SST comparisons did not establish a reliable PIGT improvement. During high waves, PIGT SWH MAE was 0.3371 m (8.07% skill), while the GRU had the lowest high-wave error in the descriptive model comparison. Strong-wind, current and atmospheric-event results are heterogeneous. Full fold/region/model details and threshold sensitivities are in the event tables.

For pooled domain detection, PIGT CSI was 0.8553 for low salinity and 0.6991 for high salinity, the highest of the six models for both tails. PIGT compound-event CSI was 0.5114; GRU was higher at 0.5141. Preregistered detection and event-conditioned bootstrap conclusions are in the statistical tables. Detection precision/recall/F1/CSI are undefined where their denominators are zero; they are not replaced by zero.

## Compound-event analysis

The primary compound mask contains 139,651 node-days across 52 dates. F1 has no compound exposure; F2 has 122,502 node-days over 39 dates; F3 has 17,149 node-days over 13 dates and is too sparse for standalone confirmatory inference. During pooled compound exposure, PIGT's wind-speed MAE was 1.2368 m/s and its CSI was 0.5114. Although these point estimates are descriptively competitive, the preregistered compound wind-speed and detection comparisons remain unresolved after correction. Compound exposure does not establish cyclone attribution, and adjacent dates or locations are dependent.

## Preregistered statistical reliability

The frozen design used paired non-circular moving-block resampling, complete daily spatial fields, fold boundaries, seed 42, 5,000 repetitions, seven-day primary blocks and fourteen-day sensitivity blocks, with 95% intervals and Holm correction within six fixed families: regional MAE (280), regional RMSE (280), aggregate skill (70), conditional MAE (770), conditional RMSE (770) and detection CSI (280). Total primary hypotheses: 2,450. Eighty-five were withheld under preregistered event support gates; each remained in its family with conservative p=1.

With 5,000 draws, the smallest plus-one p-value is 1/5,001 = 0.00019996. This exceeds the first Holm cutoff for 280-member (0.00017857) and 770-member (0.00006494) families. Therefore none of those families could reject under the original Monte Carlo resolution, even with zero exceedances. The 70-member aggregate family could resolve tests and produced 38 adjusted rejections. This is a resolution limitation, not evidence of equivalence for unresolved comparisons.

## Post hoc higher-resolution bootstrap sensitivity

The separately labeled post hoc sensitivity used 50,000 draws, retaining seed, paired resampling, folds, full fields, endpoints, thresholds, weights, support gates and all 2,450 hypotheses. It produced 759 adjusted rejections: 740 favoring PIGT and 19 favoring baselines; 85 hypotheses remained withheld. The effect point estimates were unchanged. Confidence-interval classes changed for 13 supported primary rows. Under the 14-day sensitivity, there were 731 PIGT and 19 baseline rejections (85 withheld). These findings show greater Monte Carlo resolution but are post hoc and are not preregistered confirmatory claims. Compound-event forecasting and detection superiority remain unresolved. Seven-day, fourteen-day, equal-node, broad-threshold and strict-threshold outcomes are kept separate in the post hoc tables.

## Computational efficiency

Phase 5 PIGT's recorded training plus inner-validation time was 7,737.45 s (about 128.96 minutes) across folds. Best checkpoint epochs were F1/F2/F3 = 27/25/24; all three runs completed 30 epochs. F3 was interrupted after epoch 27 and resumed. The last session's recorded 846.13 s omits its first session, so an exact all-session wall-clock total is unavailable. The 30 completed F3 epoch records sum to 3,701.86 s; the resumed-session runtime alone omits the first session. No downtime or unrecorded setup is inferred. GPU reports peak allocated 1,919.72 MiB and reserved 2,630 MiB. These measured windows include inner validation and some I/O/setup; they are not isolated inference benchmarks or projected runtimes. Neural methods use CUDA, while Ridge/DLinear/Persistence use CPU; hardware differences constrain efficiency comparisons. See Phase 5 `computational_efficiency.csv` for model-wide records.

Phase 6 used memory-mapped arrays and bounded chunks. The audit budget estimated 12.21 s for the spatial projection and 29.18 s for event projection under the stated warm-scan assumptions; these are planning estimates, not measured full analysis runtime.

## Scientific limitations

- Single-seed Tier B evaluation (seed 42); no multi-seed training uncertainty.
- No ensemble or hybrid evaluation.
- Expanding-window training periods overlap; folds are not independent training experiments.
- Forecasts are retrospective; there is no untouched post-2024 temporal holdout and no operational input-availability test.
- Space-time grid cells and neighboring event days are dependent; no independent-node or independent-episode assumption is made.
- Extreme-event support is sparse in some folds/regimes, including calm-wind direction and F1/F3 compound exposure; sparse inference is withheld or descriptive.
- Aggregate superiority depends on salinity; salinity-excluded comparisons do not support universal PIGT superiority.
- Validated shoreline geometry and distance-to-coast measures are unavailable; shallow water is not a coastal proxy.
- There is no independent cyclone or marine-heatwave attribution.
- Configuration B preprocessing and spatial coverage differ from historical Phase 4; cross-phase changes cannot be attributed solely to temporal generalization.
- The existing NumPy binary-size compatibility warning appears during Phase 6 audit imports; a PyTorch nested-tensor warning appears in CPU regression tests. Packages were not changed.
- The 50,000-repetition results are explicitly post hoc.

## Reproducibility

From Windows PowerShell at the repository root:

```powershell
.venv\Scripts\python.exe -m src.models.phase6_final_verify
.venv\Scripts\python.exe -m src.models.phase6_visualize
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase*.py" -v
```

The first command is read-only and verifies the Phase 5 parent, 18 experiment manifests/360 checksums, Phase 4/5 inventories, historical audit hashes, Phase 6 inventories, both bootstrap inventories, and all publication figure/table hashes. The second regenerates only descriptive figures and tables from saved numerical products; it does not train models or rerun bootstrap inference. CPU execution is sufficient; CUDA is not required. Use the existing `.venv` package set (Python 3.10.11; NumPy 2.2.6, pandas 2.3.3, Matplotlib 3.10.9, SciPy 1.15.3, xarray 2025.6.1, PyTorch 2.13.0+cpu, Pillow 12.3.0 and psutil 7.2.2). No installation is necessary when those environments are already present.

Large required inputs, sizes and SHA-256 digests are listed in `external_artifact_inventory.csv` and `reproducibility_manifest.json`. See `HANDOFF.md` for transfer and Phase 7 setup.

## Final conclusions

PIGT shows strong spatially broad salinity and SST MAE improvements and a positive eight-target pooled domain aggregate relative to STGCN. The aggregate advantage is salinity-dependent; wind direction, atmospheric/wave conditions, shallow currents and event reliability remain meaningful limitations. The original bootstrap supports 38 aggregate decisions but cannot resolve the larger confirmatory families at 5,000 repetitions. Higher-resolution sensitivity resolves more comparisons but remains post hoc. These findings support targeted follow-up, not universal superiority.

## Phase 7 research priorities

1. Improve atmospheric pressure forecasting and quantify its event-conditioned reliability.
2. Improve circular wind-direction prediction with explicit calm/strong-wind regimes.
3. Improve significant wave-height forecasts, especially during high-wave events.
4. Diagnose shallow-water current errors and strong-current performance separately.
5. Test extreme-SST robustness using longer training climatologies and independent event definitions.
6. Improve compound-event detection and temporal reliability with adequate active-date support.
7. Require improvements that persist after excluding salinity while preserving current salinity and SST strengths.
8. Add multi-seed training, non-overlapping or later evaluation periods, and an untouched post-2024 holdout.
9. Improve throughput and record complete resumed-session wall-clock time, peak memory and isolated inference cost.

No Phase 7 model or training changes are included here.

