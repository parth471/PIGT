# Phase 6 | Statistical reliability of spatial and extreme-event forecasts

**Primary result.** PIGT v3 improved the pooled eight-target score over STGCN by 1.910 percentage points (pp), with a marginal 95% interval of [0.957, 3.077] and Holm p = 0.0216. Removing salinity changed the estimate to −1.270 pp [−2.358, −0.032], Holm p = 0.7013. The seven-target comparison establishes neither model's superiority. Across all five domain-wide references, only the gain over Persistence survived salinity removal and correction.

## The resolution of the frozen test matters

With B valid replicates, the two-sided centered test has minimum possible raw p = 1/(B+1). At B = 5,000 that is 0.00019996. Holm's first cutoff is 0.05 divided by family size. In the 280-test families this is 0.00017857. In the 770-test families it is 0.00006494. **No test in either family size could pass the first Holm step**, even with zero exceedances. Fewer valid draws can only raise the minimum. The 70-member aggregate family can resolve differences at this level. All six preregistered families were preserved.

This limits the inference possible for physical errors and CSI. Confidence intervals below are marginal and unadjusted. An interval excluding zero can coexist with an unresolved adjusted result. Unresolved comparisons do not establish equivalence. No additional resampling or post hoc splitting was used.

|Primary family|Planned|Withheld|Evaluable|Holm rejections|Minimum adjusted p|
|---|---:|---:|---:|---:|---:|
|Regional MAE|280|0|280|0|0.055989|
|Regional RMSE|280|0|280|0|0.055989|
|Aggregate skill|70|0|70|38|0.013997|
|Conditional MAE|770|40|730|0|0.153969|
|Conditional RMSE|770|40|730|0|0.153969|
|Detection CSI|280|5|275|0|0.055989|
|Total|2450|85|2365|38|—|

All 38 adjusted rejections favored PIGT. Thirty were eight-target and eight were seven-target comparisons. Correction is within family only. The seven geographic summaries overlap.

## Domain-wide pooled skill differences

Effects and marginal 95% intervals are in pp. Positive effects favor PIGT. The same 70-test family covers both target sets.

|Reference|All eight [95% CI]|Raw p|Holm p|Excluding salinity [95% CI]|Raw p|Holm p|
|---|---:|---:|---:|---:|---:|---:|
|Persistence|11.119 [9.082, 13.081]|0.00020|0.0140|8.190 [5.814, 10.440]|0.00020|0.0140|
|Ridge|3.640 [2.343, 5.163]|0.00020|0.0140|0.864 [−0.575, 2.470]|0.26595|1.0000|
|GRU|3.138 [2.147, 4.358]|0.00020|0.0140|−0.164 [−1.270, 1.127]|0.77924|1.0000|
|DLinear|4.834 [3.106, 6.651]|0.00020|0.0140|2.322 [0.332, 4.326]|0.02200|0.5149|
|STGCN|1.910 [0.957, 3.077]|0.00060|0.0216|−1.270 [−2.358, −0.032]|0.03339|0.7013|

### Regional comparison with STGCN

|Region|Eight targets [95% CI]|Holm p|Seven targets [95% CI]|Holm p|
|---|---:|---:|---:|---:|
|Shallow|0.262 [−0.801, 1.239]|1.0000|−1.257 [−2.388, −0.308]|0.5149|
|Deeper|1.996 [1.020, 3.195]|0.0216|−1.261 [−2.367, 0.002]|0.7638|
|South|2.462 [1.626, 3.581]|0.0140|−0.845 [−1.768, 0.357]|1.0000|
|North|1.377 [0.015, 2.850]|1.0000|−1.725 [−3.269, −0.165]|0.6335|
|West|3.171 [2.271, 4.207]|0.0140|0.045 [−1.015, 1.194]|1.0000|
|East|1.056 [−0.113, 2.453]|1.0000|−2.155 [−3.411, −0.720]|0.0580|

The full-target comparison favors PIGT after correction in the domain, deeper water, south and west. None of the seven-target comparisons against STGCN passed. Seven-field gains cleared correction against Persistence everywhere except shallow water, against Ridge in shallow water and against DLinear in the west. The eastern negative estimate versus STGCN remains unresolved.

**Fold context only.** Eight-target domain differences versus STGCN narrowed from 2.611 [1.259, 4.522] in F1 to 2.190 [0.526, 3.987] in F2 and 1.307 [−0.721, 3.461] in F3. Without salinity the estimates were −0.207, −1.029 and −2.065 pp, with all three intervals including zero. Training periods overlap. Fold estimates cannot establish independent training replication.

## Regional and conditional error evidence

Effects subtract PIGT error from reference error. Salinity units are 10⁻³. Direction uses the frozen shortest-arc sufficient statistics. The following comparisons use STGCN unless otherwise marked.

|Quantity|MAE difference [95% CI]|Holm p|RMSE difference [95% CI]|Holm p|
|---|---:|---:|---:|---:|
|SST (°C)|0.00887 [0.00624, 0.01119]|0.0560|0.01469 [0.01043, 0.01831]|0.0560|
|Salinity|0.03695 [0.03389, 0.04166]|0.0560|0.07164 [0.06173, 0.08571]|0.0560|
|Wave height (m)|−0.00684 [−0.01178, −0.00146]|1|−0.01082 [−0.01826, −0.00297]|0.8260|
|Wind speed (m/s)|−0.01658 [−0.03502, 0.00518]|1|−0.03501 [−0.06739, −0.00378]|1|
|Direction (°)|−0.625 [−1.199, −0.237]|1|−1.339 [−2.627, −0.464]|1|
|Pressure (hPa)|−0.03168 [−0.05872, −0.00230]|1|−0.04250 [−0.07684, −0.00873]|1|
|Shallow east current vs Persistence (m/s)|−0.00166 [−0.00248, −0.00075]|0.0560|0.00023 [−0.00139, 0.00196]|1|
|Shallow north current vs Persistence (m/s)|−0.00238 [−0.00346, −0.00155]|0.0560|−0.00154 [−0.00310, −0.00008]|1|

All 35 regional MAE contrasts for salinity and all 35 for SST had positive marginal intervals. In high-SST conditions all 35 event MAE intervals included zero. Domain high-SST advantage over Persistence was 0.00292 °C [−0.00490, 0.01368], Holm p = 1. The comparison with Ridge was −0.00362 °C [−0.01227, 0.00747], Holm p = 1.

### Domain event MAE and detection versus STGCN

CSI is PIGT minus reference. Conditional error uses observed event days. Detection includes eligible positives and negatives.

|Event|MAE advantage [95% CI]|Holm p|CSI advantage [95% CI]|Holm p|
|---|---:|---:|---:|---:|
|High SST|0.00183 [−0.00976, 0.01274]|1|0.00050 [−0.01473, 0.01669]|1|
|Low salinity|0.08821 [0.06873, 0.11302]|0.1540|0.04696 [0.04114, 0.05318]|0.0560|
|High salinity|0.03771 [0.03281, 0.04408]|0.1540|0.10294 [0.08834, 0.11942]|0.0560|
|Strong current (m/s)|0.00029 [−0.00159, 0.00263]|1|−0.00394 [−0.01091, 0.00271]|1|
|High waves (m)|−0.00133 [−0.01844, 0.01621]|1|0.00130 [−0.01896, 0.01681]|1|
|Strong wind (m/s)|0.02011 [−0.08052, 0.12391]|1|−0.00184 [−0.02588, 0.03226]|1|
|Low pressure (hPa)|−0.02965 [−0.13944, 0.09446]|1|0.00545 [−0.02764, 0.04706]|1|
|Compound wind (m/s)|0.08490 [−0.12076, 0.27630]|1|−0.00119 [−0.05108, 0.07537]|1|

All 30 supported low-salinity event MAE intervals were positive. High salinity had 32 positive intervals, two crossing zero and one negative. All three exceptions were shallow. In particular PIGT trailed Persistence in shallow high salinity by 0.01333 [0.00869, 0.01669] in error magnitude (Holm p = 0.1540). These spatial patterns merit descriptive attention but do not clear correction.

Shallow strong-current magnitude versus Persistence gave MAE −0.01341 [−0.02040, −0.00783] and RMSE −0.01599 [−0.02384, −0.00948] m/s, both Holm p = 0.1540. Component and magnitude evidence cannot be interchanged.

For direction during strong winds, the PIGT MAE advantage over STGCN was −0.305° [−1.063, 0.415]. For the other non-calm regime it was −0.652° [−1.249, −0.245]. Both adjusted p values were 1. All eligible non-event comparisons are reported separately in the conditional CSVs and use the same Holm families as event comparisons.

### Compound-event limitations

Only wind speed enters the compound error hypotheses. Compared with Persistence the advantage was 0.2101 m/s [−0.0750, 0.5328]. Against DLinear it was 0.3877 [0.1210, 0.6645]. All five adjusted p values were 1. The CSI contrast against GRU was −0.00269 [−0.05021, 0.05327], adjusted p = 1. These results do not establish a compound forecasting or detection advantage.

F1 had zero exposure and zero valid compound error draws. F2 carried 122,502 of 139,651 event node-days. Its wind MAE contrast against STGCN was 0.1228 [−0.0609, 0.3706]. F3 had just 13 active dates. Its point contrast was −0.1859 with 4,971 valid draws (99.42%), yet the date gate barred an interval. The 52 pooled dates represent distributional events without independent storm attribution.

## Support and resampling

All 2,365 evaluable primary contrasts had 5,000 valid draws. The 85 withheld hypotheses comprised 70 calm-direction event errors across seven regions and 15 shallow low-salinity hypotheses across MAE, RMSE and detection. Calm direction had only five dates overall, even with 4,973 valid domain draws (99.46%). Western and shallow calm draws had zero support. Shallow low salinity had 17,758 node-days across 103 dates but only one fold. Its 5,000 valid draws did not overcome that restriction. Conditional controls have their own support gates. Detection requires both classes.

The minimum observed requirements are 100 node-days, 20 dates, ten nodes, four occupied fold-local seven-day bins and two represented folds for pooled inference. Retain only finite paired draws with required support, including observed positives for CSI. Withhold below 4,750 draws. NA denotes unavailable results. Withheld primary and sensitivity comparisons enter Holm at 1. Raw p is left blank when withheld. Fold intervals are descriptive, with no reported tests.

## Sensitivity, secondary only

|Change|Compared with support in both|Effect sign changes|Interval class changes|Holm decision switches among jointly supported|
|---|---:|---:|---:|---:|
|14-day blocks|2365|0|77|1|
|Equal nodes|2365|1|1|0|
|Broad tails|1735|144|145|0|
|Strict tails|1735|109|76|0|

A class is positive, negative or includes zero. Broad tails restore 15 previously withheld tests. Threshold checks cover only the 1,820 event and detection members per setting. Changes in eligibility are flagged separately through the reason and decision fields. The only adjusted switch among supported rows was the shallow eight-field advantage over DLinear (+2.328 pp), from 0.05579 to 0.02799 under 14-day blocks. This is secondary. The primary decision stands.

The full-domain STGCN comparison remained positive under 14-day blocks [0.896, 3.149], Holm p = 0.0330, and equal weights [0.948, 3.070], Holm p = 0.0216. Both seven-field comparisons remained unresolved. The sole equal-weight sign reversal concerned southern strong-current CSI against STGCN (about +0.000016 to −0.000010).

The full-domain MAE deficits against STGCN for wave height, direction and pressure retained negative marginal intervals under equal weighting and longer blocks. Wind-speed intervals included zero. In high waves, the primary negative point difference became slightly positive at both alternative tails. All three event intervals included zero. Low-pressure event differences stayed negative with intervals crossing zero. Both salinity-tail MAE differences against STGCN retained positive marginal intervals across settings. High-SST and compound wind intervals against STGCN still covered zero.

## Reproduction and interpretation

The [preregistration](SPATIAL_EXTREME_PROTOCOL.md) governs this retrospective single-seed analysis. Seed 42 is reset for each block length. Noncircular moving blocks are drawn with replacement sequentially in F1, F2 and F3, truncating the final block separately. All models and regions use identical daily multiplicities. Daily weighted spatial sums preserve within-date spatial dependence. Fold sums are pooled at original lengths. No assumptions of spatial, episode or training-fold independence are made.

Each draw recomputes MAE and RMSE from absolute sums, squared sums and valid weight. Within-draw target skill is 100 times one minus the model-to-Persistence MAE ratio. Average eight skills equally or omit salinity and average seven. CSI divides weighted hits by hits plus misses plus false alarms. Observed estimates use each original date once. Percentile bounds are 2.5% and 97.5%. Count draws whose absolute deviation from the observed contrast is at least its absolute observed value. Divide this count plus one by valid draws plus one. Holm uses the full frozen family and α = 0.05. CIs are pointwise. Results condition on this year, the available products and the fixed trained models.

See [inventory](statistical_analysis_inventory.json), [support summary](statistical_support_summary.csv), [sensitivity contrasts](statistical_sensitivity.csv) and [reproduction notes](MILESTONE_5_SUMMARY.md).
