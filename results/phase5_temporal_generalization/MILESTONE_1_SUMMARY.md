# Phase 5 milestone 1 | Decision record

**Keep the historical benchmark with explicit qualifications. Operational readiness and independent generalization remain unverified.** The branch `parth_phase5` was created from the published Phase 4 commit `fd38dbc8abe85bf4e12b06a7a03ebf6bc5aa1146` after a clean tracked-state check.

- The [findings register](leakage_findings.csv) contains 19 issues. There were zero confirmed leakage findings, one potential leakage path, four selection-bias findings, three operational limitations, three insufficient-evidence findings and eight checks classified as no leakage. Severity counts are 0 critical, 5 high, 5 medium, 4 low and 5 informational.
- All 785 seven-day histories precede their target. The 792 common days run from 1 November 2022 through 31 December 2024. Target counts are 549 training, 118 validation and 118 previously examined test dates. Earlier released observations may legitimately cross split boundaries.
- The legacy 554-day scaler stops two days before the 556-day training cutoff. Neither reaches validation. The local scaler reader matches the saved 1.7.2 version. Earlier export used 1.9.1. Reconstruction from training labels drops seven initial histories, explaining all twelve 542-window logs.
- Two-sided gap interpolation can look ahead. Raw support diagnostics did not show a retained daily input requiring it. Full-period completeness is a selection concern, but training-only and final masks selected exactly the same 12,204 nodes. The graph uses fixed coordinates.
- Historical wind speed and direction follow older definitions in the diagnostic probes. At one off-grid point, the current and saved directions differ by up to 120.38°. This is a preprocessing discrepancy, not a measured model error. Preserve the original targets for replication.
- Validation drove checkpoint and blend selection. Prior examination limits claims about the historical test. Normal ERA5 latency prevents same-day reanalysis access. Exact historical CMEMS releases are unknown. No compatible later Bay dataset was found. The January 2025 file covers another sea.
- For later work, freeze the issue clock and target definitions, enforce as-of data availability, use causal gap handling and training-only eligibility, and preregister an independent period. Retrospective expanding-window analysis is feasible with refitting. Historical MPS timings imply about 2.47 serial neural training hours per comparable origin plus overhead, with no validated Windows estimate.

## Verification

Two live read-only diagnostic runs reproduced the saved [diagnostics](data_provenance.json) exactly. Five automated record checks passed. All 92 previously manifested Phase 4 files matched SHA-256. No training, inference, data downloads, preprocessing rebuilds, fold implementation or catalog updates were performed.

See the [full audit](LEAKAGE_AUDIT.md) for evidence, operational references, assumptions and reproduction commands, and [coverage](temporal_coverage.csv) for the exact observation and target dates.
