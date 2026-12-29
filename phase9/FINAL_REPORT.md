# Phase 9 final report

**Highest verified level A — research application complete on the existing native setup.**

| Gate | Finding |
|---|---|
| A | Verified archive, UI, API, operating instructions and limitations. Rebuilding from a blank machine remains untested. |
| B | Partial. Authenticated retrieval, full recent tensor and CUDA succeeded. Ocean files include forecast classifications, wave stability and first publication are unresolved. Withhold every actual issuance. |
| C | Unapproved. No production weights, independent observation-based evaluation, accepted correction policy, sustained availability record or automated incident response. |

## Decision

Continue historical serving only. Retain uncorrected GFS zero-hour input for controlled experiments. All four sampled aggregate GFS skill estimates are positive versus persistence, with mixed changes against ERA5. No prespecified noninferiority margin exists. Positive aggregate scores cannot rule out unacceptable target or event losses. No evidence requires immediate GFS retraining. Require an independently frozen seasonal evaluation, per-target and extreme-event criteria, timely analysis-only vintages and a separate approved checkpoint before promotion. If documented shortfalls persist, compare recalibration and a source-matched fit using distinct development and evaluation periods. See [production design and cost](PRODUCTION_READINESS.md).

## Evidence

- [Atmospheric study](EXTENDED_ATMOSPHERIC_VALIDATION.md) covers 84 days and 336 cycles. The original pilot is separate. [Paired assessment](FORECAST_SKILL_ASSESSMENT.md) reports all eight targets and four horizons. Reference fields are analyses or model products.
- [Copernicus acquisition](CMEMS_ACCESS_REPORT.md) documents real December 2026 ingestion, mixed lineage and elapsed leads. Missing inputs fail closed. Unavailable or expired data cannot create a forecast map.
- [Verification](VERIFICATION.md) records exact replay, CPU discrepancies, native and browser tests. The full sweep found 1,055 negative wave heights and 77 negative wind speeds for PIGT, 2,187 and 3,037 for STGCN, and 290 and zero for Ridge. No other screen flags occurred. Keep signed currents and raw arrays. The preview is separate. Hard range failures abstain. No automatic fallback model.
- The serving process uses one inference lock, a bounded eight-result cache, query validation, same-origin UI and local resource counters. The [guide](USER_GUIDE.md) describes the API. [Deployment](DEPLOYMENT.md) distinguishes tested Windows operation from the untested container setup. [Limitations](LIMITATIONS.md) identifies remaining gaps.

## Resources and handoff

At preflight the laptop had 5.77 GB available RAM, 4.69 GB free disk and 227 of 4,096 MiB GPU memory used. After acquisition about 3.60 GB disk remained. The weather cache including the pilot and recent probe occupied 1.150 GB and the marine cache 3.51 MB. Four-lead model calls in the paired run had median elapsed time 0.211 s and peak allocated CUDA memory 210,877,440 bytes, excluding source decoding and system GPU overhead.

Retain the [allowlist](github_publication.txt), [inventory](evidence/inventory.csv), [reproduction manifest](evidence/reproduction.json) and [historical registry](evidence/registry.json). Git publication was authorized for Level A only. The user's unrelated root .gitignore edits are excluded. See [handoff](HANDOFF.md) for the six-date demonstration and the larger archive requirements. No operational approval is implied.
