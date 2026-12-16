# Team handoff | Phase 4

## Read first

1. [Final report](FINAL_REPORT.md) for scientific interpretation and limitations.
2. [Figure and table index](figure_table_index.md) for manuscript assets, captions and sources.
3. [README](README.md) for the tested environment, input requirements and exact run order.
4. [Data audit](data_audit.md), [corrected bootstrap](bootstrap_summary.md), [paired tests](significance_summary.md) and [salinity analysis](salinity_sensitivity_summary.md) for provenance and statistical detail.
5. [Reproducibility manifest](reproducibility_manifest.json) and [publication allowlist](publication_allowlist.txt) for release review.

## What is complete

The seven milestones cover the audit, standardization, paired bootstrap, corrected hypothesis families and daily wins, salinity sensitivity, publication assets and reproducibility review. The five pipelines ran in dependency order and all 34 tests passed. The 78 pre-existing Phase 4 files matched their initial hashes. The 142 Phase 1–3 files, 12 handoff files and 69 catalog files checked before and after the run were unchanged. The catalog builder has no Phase 4 mapping. Its native Windows check failed on byte differences, while the LF-only temporary verification passed for all 69 files. No catalog update belongs in this release.

The publication scope includes the five scripts, five test modules, derived Phase 4 results and documentation. None of the upstream data is being republished. No staging, commit, push or merge was performed during preparation.

## Findings the team should preserve

- Historical persistence-relative skills were 13.06% for standalone v3, 16.33% for the ensemble and 16.89% for the hybrid. Ranking first does not prove a benefit over the runner-up.
- Six original aggregate comparisons favored the candidate after Holm adjustment. Salinity accounted for 59.0%–97.6% of standalone baseline gaps. Without it none of those four retained adjusted evidence.
- Ensembling improved every individual target after adjustment and won all 118 historical dates with either target set. Without salinity the ensemble gained 3.322 pp over standalone and hybrid gained 4.298 pp over STGCN. Those were the two retained comparisons.
- The incremental value of Ridge blending remains inconclusive. SST, salinity, V current and wind speed are verified structural ties with identical forecasts. Leave the tiny raw export residuals intact. Use the corrected intervals and p = 1 for those contrasts.
- Results are conditional on these fitted models and previously examined dates. No independent prospective evaluation has occurred. Do not tune against the historical test set.

## Inputs and safeguards

Keep the handoff ZIP, original dates and node order, four LFS ensemble and hybrid forecast files and both catalog MAE CSVs available. The [README](README.md) gives paths. Keep all source errors, raw observations, historical forecasts, model checkpoints, scaler, frozen weights and Phase 1–3 results unchanged. Earlier local seed exports differ slightly. Avoid substituting them. No temporary audit extraction, raw dataset, training environment or credential is required in the publication list.

## Open questions

Can the ensemble gains be reproduced on an independent multi-season period? How much do they vary across newly trained seeds, sites and regimes? Which geographic areas or seasonal conditions account for the salinity gap? Would a prespecified operational improvement threshold justify the hybrid's added complexity? Acquire baseline node forecasts and agree on evaluation dates, endpoints and decision thresholds before the next study. No subsequent phase is implemented here.

## Publication gate

Only after explicit approval, run these commands from the repository root in the verified working tree. Stop if the branch, base commit, hashes or staged paths differ. The manifest omits its own digest. Review it separately. The index must start empty. The exact paths are UTF-8 without a BOM. This checkout uses core.autocrlf=true, so Git may normalize text on staging. Matplotlib writes trailing spaces in SVG path coordinates. The scoped whitespace check below omits only generated SVGs to preserve their verified bytes. Inspect the staged file list and report before committing.

```powershell
$ErrorActionPreference = 'Stop'
$dir = 'results/phase4_reliability'
$list = "$dir/publication_allowlist.txt"
$paths = @(Get-Content -LiteralPath $list -Encoding UTF8)
$manifest = Get-Content "$dir/reproducibility_manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
if ((git branch --show-current) -ne 'parth_phase4' -or (git rev-parse HEAD) -ne $manifest.source_commit) { throw 'Review branch or HEAD' }
if (git diff --cached --name-only) { throw 'Index already contains changes' }
$expected = @($manifest.files.path) + "$dir/reproducibility_manifest.json"
if (Compare-Object $expected $paths) { throw 'Allowlist mismatch' }
foreach ($file in $manifest.files) {
    if ((Get-FileHash -LiteralPath $file.path -Algorithm SHA256).Hash -ne $file.sha256) { throw $file.path }
}
git --literal-pathspecs add --pathspec-from-file="$list"
if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
if (Compare-Object $paths @(git diff --cached --name-only)) { throw 'Unexpected index contents' }
git diff --cached --stat
git diff --cached --check -- . ":(exclude)results/phase4_reliability/plots/*.svg"
if ($LASTEXITCODE -ne 0) { throw 'Review staged whitespace' }
git status -sb
git diff --cached -- results/phase4_reliability/FINAL_REPORT.md
```

After review and authorization, commit and push only the named branch. A non-fast-forward rejection requires review. Do not force-push or merge.

```powershell
git commit -m "Complete Phase 4 statistical reliability and salinity sensitivity analysis"
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin refs/heads/parth_phase4:refs/heads/parth_phase4
```
