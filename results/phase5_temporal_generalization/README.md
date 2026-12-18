# Phase 5 | Bay of Bengal temporal generalization

[Final report](FINAL_REPORT.md) · [Figures and tables](figure_table_index.md) · [Transfer and replay](HANDOFF.md) · [Verification summary](MILESTONE_7_SUMMARY.md)

Standalone PIGT v3 led all five baselines on pooled eight-target skill. Its advantage over fitted alternatives depended on salinity. Read the [paired intervals](temporal_bootstrap_intervals.csv) alongside [Holm tests](temporal_significance.csv).

The publication set contains analysis, protocols and small results. Local datasets, fitted weights and prediction tensors remain separate. Restore the files listed in [the manifest](reproducibility_manifest.json) before replay. From the repository root on Windows run:

~~~powershell
.venv\Scripts\python.exe -m src.models.phase5_verify
~~~

This checks the frozen files and regenerates analysis in a temporary directory. Earlier readiness documents describe intermediate decisions. The final report and recorded histories supersede projected budgets and queue status snapshots.
