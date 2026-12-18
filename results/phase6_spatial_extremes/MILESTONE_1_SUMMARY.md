# Phase 6 | Milestone 1 complete

[Audit report and proposed protocol](SPATIAL_ARTIFACT_AUDIT.md) · [Artifact inventory](scientific_artifact_inventory.json) · [Spatial metadata](spatial_metadata_inventory.csv) · [Event feasibility](extreme_event_feasibility.csv) · [Compute assumptions](phase6_compute_budget.csv)

All 18 Phase 5 completions and 360 files passed verification. The Phase 4 and 5 inventories matched. All eight fields have complete joint support for the usable training dates and all 366 outer dates on 12,225 nodes. Depth and latitude are available. A reliable coast-distance product and independent named event catalog are absent. Joint event frequency remains unknown.

From the repository root use the existing CPU environment.

~~~powershell
.venv\Scripts\python.exe -m src.models.phase6_audit
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase6*.py"
~~~

The module reads historical data and writes only four machine-readable audit outputs in this directory. Runtime and capacity measurements vary. The two narrative reports describe the initial audit. Six tests passed. A NumPy import warning prompted a successful independent backend comparison of the geographic fields.

Milestone 2 should preregister physical regions, training-only thresholds and dependence-aware inference. No thresholds were fitted, events classified or forecasts compared.
