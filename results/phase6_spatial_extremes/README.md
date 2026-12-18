# Phase 6 research outputs

Phase 6 evaluates spatial and extreme-event reliability of the frozen Phase 5 seed-42 forecasts. The principal report is [FINAL_REPORT.md](FINAL_REPORT.md); [HANDOFF.md](HANDOFF.md) documents artifacts, environment, transfer, and Phase 7 inputs. [MILESTONE_7_SUMMARY.md](MILESTONE_7_SUMMARY.md) records final verification status.

## Reproduce and verify (Windows PowerShell)

Run from the repository root:

```powershell
.venv\Scripts\python.exe -m src.models.phase6_final_verify
.venv\Scripts\python.exe -m src.models.phase6_visualize
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase*.py" -v
```

The verifier is read-only. Figure/table regeneration reads saved outputs only; it does not train models or rerun bootstrap inference. CPU is sufficient. Use the existing Python 3.10.11 environment; package installation is not required. Dependencies and exact versions are in [FINAL_REPORT.md](FINAL_REPORT.md) and `reproducibility_manifest.json`.

## Research product layout

- `figures/`: 14 publication figures, PNG/PDF/SVG (PNG at 350 dpi).
- `tables/`: 15 numerical tables, CSV/Markdown/LaTeX.
- Root-level milestone reports, frozen analysis configs, inventories, and statistical outputs.
- `bootstrap_resolution_sensitivity/`: separately labeled post hoc 50,000-repetition analysis.
- `external_artifact_inventory.csv`: exact required/optional transfer paths, sizes and SHA-256 digests.

The primary bootstrap remains the preregistered 5,000-repetition analysis. Post hoc 50,000-repetition conclusions are sensitivity findings only. See the final report for statistical resolution limits and scientific caveats.
