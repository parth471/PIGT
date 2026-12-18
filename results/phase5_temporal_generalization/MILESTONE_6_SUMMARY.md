# Milestone 6 | Temporal analysis complete

[Evaluation report](TEMPORAL_EVALUATION_REPORT.md) · [Figures and tables](figure_table_index.md) · [Statistical configuration](statistical_analysis_config.json)

Standalone PIGT v3 achieved 11.10% pooled skill. Its 1.90 pp advantage over STGCN depended on salinity. Excluding that field left a significant advantage only over Persistence.

Run from the repository root with the existing local exports available.

~~~powershell
.venv\Scripts\python.exe -m src.models.phase5_temporal
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_phase[45]*.py"
~~~

The first command verifies inputs, recomputes all numeric tables and regenerates nine figures in PNG, SVG and PDF. The narrative reports describe this frozen run. Full precision CSVs accompany Markdown and LaTeX tables. Repeated generation produced byte-identical analysis CSVs.

Verification covered 18 experiments, 23 historical audit digests, 92 Phase 4 publication files and frozen inputs. All 1,690 pre-existing files under data and results matched their pre-analysis SHA-256 values. The combined suite ran 101 tests with 97 passing and four CUDA skips in the CPU environment. The seven new tests also passed separately after the LaTeX split-table correction. No new experiment, tuning, ensemble, hybrid or publication step was performed. Milestone 7 remains pending.
