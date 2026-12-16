# PIGT: Bay of Bengal Forecasting

PIGT is a research project for one-day forecasts of eight ocean and atmospheric
variables across the Bay of Bengal. Models use seven days of history and predict
the next day at 12,204 ocean grid nodes.

Targets, in order: sea surface temperature, salinity, U current, V current,
significant wave height, wind speed, wind direction, and pressure.

## Research results

[Browse results by model](results/README.md) or [compare forecasts side by side](results/catalog/comparisons/skill_vs_persistence.csv).

[Phase 3 baseline protocol](results/phase3_baselines/README.md) covers the nine GRU, DLinear and STGCN runs.

The [Phase 2 PIGT v3 comparison](results/phase2_pigt_v3/README.md) covers the simplified model, three-seed ensemble, Ridge weights and paired uncertainty intervals.

See the [Phase 1 controlled ablation protocol](results/phase1_ablations/README.md) for the seven variants, matched seeds and progress files.

See the [three-run comparison and Ridge blend](results/research/report.md) and [reproduction guide](results/research/README.md). Use Git LFS to fetch the prepared arrays and graph. The v2 trainer reconstructs 542 windows when X_train.npy is absent. The full dataset verifier below requires the original X_train.npy.

## Project structure

```text
PIGT/
├── archive/legacy_data_pipeline/  Earlier standalone data-pipeline snapshot
├── dashboard/                    Static interactive dashboard
├── data/                          Local inputs and generated data products
├── docs/                          Project handoff and workflow notes
├── results/                       Checkpoints, metrics, diagnostics, reports
├── src/
│   ├── classification/            Condition classifier
│   ├── data_pipeline/             Download, align, build, and inspect data
│   ├── features/                  Derived forecast features
│   ├── models/                    Forecast models and evaluation tools
│   └── recommendation/            Stakeholder advisories
└── requirements.txt
```

Large local datasets and intermediate arrays are not all stored in Git. See
`.gitignore` and the data notes under `data/final/` for required artifacts.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch Geometric may need a separate install matching the local PyTorch and
CUDA versions; see its
[installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

Run commands from the repository root.

## Data pipeline

The scripts in `src/data_pipeline/` cover raw-data inspection/download,
alignment, dataset construction, and verification. The project configuration
and all generated data paths resolve from the repository root.

```bash
python src/data_pipeline/inspect_raw_data.py
python src/data_pipeline/align_and_merge.py
python src/data_pipeline/build_dataset.py
python src/data_pipeline/verify_final_dataset.py
```

The downloaders are `src/data_pipeline/download_copernicus_marine.py` and
`src/data_pipeline/download_era5.py`. Credentials and API access are required.

## Train and evaluate

```bash
# Main PIGT model
python src/models/train_pigt_v2.py
python src/models/evaluate_pigt_v2.py

# Compare model variants and baselines
python src/models/consolidated_comparison.py
```

Use validation results for model selection. Evaluate the chosen model on the
test split only after selection. Current metrics and experiment limitations are
documented in [`results/pigt_v2_investigation_report.md`](results/pigt_v2_investigation_report.md)
and [`results/diagnosis_report.md`](results/diagnosis_report.md).

The checked-in PIGT v2 test report covers September–December 2024. It shows
improvement over persistence for most targets, but not wind direction; Ridge
remains stronger on several targets. Treat these as prototype results, not
operational guarantees.

## Downstream dashboard

```bash
python src/features/feature_engineering.py --demo
python src/classification/train_classifier.py
python src/recommendation/recommendation.py
python src/dashboard_export.py --demo
python -m http.server 8089 --directory dashboard
```

Then open `http://localhost:8089` in a browser.

## Artifacts and documentation

- `results/evaluation/`: per-target validation and test metrics.
- `results/checkpoints/`: saved model checkpoints.
- `results/diagnostics/`: baseline comparisons and plots.
- `docs/person3-handoff.md`: implementation handoff and historical notes.
- `archive/legacy_data_pipeline/`: earlier, standalone data-preparation snapshot.
