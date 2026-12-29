# PIGT | Bay of Bengal ocean forecasting

**Level A research application.** Replay historical forecasts across 12,225 ocean nodes. Current-data experiments are gated. No approved live forecasts are issued.

Ocean temperature, currents, waves and wind evolve together. PIGT tests whether a model that represents both local histories and exchanges between neighboring ocean sites can improve on persistence and simpler statistical or graph models. The project also tests whether direct multi-day predictions avoid error accumulation and whether an alternative atmospheric source can support later operational research.

![Historical PIGT wave height, T+5, with raw physical flags and checkpoint digest](phase9/evidence/dashboard.png)

## Run the application

Use the private **PIGT_Final_Project_Handoff.zip** for six real historical origins, or the full verified research assets for 348. Git alone contains neither the complete weights nor the input histories. Extract into a new folder and run from its root. No account, network feed or Node installation is required to serve the prebuilt demo after setup.

On Windows with the compatible Phase 8 Python 3.10 scientific environment, run the following once for setup and then start the service. Pass `-BasePython` with the actual path to that environment if it is outside the project.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/start.ps1
~~~

Open [the dashboard](http://127.0.0.1:8000/) or [interactive API documentation](http://127.0.0.1:8000/docs). Stop with Ctrl+C or run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/stop.ps1` from a second shell. CUDA is the verified neural backend. For CPU Ridge set `$env:PIGT_DEVICE="cpu"` before startup.

See [installation and build](phase9/DEPLOYMENT.md), [asset requirements](phase9/HANDOFF.md), [API and controls](phase9/USER_GUIDE.md) and [verification](phase9/VERIFICATION.md). GET /origins?fold=F3 lists supported dates. A reproducible request is `/forecast?fold=F3&issue=2024-10-23&model=pigt_v3&lead=5&target=swh&view=raw`.

## Data and model

The benchmark spans 10–20° N and 80–90° E. CMEMS ocean physics and wave products and ERA5 atmospheric reanalysis supply daily fields. The common archive begins in November 2022 and ends in December 2024. Seven days of eight dynamic fields, bathymetry, latitude, longitude and two calendar channels form a float32 input of shape [1, 7, 12225, 13]. Pressure means mean sea-level pressure.

| Forecast target | Unit |
|---|---|
| Sea surface temperature | °C |
| Salinity | 1e-3 |
| Eastward and northward currents, two separate targets | m/s |
| Significant wave height | m |
| Wind speed | m/s |
| Meteorological wind direction | degrees, circular |
| Mean sea-level pressure | hPa |

PIGT v3 encodes each node's sequence with a one-layer, width-32 Transformer. It combines latest and mean temporal representations with spatial gradients. Two direction-sensitive graph message-passing blocks use 97,800 directed edges. Separate heads recover seven linear variables and a circular heading. Physical gradient features and a soft training penalty encourage consistency without guaranteeing physical bounds.

## Benchmark results

Mean MAE skill relative to persistence, in percent across eight targets with equal fold weights. Positive values improve on holding the last known field constant. The same T+1 weights start both strategies.

| Model | T+1 | T+3 | T+5 | T+7 |
|---|---:|---:|---:|---:|
| Ridge direct | 7.06 | 5.52 | 9.08 | 11.96 |
| STGCN direct | 8.80 | 7.02 | 10.85 | 13.21 |
| PIGT recursive | 11.13 | 8.17 | 6.75 | 4.11 |
| PIGT direct | 11.13 | 9.25 | 13.10 | 15.21 |

Direct PIGT gained 11.10 percentage points over recursive PIGT at T+7. Salinity affects rankings. Excluding it, STGCN led at T+1. At T+7 the seven-target advantage of direct PIGT over recursive STGCN was 1.24 points with a 95% interval from −0.65 to 3.43. See the [Phase 8 evaluation](results/phase8_multiday_forecasting/FINAL_REPORT.md).

In a separate twelve-week sample, replacing ERA5 inputs with GFS analyses changed PIGT skill by −1.21, −0.25, +1.15 and +0.49 points across the four leads. Only T+5's exploratory paired interval excluded zero. These estimates use sampled dates and model-derived verification products. [Atmospheric comparison](phase9/EXTENDED_ATMOSPHERIC_VALIDATION.md) · [Paired results](phase9/FORECAST_SKILL_ASSESSMENT.md)

## Development and application design

| Phase | Contribution |
|---|---|
| 1 | Controlled v2 ablations with matched seeds |
| 2 | Simplified no-skip v3 and ensemble comparisons |
| 3 | GRU, DLinear and STGCN baselines |
| 4 | Paired reliability and salinity sensitivity |
| 5 | Chronological folds and verified preprocessing |
| 6 | Spatial and extreme-event reliability |
| 7 | Reproducibility and integrity checks |
| 8 | Direct and recursive multi-horizon benchmarks |
| 9 | Unified inference, source validation, geographic application and portable demo |

FastAPI loads verified fold assets, serializes inference and caches eight historical selections. React renders every supported location and exposes node values, flags and model provenance. The source adapter runs separately. A screen reports why a current forecast cannot be issued.

<img src="phase9/evidence/availability.png" width="300" alt="Current-data screen withholding forecasts because ocean release lineage is unknown">

## Limits and next questions

Historical reproduction was exact at all 348 origins. Negative wave height and wind speed predictions remain possible. Raw outputs are preserved and clipping is a separate preview. CPU PIGT fails the original numerical tolerance. Docker execution is unverified. Recent ocean data included forecast-classified records and uncertain publication times. Future work should validate analysis-only vintages, effective lead, independent measurements and safeguards before selecting production checkpoints. [Final report](phase9/FINAL_REPORT.md) · [Limitations](phase9/LIMITATIONS.md)

## Earlier one-day prototype

The following historical notes describe the earlier 12,204-node workflow. Use the Phase 9 instructions above for the current research application.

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
