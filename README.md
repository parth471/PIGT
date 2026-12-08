# PIGT — Bay of Bengal Ocean Forecasting

## Overview

PIGT (**Physics-Informed Graph Transformer**) forecasts eight dynamic ocean variables
for the next day across 12,204 Bay of Bengal nodes using a seven-day historical
input window. It combines spatial GCN layers with a temporal Transformer encoder.

**Input**  : `X = [B, 7, N, 13]` — 7 historical days × 12,204 nodes × 13 features  
**Output** : `Y = [B, N, 8]` — next-day values for 8 target variables per node

### Target variables (in order)
`sst`, `salinity`, `u_current`, `v_current`, `swh`,
`wind_speed`, `wind_direction`, `pressure`

---

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Important:** `torch-geometric` (PyG) is required for the GCN layers but must be
> installed separately because the correct wheel depends on your CUDA/PyTorch version.
> See <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html>
> for the exact `pip install` command for your setup.

The environment used during development:
Python 3.10.11 · NumPy 2.2.6 · PyTorch 2.13.0+cpu · PyG 2.8.0.post1 ·
scikit-learn 1.7.2 · xarray 2025.6.1

---

## Dataset artifacts (not tracked by Git)

The following files are excluded by `.gitignore` and must be obtained separately:

```
data/final/X_train.npy   data/final/Y_train.npy
data/final/X_val.npy     data/final/Y_val.npy
data/final/X_test.npy    data/final/Y_test.npy
data/final/feature_scaler.pkl
data/final/node_lat.npy  data/final/node_lon.npy
data/graph/graph.pt
```

After obtaining them, verify the dataset:

```bash
python 04_verify_final_dataset.py
```

---

## Run order (from repository root)

```bash
# 1. Verify dataset
python 04_verify_final_dataset.py

# 2. Train the eight-target PIGT model (full run; ~50 epochs, patience 5)
python src/models/train_pigt.py

# 3. Evaluate the best validation checkpoint on the untouched test split
python src/models/evaluate_models.py
```

All scripts must be run from the **repository root** (not from a subdirectory).

### Environment overrides for training

| Variable | Default | Purpose |
|---|---|---|
| `PIGT_MAX_EPOCHS` | `50` | Maximum training epochs |
| `PIGT_MAX_TRAIN_SAMPLES` | *(all 549)* | Limit to first N training sequences |
| `PIGT_CHECKPOINT_NAME` | `pigt_8target_full.pt` | Output checkpoint filename (must not already exist) |
| `PIGT_RUN_LABEL` | `FULL TRAINING` | Label printed/saved in checkpoint |

---

## Repository layout

```
PIGT/
├── config.py                      Central config (region, dates, feature/target order)
├── 03_build_dataset.py            Builds sliding-window arrays from aligned NetCDF
├── 04_verify_final_dataset.py     Verifies shapes, NaN/Inf, node counts, target order
│
├── src/models/
│   ├── pigt_model.py              PIGTModel: GCN + Temporal Transformer → [B, N, 8]
│   ├── train_pigt.py              Eight-target training loop with circular wind loss
│   ├── evaluate_models.py         Post-training test-split evaluation; writes JSON report
│   ├── build_graph.py             Builds k=8 kNN graph from node coordinates
│   ├── gcn_baseline.py            SST-only GCN baseline (legacy)
│   ├── test_pigt_model.py         Unit test: verifies [B, N, 8] output + backward pass
│   └── test_pigt_real_graph.py    Integration test: real graph + real data forward pass
│
├── src/features/
│   └── feature_engineering.py     Derives 26 physical ocean indicators from 8-target forecasts
├── src/classification/
│   └── train_classifier.py        Marine hazard classifier (5 classes) + evaluation report
├── src/recommendation/
│   └── recommendation.py          Stakeholder advisories (Fisheries, Shipping, Coastal)
├── src/dashboard_export.py        Aggregates outputs into self-contained dashboard JSON
│
├── dashboard/
│   ├── index.html                 Interactive dashboard UI (7 sections, dark glassmorphism)
│   ├── style.css                  Ocean theme styling system
│   ├── app.js                     Chart.js charts, canvas Bay of Bengal map, live selectors
│   └── dashboard_data.json        Aggregated dataset consumed by dashboard
│
├── results/
│   ├── checkpoints/               Model checkpoints (*.pt, excluded from Git)
│   └── evaluation/                JSON metric reports
│
└── data/
    ├── final/                     Processed arrays and scaler (excluded from Git)
    ├── features/                  Engineered feature arrays and metadata
    ├── classification/            Classifier models, labels, and evaluation metrics
    ├── recommendations/           Decision-support JSON records
    └── graph/                     graph.pt (excluded from Git)
```

---

## Phase 3: Downstream Decision Support & Dashboard (Person 3)

Execute the end-to-end downstream decision-support pipeline and interactive UI:

```bash
# 1. Feature Engineering (derives 26 indicators from 8-variable predictions)
python src/features/feature_engineering.py --demo

# 2. Condition Classification (trains & evaluates Random Forest classifier)
python src/classification/train_classifier.py

# 3. Decision-Support Recommendations (generates 4-tier stakeholder advisories)
python src/recommendation/recommendation.py

# 4. Export Dashboard Data
python src/dashboard_export.py --demo

# 5. Launch Interactive Dashboard
python -m http.server 8089 --directory dashboard
# Open in browser: http://localhost:8089
```

---

## Checkpoints

| File | Description |
|---|---|
| `results/checkpoints/pigt_8target_rapid5.pt` | RAPID5 preliminary checkpoint (epoch 4, 40 train sequences, 5 epochs) |
| `results/checkpoints/pigt_8target_best.pt` | Full training output — **not yet produced** |
| `results/checkpoints/pigt_best.pt` | Old SST-only single-target checkpoint (leave untouched) |
| `results/checkpoints/gcn_baseline_best.pt` | SST-only GCN baseline |

## Diagnosis, baselines, and improved model

See [`results/diagnosis_report.md`](results/diagnosis_report.md) for the data audit, validation-based model selection, physical-unit metrics, root-cause analysis, limitations, and research references.

```powershell
# Re-evaluate the saved incumbent against persistence and moving/training means
.\.venv\Scripts\python.exe src/models/diagnose_forecasting.py

# Fit the fixed Ridge baseline once, or reuse its saved artifact on later runs
.\.venv\Scripts\python.exe src/models/evaluate_linear_baseline.py
.\.venv\Scripts\python.exe src/models/predict_ridge.py

# Train the residual graph-temporal model (best state selected on validation)
.\.venv\Scripts\python.exe src/models/train_improved_pigt.py

# Evaluate validation before evaluating test after model selection
$env:PIGT_EVAL_SPLIT = 'val'
.\.venv\Scripts\python.exe src/models/evaluate_improved_pigt.py
$env:PIGT_EVAL_SPLIT = 'test'
.\.venv\Scripts\python.exe src/models/evaluate_improved_pigt.py
```

The improved architecture is not considered selected until a full training run is evaluated against Ridge and persistence on validation. Its current checkpoint is only a smoke artifact.

---

## Current results (RAPID5 — PRELIMINARY ONLY)

> These metrics are from a **severely undertrained** prototype run (40/549 training
> sequences, 5 epochs). They are **not** final model performance.

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| SST | 0.696 °C | 0.856 °C | −0.006 |
| Salinity | 0.503 (1e-3) | 0.723 (1e-3) | 0.878 |
| U current | 0.118 m/s | 0.155 m/s | 0.685 |
| V current | 0.125 m/s | 0.171 m/s | 0.721 |
| SWH | 0.343 m | 0.481 m | 0.278 |
| Wind speed | 1.748 m/s | 2.254 m/s | 0.220 |
| Pressure | 2.036 hPa | 2.881 hPa | 0.086 |

Wind direction: circular MAE **51.3°**, circular RMSE **70.7°** (R² omitted for circular targets).

Overall standardized MAE: **0.5148** · standardized RMSE: **0.7061** (source of record: `pigt_8target_rapid5_metrics.json`).

---

## Known limitations

- The RAPID5 checkpoint is undertrained; full multi-year training is required.
- Wind-direction **input** is linearly scaled (discontinuous at 0°/360°); target
  loss and evaluation use circular metrics. Encoding wind direction as sin/cos
  components is a planned improvement.
- The verifier's "no temporal leakage" assertion is hard-coded; independently
  inspect chronological target-date boundaries before trusting it.
- CPU training is expensive (≈160 s/epoch for 40 sequences); use a GPU for full training.
