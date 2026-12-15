# PIGT v2 forecast audit

[Findings](report.md) · [Seed runs](runs.csv) · [Validation weights](weights.csv) · [All scores](scores.csv) · [Seed variability](seed_summary.csv) · [Paired intervals](intervals.csv)

## Reproduce the comparison

Start from tpaul (input revision 621b9d4). Run from the repository root in a Bash shell with Git LFS installed. The original forecast inputs, graph, scaler and saved checkpoints are tracked through LFS. A separate Drive upload is unnecessary for this audit. Check that the files have downloaded and the working directory has space for six local prediction exports.

```bash
git lfs install
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
export OMP_NUM_THREADS=4
for split in val test
do
  for stem in pigt_v2_seed7 pigt_v2_seed21 pigt_v2_best
  do
    PIGT_V2_CHECKPOINT="$stem.pt" PIGT_EVAL_SPLIT="$split" python3 src/models/evaluate_pigt_v2.py
  done
done
python3 src/models/research_audit.py
python3 src/models/plot_research.py
```

The evaluator regenerates JSON in results/evaluation and compressed predictions in results/diagnostics. It runs on CPU. The audit reads the committed weights and overwrites the derived tables here. To reproduce selection independently, use a disposable checkout, rename weights.csv there, export validation predictions and run `python3 src/models/research_audit.py --freeze` before exporting test predictions. The command refuses to overwrite an existing weights file. The input audit checks calendar and observation continuity across both splits. Weight selection only sees validation forecasts and labels.

## Retrain from scratch if needed

The published comparison uses the existing seed 7 and seed 42 checkpoints plus the new seed 21 run. The original seed 42 stem is pigt_v2_best. To replicate all three, use a fresh working copy with the existing checkpoints and histories backed up outside their output paths. Leave X_train.npy absent to use the same reconstruction. The original dataset verifier assumes that file exists. The audit instead checks all five available arrays and compares each seven-day dynamic input sequence with preceding targets.

```bash
for seed in 7 21 42
do
  stem="pigt_v2_seed$seed"
  if [ "$seed" = 42 ]; then stem=pigt_v2_best; fi
  PIGT_V2_CHECKPOINT="$stem.pt" PIGT_SEED="$seed" python3 src/models/train_pigt_v2.py
done
```

Repeat the export and selection steps for new checkpoints. The training script defaults to hidden width 32, one temporal Transformer layer, graph enabled, batch 4, AdamW at 0.0015, weight decay 0.0001, gradient clipping at 1, direction weight 1 and a 0.05 penalty for negative wave heights and speeds. It halves the learning rate on validation plateaus, saves the lowest validation loss and stops after six stale epochs or 30 total. Only a subset of settings was logged in earlier runs. Devices and library versions can affect results.

The audit environment uses Python 3.13, NumPy 2.3.4, pandas 2.2.2, PyTorch 2.14.0, PyG 2.8.0.post1, scikit-learn 1.9.1 and Matplotlib 3.11.2. The serialized StandardScaler was created under scikit-learn 1.7.2 and emits a compatibility warning. The code reads its saved mean and scale. Record any version differences when reproducing.

## Data and evaluation protocol

Copernicus ocean and wave fields and ERA5 atmospheric fields cover 1 Nov 2022 through 31 Dec 2024. Each example uses seven days of 13 inputs at 12,204 fixed nodes. The ordered channels are the eight targets in weights.csv followed by bathymetry, latitude, longitude, sine and cosine of day of year. The target is the next day. Use data/final/metadata.json for the grid and channel contract.

- Training targets span 8 Nov 2022 to 9 May 2024. ReconstructedTrainX uses the previous seven training targets, static channels and calendar terms. This yields 542 input windows starting with the 15 Nov target. The trainer uses all 549 training targets for loss scaling.
- Validation covers 10 May to 4 Sep 2024. Historical testing covers 5 Sep to 31 Dec 2024. Both contain 118 target days. Each forecast receives the observed history available for that day. Persistence repeats the latest observation.
- Refit Ridge with alpha 1 using 80,000 node-days sampled without replacement from the 542 windows with NumPy seed 42. Use the seven-day history with sine and cosine direction inputs and outputs. This comparison differs from the original 549-window Ridge report. Keep the earlier metrics separate.
- Fix the reference model at the original seed 42. For each target minimize validation MAE over PIGT weights 0 through 1 in steps of 0.1. Keep the optimum only if it beats both endpoints in each 59-day half. Otherwise choose the better endpoint over all validation days. Ties favor Ridge. Average direction as unit vectors, falling back to Ridge for near-zero length. Both halves participate in selection.
- Score in physical units, using the shortest angular distance for wind. Compute seed means and sample standard deviations across three runs. Aggregate over all nodes equally. South is below 14 degrees north, central spans 14 through 16 inclusive, north is above 16. Monthly results include partial boundary months.
- In intervals.csv, delta_mae is model minus baseline. Negative favors the model. Resample matched daily spatial MAE differences using 5,000 moving-block draws with replacement and seed 42. Concatenate full blocks and truncate to 118 days. Use the 2.5th and 97.5th percentiles. Report 7- and 14-day blocks separately. Intervals are pointwise and conditional on fixed forecasts. They exclude training and model selection uncertainty.
