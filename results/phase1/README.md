# Phase 1 | Controlled PIGT v2 ablations

Starting revision 9fc22f9 on tpaul. The study measures which parts of the single PIGT v2 model reduce next-day error. The previously fitted Ridge blend is outside this comparison.

## Study design

For each of seeds 7, 21 and 42, train the following variants in order. Each run starts from scratch. Keep the module shapes and initialization order fixed so shared layers start from the same weights within a seed.

| Run | Change from full |
|---|---|
| full | Fresh reference with all features |
| no_messages | Bypass both learned graph blocks. Retain explicit gradients. |
| no_gradients | Zero all ten gradient and transport features in the skip and fusion paths. Retain graph blocks. |
| no_spatial | Apply both removals. Local coordinates and bathymetry remain. |
| no_skip | Remove both learned linear shortcuts. Retain persistence and nonlinear predictions. |
| no_balance | Use standard target variance scaling instead of daily change scaling. |
| no_penalty | Set the penalty for negative wave height and wind speed to zero. |

Use the same prepared dataset, 542 reconstructed windows, training defaults, MPS accelerator and batch size 4. Each run allows up to 30 epochs with patience 6. Validation loss selects the best epoch within each run. Loss scales differ for no_balance, so compare physical-unit errors. Seed matching does not guarantee bitwise reproducibility on MPS.

## Run and resume

From the repository root with the [research environment](../research/README.md) and Git LFS data installed, keep X_train.npy absent to reproduce the reconstruction. Use one runner at a time. Keep the checkout and input arrays fixed throughout.

```bash
python3 src/models/run_phase1.py --device mps
```

Each phase1_SEED_VARIANT directory contains a local run.log and checkpoint, history.json with configuration and epoch losses, trained.json after training, val.json and test.json with evaluation metrics, then done.json. The same command skips finished runs, resumes evaluation after completed training and restarts incomplete training from the beginning. The runner only replaces incomplete checkpoints in its own run directories. Keep marker files with their corresponding outputs.

## Read the results

After each completed evaluation, scores.csv lists per-seed metrics and summary.csv reports means and sample standard deviations. Check for 21 done.json files and three seeds per variant before interpreting the final comparison. Blank standard deviations indicate a single observation.

Primary comparison is validation MAE by target. Positive delta_mae means the variant has higher error than its matched full model. Check consistency across seeds and compare the two individual spatial removals with the joint removal. Wind direction uses shortest-angle errors. Ordinary R² is omitted for direction. Secondary measures include RMSE, correlation and training time.

The 118-day historical test period was already examined in earlier work. Report it separately, without tuning against it. No seasonal or operational generalization follows from this study alone.
