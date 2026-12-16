# Phase 1 | Controlled PIGT v2 ablations

Starting revision 9fc22f9 on tpaul. The study measures which parts of the single PIGT v2 model reduce next-day error. The previously fitted Ridge blend is outside this comparison.

## Where to find results

- `comparisons/ablation_summary.csv` groups performance by split, target and model variant.
- `comparisons/per_seed_metrics.csv` contains the underlying scores and matched full-model errors.
- `experiments/01_full_pigt_v2/seed_07/` is the first reference run. Each numbered experiment uses the same seed folders, `seed_07`, `seed_21` and `seed_42`.

All 21 runs completed. The [summary](comparisons/ablation_summary.csv) contains 112 rows covering seven variants, eight targets and two splits. The [per-seed table](comparisons/per_seed_metrics.csv) contains 336 rows. Checkpoints and logs stay local.

## Findings

Mean MAE reduction against persistence, averaged equally across the eight targets after averaging errors across seeds. Higher values indicate lower errors. The persistence scores come from the [forecast audit](../research/scores.csv).

| Configuration | Validation | Historical test |
|---|---:|---:|
| Full PIGT v2 | 11.20% | 11.20% |
| Without message passing | 9.71% | 9.51% |
| Without spatial gradients | 6.59% | 6.10% |
| Without spatial exchange | 7.03% | 6.75% |
| Without linear skip | 12.42% | 13.06% |
| Without loss balancing | 9.12% | 8.73% |
| Without physics penalty | 11.20% | 11.20% |

Removing spatial gradients increased mean salinity MAE by 31.12% on validation and 35.53% on the historical test relative to full PIGT v2. Removing the linear skip gave the strongest average skill, although validation pressure and salinity errors increased. The physics penalty had little effect on average MAE at the displayed precision.

## Study design

For each of seeds 7, 21 and 42, train the following variants in order. Each run starts from scratch. Keep the module shapes and initialization order fixed so shared layers start from the same weights within a seed.

| Run | Change from full |
|---|---|
| `01_full_pigt_v2` | Fresh reference with all features |
| `02_without_message_passing` | Bypass both learned graph blocks. Retain explicit gradients. |
| `03_without_spatial_gradients` | Zero all ten gradient and transport features in the skip and fusion paths. Retain graph blocks. |
| `04_without_spatial_exchange` | Apply both removals. Local coordinates and bathymetry remain. |
| `05_without_linear_skip` | Remove both learned linear shortcuts. Retain persistence and nonlinear predictions. |
| `06_without_loss_balancing` | Use standard target variance scaling instead of daily change scaling. |
| `07_without_physics_penalty` | Set the penalty for negative wave height and wind speed to zero. |

Use the same prepared dataset, 542 reconstructed windows, training defaults, MPS accelerator and batch size 4. Each run allows up to 30 epochs with patience 6. Validation loss selects the best epoch within each run. Loss scales differ for no_balance, so compare physical-unit errors. Seed matching does not guarantee bitwise reproducibility on MPS.

## Run and resume

From the repository root with the [research environment](../research/README.md) and Git LFS data installed, keep X_train.npy absent to reproduce the reconstruction. Use one runner at a time. Keep the checkout and input arrays fixed throughout.

```bash
python3 src/models/run_phase1.py --device mps
```

Each seed directory contains a local run.log and checkpoint, history.json with configuration and epoch losses, a temporary trained.json during evaluation, val.json and test.json with evaluation metrics, then done.json. The same command skips finished runs, resumes evaluation after completed training and restarts incomplete training from the beginning. The runner only replaces incomplete checkpoints in its own run directories. Keep done.json with its metrics. To retrain from scratch, use a separate checkout with a fresh experiments directory.

## Read the results

After each completed evaluation, per_seed_metrics.csv lists per-seed metrics and ablation_summary.csv reports means and sample standard deviations. Check for 21 done.json files and three seeds per variant before interpreting the final comparison. Blank standard deviations indicate a single observation.

Primary comparison is validation MAE by target. Positive delta_mae means the variant has higher error than its matched full model. Check consistency across seeds and compare the two individual spatial removals with the joint removal. Wind direction uses shortest-angle errors. Ordinary R² is omitted for direction. Secondary measures include RMSE, correlation and training time.

The 118-day historical test period was already examined in earlier work. Report it separately, without tuning against it. No seasonal or operational generalization follows from this study alone.
