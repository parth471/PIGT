# Milestone 2 complete | Retrospective design only

The [protocol](temporal_protocol.md) fixes the calendar, comparison, uncertainty and future independent study. The [boundaries](fold_boundaries.csv) and [window manifest](fold_windows.csv) contain 1,988 assignments from 785 distinct next-day targets. Each of the 366 outer targets occurs once in that role.

| Fold | Training from 2022-11-08 through | Inner validation | Outer evaluation | Train / inner / outer |
|---|---|---|---|---|
| F1 | 2023-11-12 | 2023-11-13 – 2023-12-31 | Jan–Apr 2024 | 370 / 49 / 121 |
| F2 | 2024-03-12 | 2024-03-13 – 2024-04-30 | May–Aug 2024 | 491 / 49 / 123 |
| F3 | 2024-07-13 | 2024-07-14 – 2024-08-31 | Sep–Dec 2024 | 614 / 49 / 122 |

The [preprocessing contract](preprocessing_requirements.md) recommends wind B for local mean sampled intensity and vector-aware direction. Keep historical A separate. Fit statistics and eligibility on training only. Freeze checkpoints and blends using inner validation. The [experiment settings](experiment_config.json) and [budget](compute_budget.csv) specify 5 smoke, 15 preliminary or 39 full training fits per wind definition. Full evaluation adds three inner blend calibrations. Windows runtime and memory remain unmeasured.

## Verification

Run from repository root with the project Python environment.

```powershell
python src/models/phase5_split_design.py
python -m unittest discover -s tests -p "test_phase[45]*.py"
```

The generator writes four metadata files. All 44 tests passed, comprising 34 Phase 4 regressions, five audit checks and five design tests. No training, inference, data acquisition, feature generation or catalog regeneration occurred. Historical results remain unchanged.

## Next milestone

Implement and test isolated fold-specific causal preprocessing, raw support flags, wind fixtures and provenance checks. Confirm resulting node counts and masks before any training. Windows runner portability and resource validation remain open. Independent operational confirmation requires later compatible observations and verified release records. No existing interval qualifies.
