# Phase 8 final status · 24 December 2026

**Research queue and matched evaluation complete.** All 18 direct neural fits finished in T+7, T+3, T+5 order. The queue saved 187 training and validation loss pairs, 18 selected checkpoints and 36 alternating recovery states. The [training summary](training_summary.csv) reports each epoch of selection and its validation loss. Each training folder includes complete.json with full epoch history. No outer result selected a checkpoint.

- Verified 348 common origins, full-year one-day replay, raw direct and recursive forecasts, all selected validation losses, per-target statistics, paired block estimates, physical ranges, figures and inventories. See [verification](verification_summary.json).
- The seven-day direct PIGT improvement over recursive PIGT is 11.10 percentage points across eight targets. Absolute errors still grow. Negative wave heights remain, and CPU sample parity failed under the unchanged tolerances. See [results](FINAL_REPORT.md).
- The [handoff](PHASE9_HANDOFF.md) is ready for offline transfer. The [transfer map](transfer_manifest.csv) identifies the code, checkpoints and data. A second machine, a live availability ledger, other seeds and a fresh holdout remain unverified.
- The approved queue used about 2 h 03 min including export. It requires no further training for Phase 8. Do not repeat the queue on this snapshot. Use a separate clean workspace for reproduction.
- The [publication allowlist](publication_allowlist.txt) contains compact artifacts only. No staging, commit, push or external transfer took place. The pre-training snapshot is retained locally under history/. The original plan describes estimates and intentions. The final report describes executed choices, including all-row direct Ridge and the observed stopping epochs.

No Phase 9 service was implemented.
