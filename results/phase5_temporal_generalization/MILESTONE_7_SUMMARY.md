# Milestone 7 | Publication preparation

[Final report](FINAL_REPORT.md) · [Handoff](HANDOFF.md) · [Allowlist](publication_allowlist.txt) · [Inventory](reproducibility_manifest.json)

The eight-field advantage over STGCN was 1.90 pp, with strong salinity and SST results. Excluding salinity reversed the ranking. Only Persistence remained significantly worse. Interpret these results within the retrospective single-seed design.

CPU discovery ran 101 tests with 97 passing and four CUDA skips. The four named GPU tests passed in .venv_cuda. Combined coverage was 101 distinct passes, zero failures and zero outstanding skips. Broad CUDA discovery initially imported the CPU plotting tests and encountered a missing Matplotlib module. Targeted GPU execution avoided that unrelated import.

Verification covers 18 completion manifests, 360 listed checksums, 23 historical audit hashes, 92 Phase 4 publication hashes, nine deterministic analysis CSVs and nine figures and nine tables in three formats each. The read-only verifier regenerates derived results in temporary storage. No training queue or publication operation is required.

Git scope is restricted to the explicit allowlist. The existing local .gitignore edit, datasets, fitted models, archives and earlier results are excluded. Keep the external bundle and original working-tree bytes. Staging and publication are pending.
