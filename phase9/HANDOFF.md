# Final handoff

Extract PIGT_Final_Project_Handoff.zip to a new short path. Read COMMIT.txt for the exact [parth_phase9](https://github.com/parth471/PIGT/tree/parth_phase9) revision. Check the distributed ZIP hash before opening trusted weights. Verify every extracted payload using Python from the extracted root.

~~~powershell
py -3.10 -c "from pathlib import Path; import hashlib; rows=[line.split('  ',1) for line in Path('SHA256SUMS.txt').read_text().splitlines()]; assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for h,f in rows); print(len(rows),'verified')"
~~~

Use [Windows setup](DEPLOYMENT.md). The compact demo needs no private credentials or external historical dataset. It uses the same inference engine, graph order, feature validation and real checkpoints as full replay. No synthetic data or pre-rendered maps are used. The browser build is included. Internet access is needed to install dependencies.

| Asset class | Contents and purpose |
|---|---|
| Mandatory inference | 109 inference rows and 35 code rows from the unchanged Phase 8 transfer manifest, including all weights, configurations, fold preprocessing, graphs, node mappings, sample histories and expected outputs. |
| Demo | Six verified [1,7,12225,13] histories under demo/, hashes in phase9/evidence/demo.json, Phase 9 source, documentation and web/dist. Dates are 14 January, 21 April, 26 May, 24 August, 31 August and 23 October 2024. |
| Complete historical browser | Add the Phase 5 B cache and fold support files validated by preprocessing_manifest.json, corresponding protocol files in results/phase5_temporal_generalization, and Phase 8 F1–F3 dates.npy. Restore original relative paths. Set $env:PIGT_HISTORY="full" before starting if demo/ is present. |
| Full reproduction | Obtain all external reproduction entries from results/phase8_multiday_forecasting/transfer_manifest.csv, approximately 5.4 GB, plus matching checkout and listed code, inference and evidence assets. Full sweep needs saved reference predictions. Original raw ingestion additionally needs the NetCDF sources in evidence/reference.json. |
| Optional | Archive entries, recovery checkpoints and downloaded weather caches are excluded. Separate acquisition evidence is indexed in evidence/reproduction.json. |

The earlier inference ZIP passed CRC and matched 91 of 109 inference records. All 18 missing complete.json files are included here. The earlier ZIP alone lacks browser histories. The original Phase 8 transfer manifest is unchanged. The handoff is a runtime subset. For complete research reports and legacy paths in the root README use the matching Git checkout.

With the full reconstruction available, run python -B -m phase9.demo to generate the six fixtures, build the frontend and use python -B -m phase9.handoff to write a new archive from a clean, byte-matching checkout. The script refuses to overwrite an existing final ZIP. The source manifest covers new code and evidence separately. No multi-gigabyte transfer is generated.
