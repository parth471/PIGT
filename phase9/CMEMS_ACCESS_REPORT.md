# Copernicus Marine acquisition

Saved credentials passed the official Toolbox 2.4.1 login check on 29 December 2026 UTC. All five regional variables were retrieved. See [request specifications, subset hashes and native catalog](evidence/marine.json). Data credit goes to E.U. Copernicus Marine Service. No global files were fetched. The file catalog used get with dry_run enabled.

| Dataset | Version | Selection |
|---|---|---|
| cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m | 202406 | thetao, degrees_C |
| cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m | 202406 | so, 1e-3 |
| cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m | 202406 | uo and vo, m s-1 |
| cmems_mod_glo_wav_anfc_0.083deg_PT3H-i | 202411 | VHM0, m |

Physics used default versions verified against the catalog after acquisition. The initial response object lacked a version attribute. The adapter now resolves and pins the catalog version before a new request. Receipt times use local file completion times. Physics files are daily means at the approximately 0.494025 m layer. Temperature is surface-layer potential temperature, the historical SST proxy. Requested bounds were 79.9–90.1° E and 9.9–20.1° N. The code matches physics coordinates at graph nodes and interpolates wave heights before taking the mean of eight three-hour slots. All seven days from 20 through 26 December 2026 passed the unit, depth, slot and grid checks. Zero missing node-days for each ocean channel.

Stable wave acquisition repeatedly returned DatasetUpdating. An isolated wave probe allowed reading during the update for contract testing only. This snapshot cannot be promoted. The [native physics catalog](evidence/marine.json) shows nwct for 20–22 December and fcst for 23–26 December. No evidence binds the subset to an immutable analysis-only vintage. File modification times and catalog checks do not prove first publication. Even a history ending on the 22nd would have reached T+7 by the time of retrieval on the 29th under the UTC midnight convention. No forecast issued.

The final NOAA message arrived at 18:39:36 UTC on 29 December. The wave probe completed at 18:41:35 UTC. At that earliest possible joint receipt, the T+1 and T+3 valid days had begun. T+5 and T+7 would have had only about 29.3 and 77.3 hours until the start of their UTC days. These are upper bounds on hypothetical lead, not actual issue times. The [atmospheric receipt ledger](evidence/recent_gfs.json) records all recent cycles.

The [recent test](evidence/recent.json) used all 28 NOAA cycles and the real subsets for a diagnostic F3 PIGT CUDA forward pass. All four leads passed range checks. No subsequent independent accuracy claim is possible.

## Access and repeat

Create a free [Marine account](https://data.marine.copernicus.eu/register), confirm the registration and review the [Toolbox setup](https://toolbox-docs.marine.copernicus.eu/en/stable/installation.html). In a private terminal use the interactive prompt below. Never put a password in command arguments or repository files.

~~~powershell
.venv\Scripts\copernicusmarine.exe login
.venv\Scripts\python.exe -B -m phase9.catalog
.venv\Scripts\python.exe -B -m phase9.marine 2026-12-26
.venv\Scripts\python.exe -B -m phase9.collect 2026-12-26
~~~

The catalog query is specific to this experiment. For the separate diagnostic wave path append --probe to the marine command. With ecCodes available in the CPU environment use the following commands. A repeat may encounter revised products. Preserve old snapshots and run from a separate workspace with new PIGT_MARINE and PIGT_WEATHER directories for a new vintage.

~~~powershell
.venv\Scripts\python.exe -B -m phase9.recent 2026-12-26 --probe
.venv_cuda\Scripts\python.exe -B -m phase9.recent 2026-12-26 --cuda
~~~

The snapshots have unknown publication times. The as-of path requires reviewed analysis receipts with external publication evidence and completed intervals. These cannot be inferred from the product name. Receipt review remains manual.
