# Atmospheric source and ingestion assessment

## Recommendation

Use NOAA GFS f000 for shadow evaluation. Keep ERA5 as the retrospective reference. The existing eighth target is **mean sea level pressure** in hPa. Surface pressure at actual elevation is a different physical field. Do not substitute PRES at ground level for PRMSL. A request for true surface pressure would require a changed training contract.

## Sources and issue time

| Source | Coverage, cadence and access | Evidence and limitations |
|---|---|---|
| [ERA5 single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) | Global 0.25°, hourly, CDS API with account and applicable dataset licence. Local 2022–24 subset at 00/06/12/18 UTC. | Preliminary availability about five days later, subject to revision. Local files used for comparison. |
| [NOAA GFS on AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) and [NCEP field inventory](https://www.nco.ncep.noaa.gov/pmb/products/gfs/gfs.t00z.pgrb2.0p25.f000.shtml) | Global 0.25° four cycles daily. Anonymous HTTPS S3 ranges with GRIB index. NOAA open dissemination terms, credit NOAA and identify processing. | Retrieved October 2024 historical analyses. HEAD requests for 26 Dec 2026 18 UTC and 27 Dec 12 UTC returned 200 with object modifications at 21:31:16 and 15:31:18 UTC respectively. Recent checks were headers only. Verify archive depth for the entire intended fitting period. |
| [ECMWF IFS Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) and [cycle schedule](https://www.ecmwf.int/en/forecasts/datasets/set-i) | Global 0.25° option, four cycles daily, GRIB and programmatic access, CC BY 4.0 with attribution and applicable terms. Investigate step-zero 10u, 10v and msl. | Documentation review only. Cycle-specific dissemination occurs hours after initialization. Open archive depth, exact step-zero completeness and receipt latency require verification. No paired bias estimate. |
| [CMEMS physics](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/description) and [waves](https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_WAV_001_027/description) | Global 1/12°, daily physics and three-hour waves. Nominal 12 UTC physics and 00/12 UTC waves update cycles. Authenticated [Marine Toolbox](https://toolbox-docs.marine.copernicus.eu/en/stable/usage/subset-usage.html), Marine licence and attribution. | Parsed real local NetCDF. Remote subset call and as-issued availability remain unverified. Products mix analyses and forecasts, requiring explicit vintage review. |

For all 28 historical GFS cycles, S3 Last-Modified lagged initialization by 3.529–3.629 hours. This is an object timestamp proxy, not an SLA or measured first publication. The last 18 UTC field was ordinarily present around 21:30 UTC by that proxy. Daily issuance must still wait until the UTC day ends and all ocean intervals and source receipts are complete. Compute usable lead from actual issue time. Withhold stale or unverifiable runs.

## Paired historical experiment

17–23 October 2024 inclusive, 28 six-hour cycles and 12,225 F3 nodes between 10–20°N and 80–90°E. The 85,575 node-days are spatially and temporally dependent. GFS minus ERA5 after Phase 5 preprocessing follows below. Direction uses shortest signed angular differences.

| Feature | Bias | MAE | 95th percentile absolute difference |
|---|---:|---:|---:|
| Wind speed (m/s) | +0.200 | 0.559 | 1.338 |
| Direction (degrees) | −2.454 | 14.911 | 46.893 |
| MSL pressure (hPa) | +0.063 | 0.165 | 0.402 |

No missing values in either cropped atmospheric source or daily result. Speed standard deviations were 2.636 GFS and 2.597 ERA5 m/s. Pressure standard deviations were 1.681 and 1.784 hPa. The ERA5 reconstruction matched the archived float32 fields exactly. Speed and pressure MAE correspond to approximately 0.22 and 0.042 F3 scaling units. These are descriptive differences from a single week. Test direction separately under calm conditions.

## Downstream sensitivity

One paired CUDA F3 PIGT replay for 23 October 2024 held the five ocean channels, static fields and calendar exactly equal. The following are spatial mean absolute differences between raw forecasts. No comparison against subsequent observations is implied.

| Lead | SST °C | Salinity 1e-3 | u m/s | v m/s | SWH m | Speed m/s | Direction ° | MSL hPa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .041 | .042 | .033 | .021 | .120 | .713 | 10.40 | .448 |
| 3 | .044 | .063 | .019 | .020 | .134 | .545 | 16.16 | .363 |
| 5 | .034 | .051 | .017 | .023 | .069 | .395 | 19.06 | .291 |
| 7 | .029 | .036 | .016 | .020 | .041 | .320 | 8.50 | .267 |

The substitution materially changes predictions. A single week cannot establish persistent bias, statistical significance or degraded skill. Evaluate vector calibration on separate periods and prefer production fitting with the actual atmospheric source if differences persist. Preserve all original fold scalers and checkpoints for baseline comparisons.

## Implementation and reproducibility

- gfs.py accepts aware UTC initialization at a synoptic slot, uses only f000, verifies zero step, grid orientation, valid time, units, field identity and missing values. It saves SHA-256, receipt and provider modification for each selected message. The 28-cycle temporary cache used about 82 MB, roughly 4.3 GB/year at the observed rate. Decode serially. A parallel trial terminated without a usable result.
- ingest.py accepts reviewed CMEMS dataset IDs, version and publication metadata. It records receipts and checksums. Reuse subset paths as the local ocean cache. Physics uses exact surface-layer grid matches. Wave fields are cast to float32 before interpolation as in Phase 5, then averaged over eight slots. This cast resolved a 4.77e-7 m discrepancy discovered during paired testing.
- Bilinearly interpolate 10 m east/north components in m/s before averaging speed magnitudes. Derive clockwise direction from north from the mean vector. Interpolate MSL in Pa, average and divide by 100. Assemble SST, salinity, u, v, SWH, speed, direction, MSL, bathymetry, latitude, longitude and calendar sine/cosine. Engine validation precedes fold scaling and circular expansion. Missing or unresolved inputs fail closed. No new imputation is approved.
- stage without asof is retrospective. With a UTC asof it requires a completed day and verified receipts by cutoff. A later download cannot serve as evidence of historical receipt. The staging function is separate from the public API. CMEMS publication is caller supplied and object mutation time is only a proxy. Neither proves authentic as-issued vintages.
- Use the Phase 8 CPU environment with NetCDF support and ecCodes 2.51.0. Run python -B -m phase9.overlap then python -B -m unittest phase9.test_ingest. All four tests passed including exact ocean reconstruction, missing and future rejection and complete [1,7,12225,13] construction. A NumPy binary-size warning occurred during NetCDF import. Rebuild and test a locked clean environment before deployment. The remote download function additionally requires copernicusmarine.
- To repeat the sensitivity check, run the following from the repository root with the CPU dependencies available and a separate CUDA environment.

~~~powershell
.venv\Scripts\python.exe -B -c "from phase9.test_ingest import *; data,_=stage(Engine('F3','cpu'),'2024-10-23',paths,cache); np.save(cache/'paired.npy',data['x'])"
.venv_cuda\Scripts\python.exe -B -m phase9.sensitivity "$env:TEMP/pigt9weather/paired.npy"
~~~

The temporary weather cache and paired tensor are outside Git. No upstream data or credentials are embedded in application files.
