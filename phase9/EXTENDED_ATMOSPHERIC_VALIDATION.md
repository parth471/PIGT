# Extended atmospheric validation

The original 17–23 October 2024 pilot remains separate in [LIVE_DATA_ASSESSMENT.md](LIVE_DATA_ASSESSMENT.md). This extension samples three seven-day input histories in each of four seasonal groups. The origins are 14 January, 4 and 25 February, 17 March, 21 April, 26 May, 23 June, 21 July, 24 August, 9 October, 29 November and 22 December 2024. Selection covers quiet and storm periods without optimizing model scores. The May and November weeks overlap [IMD's Remal bulletin](https://mausam.imd.gov.in/backend/assets/cyclone_pdf/16__National_Bulletin_No__16-20240526_0900.pdf) and [IMD's Fengal bulletin](https://mausam.imd.gov.in/backend/assets/cyclone_pdf/24__National_Bulletin_No_24-29Nov2024_1730IST.pdf). They are event-period samples. Remal's center was already north of the grid at one reported time.

NOAA GFS 0.25° f000 only, 00/06/12/18 UTC. Three GRIB messages per cycle from [NOAA's archive](https://registry.opendata.aws/noaa-gfs-bdp-pds/). Decode one message at a time, crop to 41 × 41 points, interpolate components before computing average speed and meteorological heading from the mean vector. Use PRMSL in Pa divided by 100. The ERA5 counterpart was independently reconstructed and matched the archive exactly. All error signs are GFS minus ERA5, wrapped into [−180°,180°) for heading. The physical histories enter the same fold-specific scaler.

Each cell reports bias / MAE / RMSE. Heading errors use degrees.

| Season | Speed, m/s | Direction, ° | MSL, hPa |
|---|---|---|---|
| Winter | +0.223 / 0.402 / 0.516 | −3.729 / 7.179 / 11.852 | −0.069 / 0.174 / 0.216 |
| Pre-monsoon | +0.160 / 0.534 / 0.747 | −2.218 / 11.035 / 19.958 | +0.221 / 0.289 / 0.345 |
| Southwest monsoon | +0.057 / 0.594 / 0.812 | −0.201 / 4.619 / 7.137 | −0.025 / 0.255 / 0.319 |
| Post-monsoon | +0.221 / 0.612 / 0.834 | −3.003 / 8.744 / 14.961 | −0.145 / 0.247 / 0.311 |

Speed bias was positive in all four strata. Near-zero overall pressure bias (−0.004 hPa) masks a seasonal reversal. The largest direction MAE occurred before the monsoon. These results do not establish a transferable calibration.

[Per-week and quadrant statistics](evidence/atmosphere.csv) include bias, MAE, RMSE, median, p95 and p99 absolute errors, valid counts and source spreads. Heading spread uses circular variance. Other spreads are standard deviations. Quadrants split at 15° N and 85° E. [Seasonal summaries](evidence/seasonal.csv) pool equal-size weeks. [Source manifest](evidence/gfs.json) retains valid times, index and file URLs, byte ranges, product, ETag, SHA-256, object modification and receipt. Product paths identify the resolution and forecast step. An internal model release and exact first-publication time are unavailable. [Reference evidence](evidence/reference.json) records local file hashes and missing vintage metadata.

All 336 cycles and 1,008 messages were available. No missing atmospheric values on the cropped grids or 1,026,900 paired node-days. Object modifications lagged initialization by 3.456–5.203 hours. The selected archive and receipts occupied 977,918,882 bytes. No complete global forecast file was downloaded.

## Repeat in a separate copy

Run from the repository root. The measurements use the CPU NetCDF environment and ecCodes 2.51.0 in both environments. The paired evaluation uses CUDA. Keep the service overlay off the acquisition path.

~~~powershell
.venv\Scripts\python -B -m phase9.collect
.venv\Scripts\python -B -m phase9.reference
.venv_cuda\Scripts\python -B -m phase9.study
.venv_cuda\Scripts\python -B -m phase9.summarize
~~~

PIGT_WEATHER overrides the default temporary cache. Keep a single collector per cache. Retries resume at cycle granularity and skip completed verified ranges. The safety budget limits the cache to 420 cycle directories and stops fresh transfers below 2 GB free. No automatic deletion. The study requires all cycles locally. It refuses incomplete windows.
