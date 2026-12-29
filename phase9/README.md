# Phase 9 | Bay of Bengal historical replay

Run from repository root at the Phase 8 base af32dfdaab9eab908867c9f4518bd041e6671b06 plus phase9. See PROGRESS.md for acceptance evidence. No fitting or live service is authorized by these instructions.

**Final status — Level A.** See [final report](FINAL_REPORT.md), [guide](USER_GUIDE.md), [tested native setup](DEPLOYMENT.md), [verification](VERIFICATION.md) and [limits](LIMITATIONS.md). The newest acquisition evidence is a withheld mixed-source test. No production model is registered.

## Local deployment

The [compact handoff](HANDOFF.md) includes six histories, required inference artifacts and the built web application. The full archive enables 348 origins. Use [Deployment](DEPLOYMENT.md) to prepare a compatible Python base and build the UI when working from source.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/start.ps1
~~~

![Historical wave height and diagnostics](evidence/dashboard.png)

Visit http://127.0.0.1:8000/ and /docs. Select a historical fold, UTC anchor, model, lead, field and raw or adjusted view. Hover for nearest supported node. Colors scale to each selection independently. Direction uses a cyclic scale. GET /origins?fold=F1 lists accepted anchors. Example GET /forecast?fold=F1&issue=2023-12-31&model=pigt_v3&lead=3&target=sst&view=raw. Issue means last valid input day, never a measured release time.

## Source and evaluation evidence

See [the extended study](EXTENDED_ATMOSPHERIC_VALIDATION.md), [paired skill report](FORECAST_SKILL_ASSESSMENT.md), [Copernicus access](CMEMS_ACCESS_REPORT.md) and [production decision](PRODUCTION_READINESS.md). Source adapters run separately from the server. Only historical inputs from the benchmark or its six verified fixtures are enabled.

The [explicit publication list](github_publication.txt) excludes caches and research arrays. [Artifact inventory](evidence/inventory.csv) hashes those files except the inventory itself. [Reproduction manifest](evidence/reproduction.json) and [model registry](evidence/registry.json) identify the tested stack and historical weights. Run python -B -m phase9.inventory --verify to check the Phase 8 transfer set and regenerate the historical registry. Run python -B -m phase9.inventory after approved file changes to refresh the local list and checksums. Neither command stages files.

## Architecture and operating limits

- engine.py owns a fold and device per Engine, loads graph and scaler from the pinned transfer inventory, verifies weights before loading, caches by family and lead and reuses Phase 5 preprocessing and constructors. No mutation of Phase 8 device globals. Call p.seed_all(2) once at process startup as in verify.py. Use e = Engine("F1","cuda") then e.forecast("pigt_v3", **e.historical(["2023-12-31"])). Use batches of two for reference replay. Ridge always executes on CPU. CPU neural execution is diagnostic.
- For external physical arrays supply x float32 [B,7,12225,13], dates datetime64[D] [B,7] UTC oldest first, nodes in graph order, features per e.features and units per engine.UNITS. The caller must establish source units and UTC before conversion. Metadata checks cannot detect mislabeled values. Historical ingestion restricts origins to the benchmark. The low-level forecast method checks continuity and calendar but cannot establish as-of availability or prevent training overlap for arbitrary arrays.
- Each lead uses the same history. Seven linear channels invert target scaling. Direction uses sine/cosine and atan2 with last-heading fallback below norm 1e-6. Outputs include raw [B,L,12225,8], issue and valid dates, nodes, units and SHA-256 provenance. Training cutoffs are in PROGRESS.md.
- api.py serializes access, caches eight immutable historical selections by fold/model/day in RAM and serves web/dist. Restart on asset or code change to invalidate caches. /health exposes resource and cache counters. /status reports the dated source probe. /registry lists available research families. Monitor logged replay latency, raw violations, HTTP errors, GPU memory and disk. Alert on integrity failures and withhold output. Roll back by stopping the process and restarting a previously verified matching app and bundle. No public exposure without access controls, rate limits, readiness checks and load tests.
- web/main.tsx renders the actual latitude/longitude grid without external map tiles. test_engine.py and test_api.py cover the contract, policy and HTTP replay. verify.py tests fixtures and optionally two origins per fold. sweep.py compares every direct output using wrapped angle errors and original per-channel limits.

## Physical policy

Retain raw tensors. In a separate experimental preview floor negative wave heights and wind speeds at zero and report counts before and after across the request. This adds probability mass at zero and changes bias, skill and calm-wind interpretation. Never use preview scores as research scores. Negative current components are valid. Withhold preview for invalid direction, negative salinity, nonpositive pressure or nonfinite values. Encoders and research decoders may fail earlier on nonfinite data, in which case the request fails closed. No implicit substitution. Training extrema are review signals, not physical bounds. Calibrate regional and seasonal outlier alerts and compare abstention, persistence and constrained refits on independent observations before approving any fallback.
