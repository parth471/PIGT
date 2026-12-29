# Verification record

Run date 29 December 2026 UTC, 30 December local. Phase 8 base af32dfdaab9eab908867c9f4518bd041e6671b06. All commands start at repository root. Use the dedicated environment after [setup](DEPLOYMENT.md). Install the frontend development dependencies and Chrome for browser testing. The separate ingestion environment requires the Phase 8 CPU stack, NetCDF support and ecCodes 2.51.0. The original ingestion test used a local ecCodes overlay. It needs the October pilot cache. Full verification needs the external reproduction assets.

~~~powershell
.venv_phase9\Scripts\python -B -m src.models.phase8_release --inference
.venv_phase9\Scripts\python -B -m phase9.verify --device cuda --full
.venv_phase9\Scripts\python -B -m phase9.inventory --verify
.venv_phase9\Scripts\python -B -m phase9.sweep
.venv_phase9\Scripts\python -B -m unittest phase9.test_operations phase9.test_api phase9.test_engine
.venv\Scripts\python -B -m unittest phase9.test_ingest
.venv_phase9\Scripts\python -B -m phase9.browser_test
~~~

| Check | Result |
|---|---|
| Release | 144 inference/code records passed. The original no-argument publication checker stops at its branch/base assertion. Verified all 471 transfer rows by size and SHA-256 separately plus engine manifest pin. |
| Direct fixtures | 12/12 passed, maximum error zero. First two origins for every fold and family also exact. |
| [Full replay](evidence/sweep.txt) | 115 + 117 + 116 origins, all 3 families and 4 leads. Maximum wrapped error zero. |
| CPU direct | 8/12 passed. Ridge exact. STGCN direct passed. PIGT failed all leads even with deterministic algorithms and MKLDNN disabled. T+5 direction reached about 0.01013° against 0.002° tolerance in the latter test. |
| Python | 12 engine/API/operations and four ingestion tests passed. Coverage includes concurrent requests, cache reuse and corruption, timeout retry, duplicate query rejection, late receipt, missing slots, malformed inputs and physical screening. |
| Frontend | Strict TypeScript and Vite 6.4.3 production build passed with Node 24. Browser automation passed on Chrome 159.0.8154.113. See [output](evidence/browser.txt). |
| Native service | Startup, health, F3 PIGT replay, cache repeat and clean shutdown passed. HTTP plus PowerShell parsing took 1.623 s cold and 0.189 s warm on one 12,225-node request. Initial RSS 671,416,320 bytes. |
| Recent input probe | All five ocean channels and 28 atmospheric cycles acquired. CUDA four-lead research inference completed. Issuance withheld. |
| Container and production | Docker absent. No production training, independent field validation, deployment or public exposure. |

The browser rerun caught a delayed aborted response on the deliberately injected 503. The client now consumes the error body before presenting Retry. The subsequent runs passed including narrow viewport, disabled operational mode and hiding the map in current-data mode.

## Closure verification

All 16 tests, direct CUDA checks, the full 348-origin exact sweep, TypeScript, production build, desktop and mobile browser interactions, native startup and shutdown passed. The extracted preview had no daily.npy. It passed 12 direct fixture checks and all 72 selections across six dates, three families and four leads. A separate development Playwright harness exercised the extracted server. Dependencies for test automation are excluded from the ZIP. The API environment was freshly installed over the existing scientific stack. A fresh scientific stack and Docker were not tested.
