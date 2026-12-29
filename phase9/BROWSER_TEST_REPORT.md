# Historical dashboard browser acceptance

Tested on parth_phase9 with headless installed Chrome 159.0.8154.113, Playwright Core 1.56.1, Node 24, a strict TypeScript/Vite build and the real single-worker CUDA FastAPI server at 127.0.0.1:8099. The server served the frontend and API on the same origin and was shut down after testing.

| Check | Observed result |
|---|---|
| Load and render | App and bundle loaded. Canvas contained 305,625 painted pixels, exactly 12,225 five-by-five cells. |
| Navigation | F1 → F2 → F3, issue 2024-10-23, PIGT → STGCN → Ridge → PIGT and leads 1, 3, 7, 1, 5 passed. |
| Fields | SST loaded by default. Selected salinity, both current components, wind speed, direction, pressure and wave height. Responses contained 12,225 values and the displayed valid date matched. |
| Node inspection | Pointer movement changed the nearest-node readout. |
| Diagnostics | F3 PIGT reported 166 negative waves and 14 negative speeds across all four leads for the selected issue. Expanded the panel and checked the wave count. |
| Preview | Raw T+5 minimum was −1.19881475 m. All adjusted cells matched max(0, raw). Returning to raw recovered every original value. |
| Failure and recovery | Intercepted one forecast with HTTP 503 after observing the loading state. The map disappeared, an alert appeared and Retry recovered through a real successful request. |
| Invalid requests | Unsupported lead, date, target, model and production fold each produced HTTP 422 from the real API. |
| Browser and API | No unexpected console errors, uncaught page exceptions or failed requests in the final test. The 503 was deliberately injected at browser level. No real server crash was induced. |

The first run exposed a favicon 404, fixed with an inline icon link. Added accessible loading and error states and a Retry button because the original error state had no direct recovery action. Corrected the test's nested-label selection and isolated the expected failed request during fault injection.

## Repeat

Use the environments in README.md with Google Chrome installed. From the repository root run npm.cmd --prefix phase9/web ci and npm.cmd --prefix phase9/web run build. Launch .venv_phase9\Scripts\python.exe -B -m uvicorn phase9.api:app --host 127.0.0.1 --port 8099 and run node phase9/web/browser.mjs from another shell. PIGT_URL can override the base address.

This is one desktop Chromium workflow. Pixel coverage and interaction were checked programmatically. Cross-browser, mobile, accessibility audits and sustained concurrency remain open.

## Final rerun

The updated build passed the same real-server checks, error recovery and a 390 by 844 viewport check for the current-data status page. Experimental mode hides the historical map. The operational control is disabled. The isolated test server stopped after the test. See [raw run output](evidence/browser.txt).
