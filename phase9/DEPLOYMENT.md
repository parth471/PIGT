# Private deployment

## Tested Windows procedure

The handoff includes the built web application. For a source checkout with the research assets, use Node 24 and run `npm.cmd --prefix phase9/web ci` followed by `npm.cmd --prefix phase9/web run build`. These invoke strict TypeScript checking and Vite. The verification machine ran the corresponding local Node binaries directly. No Node service is needed after build.

Use Python 3.10.11 with the Phase 8 scientific packages and CUDA PyTorch 2.13.0+cu130. Run from the extracted root. If .venv_cuda is present in the root, omit the BasePython argument. Otherwise substitute the actual location of the compatible interpreter below.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/setup.ps1 -BasePython "D:\research\.venv_cuda\Scripts\python.exe"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/start.ps1
~~~

The one-time setup creates .venv_phase9 and installs only api.lock into it. A local .pth file links the existing scientific site-packages. This tested overlay requires the base to remain in place. It does not change that base or use temporary dependency folders. Keep environments out of transfers. The server clears inherited PYTHONPATH. Visit http://127.0.0.1:8000/ and http://127.0.0.1:8000/docs. Stop with Ctrl+C or in a second shell run the following.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/stop.ps1
~~~

Use a single trusted local instance. A stale phase9/.stop signal prevents startup. Inspect running processes first.

## Fresh machine without a scientific environment

The following installation is documented from the pinned snapshot. A full fresh PyTorch installation was not tested because it would duplicate the existing CUDA stack with only about 3.6 GB free. Use a machine with adequate storage, Python 3.10, compatible NVIDIA drivers and a trusted package source. Confirm version availability on the target platform.

~~~powershell
py -3.10 -m venv .venv_cuda
.venv_cuda\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r results/phase8_multiday_forecasting/environment_cuda.txt
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/setup.ps1
.venv_phase9\Scripts\python.exe -B -m phase9.verify --device cuda
powershell.exe -NoProfile -ExecutionPolicy Bypass -File phase9/start.ps1
~~~

For Ridge-only operation set $env:PIGT_DEVICE="cpu" before launch. All neural routes require CUDA. Use the same origin for UI and API. No cross-origin permission is granted. Avoid external proxies and public binding.

## Container recipe, untested

Docker was absent on the test machine. On another host with GPU container support, sufficient disk and compatible wheels, use docker compose -f phase9/compose.yaml up --build and docker compose -f phase9/compose.yaml down. Review platform-specific pins before installation. Only the Phase 9 directory enters build context. Mount code and research assets read-only. Serve one process and publish only to host loopback. The persistent volume is for source staging, separate from the eight-entry memory cache. No provider credentials or acquisition jobs enter this image.

## Monitoring and recovery

Inspect /health for resident bytes, disk, allocated CUDA bytes, busy state and cache statistics. Check /status for the recorded acquisition test and increasing age. These are snapshots, with no continuous upstream poller. HTTP logs include status codes and elapsed seconds. Successful replays include physical counts. Track 409, 503 and 504 responses. The five-second lock wait and 60-second response deadline do not preempt an active CUDA kernel. Stop and inspect failures before restarting. Withhold issuance on any missing or revised source, model mismatch, invalid field or stale lead. Retain the last verified archive separately. Restart on an asset change and rerun verification. No unattended alert delivery or failover has been commissioned.
