# Phase 8 release and Phase 9 transfer

Use branch [parth_phase8](https://github.com/parth471/PIGT/tree/parth_phase8) and **PIGT_Phase8_Phase9_Inference_Handoff.zip**. The README in the ZIP pins the exact published revision and includes the archive payload checksums in a separate SHA256SUMS file. Confirm the ZIP digest through the sender before extraction. This guide supersedes the pre-publication wording in the frozen Phase 8 reports. The archive is separate from GitHub.

## Publication scope

[github_publication.txt](github_publication.txt) is the complete release allowlist. It retains the 92 paths from [publication_allowlist.txt](publication_allowlist.txt) byte for byte and adds six paths. They are this guide, the expanded allowlist itself, research_transfer.csv, scripts/phase8_transfer.py, the Phase 7 audit report and its discrepancy register. The original 472-entry inventory and 92-path manifest describe the accepted research snapshot. They remain unchanged. Additional release files are covered by the Git commit. Conventional Git checkout conversion can change bytes. Use the checkout instructions below.

## Phase 7 corrections

The [audit](../phase7_audit/PHASE7_AUDIT_REPORT.md) concluded PARTIAL PASS. The original report was unavailable. The [corrections](../phase7_audit/report_discrepancies.csv) can be checked against [the published monthly rows](../phase7_reproducibility/tables/monthly_regional_metrics.csv) by filtering region Domain and comparing unrounded values.

- PIGT won **9 of 12 months** for wave-height MAE against Persistence. Exceptions were July, August and December. RMSE exceptions were July, November and December.
- For current-direction MAE PIGT won 11 months, STGCN 12. June values were 5.587900° for PIGT, 5.560275° for Persistence and 5.481840° for STGCN. The claim of two year-round winners was incorrect.

## Clean Windows checkout and compact inference

Start from an empty parent directory in PowerShell with Git and Python 3.10 installed. A filtered clone and sparse checkout avoid downloading old datasets. Keep automatic newline conversion disabled for this clone. Two historical code files were hashed with CRLF. Set local checkout attributes before the first checkout. These settings apply to this clone only.

~~~powershell
$env:GIT_LFS_SKIP_SMUDGE = '1' # current checkout session only
git clone --filter=blob:none --no-checkout --single-branch --branch parth_phase8 -c core.autocrlf=false https://github.com/parth471/PIGT.git
Set-Location PIGT
Add-Content -LiteralPath .git/info/attributes -Encoding ascii -Value @('src/models/phase3_baselines.py text eol=crlf','src/models/pigt_v2.py text eol=crlf')
git sparse-checkout set src scripts tests results/phase8_multiday_forecasting results/phase7_audit
git checkout parth_phase8
git rev-parse HEAD
~~~

Match HEAD to the exact commit in the ZIP README. If the branch has advanced, check out that commit in this fresh clone before proceeding. Place the ZIP outside the repository, for example in the parent directory. Extract it at the repository root and preserve paths. The included PHASE9_HANDOFF.md is identical to the checkout. Skip that existing copy. A Python extraction command that verifies every member and refuses differing existing files is included in the ZIP README.

~~~powershell
py -3.10 -B scripts/phase8_transfer.py --inference
py -3.10 -m venv .venv_cuda
.venv_cuda\Scripts\python.exe -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
.venv_cuda\Scripts\python.exe -m pip install -r results/phase8_multiday_forecasting/environment_cuda.txt
.venv_cuda\Scripts\python.exe -B -m src.models.phase8_release --inference
.venv_cuda\Scripts\python.exe -B -m src.models.phase8_examples --device cuda
~~~

Use Python 3.10.11 and a compatible CUDA driver. The commands target the recorded Windows environment. Wheel availability and a second machine have not been tested. If installing fails, obtain the matching trusted wheel cache from the source machine. Do not substitute unverified builds for acceptance testing. The [technical handoff](PHASE9_HANDOFF.md) specifies tensors, units, checkpoints, input processing and acceptance tests. Research models require production fitting decisions, physical checks and validation on a fresh operationally timed period. All 28 local CUDA cases matched. Eleven CPU cases failed the original limits. No tolerances changed.

## Separate research transfer

The [research inventory](research_transfer.csv) contains all 262 remaining external paths, sizes and SHA-256 values. The 147 reproduction files total 5,388,633,150 bytes. The optional 115 evidence and archive files total 17,231,255 bytes. These are separate from the 91 compact inference assets. For full historical hash verification include every optional file. The base checkout and publication files come from Git. For full research use add the Phase 5 and 6 report paths below to the sparse checkout. Keep the original raw-source acquisition and data licensing arrangements separate.

Use an access-controlled drive with at least 6 GB free or a private synchronized directory on another volume. Preserve repository paths and binary content. The helper verifies every source and destination and refuses conflicting files. Omit --with-archive on both ends to transfer only the 147 reproduction files. Inspect optional logs and local cache metadata before sharing. Do not run the example restore into the original low-space source workspace.

~~~powershell
# Source repository. Replace E: with the external volume.
py -3.10 -B scripts/phase8_transfer.py --copy-to E:\PIGT-research --with-archive
# Receiving repository after the compact bundle, with sufficient free space.
git sparse-checkout add results/phase5_temporal_generalization results/phase6_spatial_extremes
py -3.10 -B scripts/phase8_transfer.py --source E:\PIGT-research --copy-to . --with-archive
py -3.10 -B scripts/phase8_transfer.py --with-archive
.venv_cuda\Scripts\python.exe -B -m src.models.phase8_verify --check
~~~

The final full check requires all 472 snapshot files. Do not regenerate the manifest on the receiving machine. Retain the original inventory as the verification reference.

