$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path "phase9/web/dist/index.html")) { throw "Build phase9/web before starting" }
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
.venv_phase9\Scripts\python.exe -B -m phase9.serve
exit $LASTEXITCODE
