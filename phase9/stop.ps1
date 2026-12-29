$ErrorActionPreference = "Stop"
$health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 5
if ($health.scope -ne "historical") { throw "Unexpected service" }
New-Item -ItemType File -Path (Join-Path $PSScriptRoot ".stop") | Out-Null
