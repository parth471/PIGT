param([string]$BasePython=".venv_cuda\Scripts\python.exe")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$base = (Resolve-Path $BasePython).Path
$site = ".venv_phase9\Lib\site-packages"
if ((Test-Path ".venv_phase9") -and -not (Test-Path ".venv_phase9/pyvenv.cfg")) { throw "Environment already exists. Use start.ps1 or a fresh checkout." }
& $base -I -c "import sys,torch,numpy; assert sys.version_info[:2]==(3,10); print(torch.__version__, numpy.__version__)"
if ($LASTEXITCODE) { throw "Need Python 3.10 with the Phase 8 scientific stack" }
if (!(Test-Path ".venv_phase9/pyvenv.cfg")) { & $base -I -m venv --without-pip .venv_phase9 }
if ($LASTEXITCODE) { throw "venv failed" }
& $base -I -m pip install --disable-pip-version-check --no-cache-dir --target $site -r phase9/api.lock
if ($LASTEXITCODE) { throw "API installation failed" }
& $base -I -c "import sysconfig,pathlib; pathlib.Path(r'$site/base_science.pth').write_text(sysconfig.get_path('purelib')+'\n')"
if ($LASTEXITCODE) { throw "Base link failed" }
.venv_phase9\Scripts\python.exe -I -c "import fastapi,uvicorn,torch,numpy,scipy,pandas,xarray,psutil;print(fastapi.__version__,torch.__version__)"
exit $LASTEXITCODE
