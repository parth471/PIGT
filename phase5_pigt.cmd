@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m src.models.phase5_pigt_queue %*
exit /b %errorlevel%
