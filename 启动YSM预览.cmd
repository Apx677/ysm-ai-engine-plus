@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\ysm-viewer.exe" (
    python -X utf8 bootstrap.py || goto failed
)
set "PYTHONUTF8=1"
".venv\Scripts\ysm-viewer.exe" --host 127.0.0.1 --port 0 %*
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
