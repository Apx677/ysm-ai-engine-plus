@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\ysm-package.exe" (
    python -X utf8 bootstrap.py || goto failed
)
set "YSM_FALLBACK="
".venv\Scripts\python.exe" -X utf8 examples\skull_hoodie_girl\run_all.py
if errorlevel 1 goto failed
echo See examples\skull_hoodie_girl\out and renders.
pause
exit /b 0
:failed
pause
exit /b 1
