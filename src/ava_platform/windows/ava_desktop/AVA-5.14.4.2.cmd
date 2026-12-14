@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if /i "%~1"=="--check" (
  python -B -X utf8 desktop\glass.py --check
  exit /b
)
where pythonw.exe >nul 2>nul
if errorlevel 1 (
  python -B -X utf8 desktop\glass.py
  if errorlevel 1 pause
  exit /b
)
start "" pythonw.exe -B -X utf8 desktop\glass.py
