@echo off
rem Usage:  run_local.bat            (keeps the settings you saved in the UI)
rem         run_local.bat balanced   (force a preset: lowend / balanced / quality)
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup_local.bat first.
  pause & exit /b 1
)
set PRESET_ARG=
if not "%~1"=="" set PRESET_ARG=--preset %~1
cd server
echo Opening http://127.0.0.1:18888/ in your browser in a few seconds ...
start "" /b cmd /c "ping -n 11 127.0.0.1 >nul & start http://127.0.0.1:18888/"
"%~dp0.venv\Scripts\python.exe" Okada.py -p 18888 %PRESET_ARG%
pause
