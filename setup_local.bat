@echo off
rem ======================================================================
rem  Voice Changer LITE - one-time setup for Windows + NVIDIA GPU
rem  (tested target: RTX 3050 6 GB; works for RTX 20xx/30xx/40xx/50xx)
rem  Needs Python 3.10-3.12 from python.org ("Add python.exe to PATH" ticked)
rem ======================================================================
setlocal
cd /d "%~dp0"

where python >nul 2>nul || (
  echo Python was not found. Install Python 3.12 from python.org and tick "Add python.exe to PATH".
  pause & exit /b 1
)

if not exist .venv\Scripts\python.exe (
  echo [1/5] Creating a virtual environment in .venv ...
  python -m venv .venv || (pause & exit /b 1)
)
set PY=%~dp0.venv\Scripts\python.exe
"%PY%" -m pip install --upgrade pip >nul

echo [2/5] Installing PyTorch (CUDA 13.0 build) ...
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu130 || (pause & exit /b 1)
"%PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo CUDA 13 build cannot see your GPU - usually an older NVIDIA driver.
  echo Falling back to the CUDA 12.6 build, which supports older drivers ...
  "%PY%" -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126 || (pause & exit /b 1)
)
rem torchaudio 2.11+ works with any newer torch and does not pin it
"%PY%" -m pip install torchaudio || (pause & exit /b 1)

echo [3/5] Installing the lite requirements ...
cd server
"%PY%" -m pip install -r requirements-local.txt || (pause & exit /b 1)
"%PY%" -m pip install --no-deps -r requirements-nodeps.txt || (pause & exit /b 1)

echo [4/5] Downloading the ContentVec embedder (~360 MB, once) ...
"%PY%" prefetch_weights.py contentvec

echo [5/5] Checking the GPU ...
"%PY%" -c "import torch; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND - will run on CPU (update your NVIDIA driver)'); print('fp16:', ok and torch.cuda.get_device_capability(0)[0] >= 7)"

echo.
echo Done. Start the voice changer with run_local.bat
pause
