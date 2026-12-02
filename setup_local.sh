#!/usr/bin/env bash
# Voice Changer LITE - one-time setup for Linux + NVIDIA GPU (Python 3.10-3.12)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install --upgrade pip >/dev/null
echo "[1/4] PyTorch (CUDA 13.0 build)"
"$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu130
if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA 13 build cannot see the GPU (old driver?) - falling back to CUDA 12.6"
  "$PY" -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
fi
"$PY" -m pip install torchaudio   # 2.11+ works with any newer torch, does not pin it
echo "[2/4] lite requirements"
cd server
"$PY" -m pip install -r requirements-local.txt
"$PY" -m pip install --no-deps -r requirements-nodeps.txt
echo "[3/4] ContentVec embedder"
"$PY" prefetch_weights.py contentvec || true
echo "[4/4] GPU check"
"$PY" -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND (CPU mode)')"
echo "Done. Start with ./run_local.sh"
