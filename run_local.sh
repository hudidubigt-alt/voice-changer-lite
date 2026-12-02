#!/usr/bin/env bash
# ./run_local.sh            keep saved UI settings
# ./run_local.sh balanced   force a preset (lowend | balanced | quality)
set -euo pipefail
cd "$(dirname "$0")/server"
ARGS=()
[ $# -ge 1 ] && ARGS+=(--preset "$1")
echo "Open http://127.0.0.1:18888/"
exec ../.venv/bin/python Okada.py -p 18888 "${ARGS[@]}"
