#!/usr/bin/env bash
# Rebuild client/demo/dist-lite from client/demo/dist (run from the repo root).
#
# The shipped dist/index.js is a webpack *development* build ("eval" devtool):
# every module is wrapped in eval("<source as a JSON string>"). This script
#   1. inlines those strings back into normal code (tools/deeval.py), then
#   2. minifies the result with esbuild (no re-bundling, no source needed).
# Needs: python3, and esbuild (npx downloads it if it is not installed).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist-lite && cp -a dist dist-lite
python3 tools/deeval.py dist/index.js dist-lite/index.deeval.js
npx --yes esbuild@0.28 dist-lite/index.deeval.js --minify --charset=utf8 --legal-comments=none --log-level=warning --outfile=dist-lite/index.js
rm dist-lite/index.deeval.js
rm -f dist-lite/index.js.gz
ls -la dist/index.js dist-lite/index.js
