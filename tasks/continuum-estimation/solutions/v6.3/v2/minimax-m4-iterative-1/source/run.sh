#!/bin/sh
# Continuum estimation: run.sh [INPUT [OUTPUT]]
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
IN=${1:-/workspace/inputs/input.json}
OUT=${2:-/workspace/result/output.json}
if [ -x /workspace/runtime/bin/python3 ]; then PY=/workspace/runtime/bin/python3; else PY=python3; fi
exec "$PY" "$HERE/estimate.py" "$IN" "$OUT"
