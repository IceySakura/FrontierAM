#!/bin/sh
# Continuum estimation: reads /workspace/inputs/input.json, writes /workspace/result/output.json.
# Optional arguments: run.sh [INPUT [OUTPUT]]  (used by the local self-check only).
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PY=python3
if [ -x /workspace/runtime/bin/python3 ]; then
  PY=/workspace/runtime/bin/python3
fi
exec "$PY" "$HERE/solve.py" "$@"
