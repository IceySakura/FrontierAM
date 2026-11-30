#!/bin/sh
# Continuum-limit estimation. Optional args: INPUT OUTPUT (defaults per spec).
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
IN=${1:-/workspace/inputs/input.json}
OUT=${2:-/workspace/result/output.json}
OUTDIR=$(dirname -- "$OUT")
mkdir -p "$OUTDIR" 2>/dev/null || true
PY=python3
if ! $PY -c "import numpy" >/dev/null 2>&1; then
  if [ -x /workspace/runtime/bin/python3 ]; then PY=/workspace/runtime/bin/python3; fi
fi
exec "$PY" "$HERE/solve.py" "$IN" "$OUT"
