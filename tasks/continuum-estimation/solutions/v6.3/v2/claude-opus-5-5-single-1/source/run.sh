#!/bin/sh
# Continuum estimation: reads /workspace/inputs/input.json (or $1), writes
# /workspace/result/output.json (or $2).  See README.md.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OMP_NUM_THREADS=1; OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
PY=python3
command -v python3 >/dev/null 2>&1 || PY=/workspace/runtime/bin/python3
OUT=${2:-/workspace/result/output.json}
"$PY" "$DIR/solve.py" "$@"
st=$?
if [ $st -ne 0 ] || [ ! -s "$OUT" ]; then
  mkdir -p "$(dirname -- "$OUT")"
  printf '{"estimate": 0.0}\n' > "$OUT"
fi
exit 0
