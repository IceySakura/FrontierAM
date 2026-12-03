#!/bin/sh
# Usage: run.sh [INPUT [OUTPUT]]  (defaults: /workspace/inputs/input.json -> /workspace/result/output.json)
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS PYTHONDONTWRITEBYTECODE
exec python3 "$HERE/solve.py" "$@"
