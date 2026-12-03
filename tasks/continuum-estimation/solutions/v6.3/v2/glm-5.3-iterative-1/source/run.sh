#!/bin/sh
# Continuum-limit estimation from positive discretization levels.
#
# Usage:  run.sh [INPUT [OUTPUT]]
#   no arguments  ->  /workspace/inputs/input.json -> /workspace/result/output.json
#
# Single-threaded, offline, no network.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

# keep the numerical libraries single-threaded (one CPU is available)
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS
export PYTHONHASHSEED=0

# pick an interpreter that actually has the numerical runtime
PY=""
for cand in python3 /workspace/runtime/bin/python3 /usr/bin/python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c 'import numpy, scipy' >/dev/null 2>&1; then
            PY="$cand"
            break
        fi
    fi
done
[ -n "$PY" ] || PY=python3

IN=/workspace/inputs/input.json
OUT=/workspace/result/output.json
if [ "$#" -ge 1 ]; then IN=$1; fi
if [ "$#" -ge 2 ]; then OUT=$2; fi

exec "$PY" "$DIR/solve.py" "$IN" "$OUT"
