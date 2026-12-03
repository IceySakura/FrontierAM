#!/bin/sh
set -eu

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

INPUT=${1:-/workspace/inputs/input.json}
OUTPUT=${2:-/workspace/result/output.json}
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -x /workspace/runtime/bin/python3 ]; then
    PY=/workspace/runtime/bin/python3
else
    PY=python3
fi
exec "$PY" "$DIR/solver.py" "$INPUT" "$OUTPUT"
