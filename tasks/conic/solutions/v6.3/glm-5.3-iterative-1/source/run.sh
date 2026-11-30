#!/bin/sh
# Conic solver entry point.
# Usage: run.sh --input INPUT.npz --output OUTPUT.npz
DIR=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
exec python3 "$DIR/src/conic.py" "$@"
