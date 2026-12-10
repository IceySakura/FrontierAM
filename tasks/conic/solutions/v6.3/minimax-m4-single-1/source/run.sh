#!/bin/sh
# Entry point: ./run.sh --input INPUT_PATH --output OUTPUT_PATH
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
DIR=$(dirname "$0")
exec python3 "$DIR/solver.py" "$@"
