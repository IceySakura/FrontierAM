#!/bin/sh
# Long-run covariance estimation from one trajectory.
# Usage: ./run.sh /absolute/input.npy /absolute/output.npy
DIR="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python3 -O "$DIR/run.py" "$1" "$2"
