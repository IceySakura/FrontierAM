#!/bin/sh
# Usage: ./run.sh /absolute/input/input.npy /absolute/output/pred.npy
set -e
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SEED=1
exec python3 "$DIR/lrc.py" "$1" "$2"
