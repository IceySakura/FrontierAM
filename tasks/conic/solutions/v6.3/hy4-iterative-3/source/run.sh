#!/bin/sh
# Offline conic solver entry point.
# Usage: ./run.sh --input INPUT.npz --output OUTPUT.npz
set -e
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
# HiGHS can emit low-level C++ diagnostics on stdout for extreme relaxations;
# results are delivered through the output file, so discard the log streams.
exec python3 -B "$DIR/solver.py" "$@" >/dev/null 2>&1
