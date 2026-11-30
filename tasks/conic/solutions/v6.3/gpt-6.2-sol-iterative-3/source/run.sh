#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset CONIC_NATIVE_TIME CONIC_PRE_TIME
base=$(dirname "$0")
exec "$base/conic_driver" --fallback "$base/solver.py" "$@"
