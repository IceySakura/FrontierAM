#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec python3 "$(dirname -- "$0")/solve.py" "$@"
