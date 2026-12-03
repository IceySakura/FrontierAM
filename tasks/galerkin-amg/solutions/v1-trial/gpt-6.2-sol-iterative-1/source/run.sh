#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
here="$(dirname "$(readlink -f "$0")")"
exec python3 "$here/solve.py" "$1" "$2"
