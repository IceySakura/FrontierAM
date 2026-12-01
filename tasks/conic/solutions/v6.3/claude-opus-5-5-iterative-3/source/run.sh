#!/bin/sh
DIR="$(cd "$(dirname "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPYCACHEPREFIX="$DIR/pycache"
exec python3 "$DIR/main.py" "$@"
