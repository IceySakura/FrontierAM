#!/bin/sh
set -eu
case "$#" in
  0) set -- /workspace/inputs/input.json /workspace/result/output.json ;;
  2) ;;
  *) echo "usage: run.sh [INPUT OUTPUT]" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python3 -B "$(dirname "$0")/reference.py" "$1" "$2"
