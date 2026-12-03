#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ ! -f "$HERE/native.so" ] && command -v g++ > /dev/null 2>&1; then
    if g++ -std=c++17 -O3 -fPIC -shared "$HERE/native.cpp" -o "$HERE/native.tmp.so"; then
        mv "$HERE/native.tmp.so" "$HERE/native.so"
    else
        rm -f "$HERE/native.tmp.so"
    fi
fi
exec python3 "$HERE/continuum.py" "$@"
