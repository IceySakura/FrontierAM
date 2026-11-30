#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPYCACHEPREFIX="$HERE/pycache"
unset PYTHONDONTWRITEBYTECODE
gcc -O3 -DNDEBUG -fPIC -shared "$HERE/ldl.c" -o "$HERE/libconicldl.so" -lm
exec python "$HERE/prepare.py"
