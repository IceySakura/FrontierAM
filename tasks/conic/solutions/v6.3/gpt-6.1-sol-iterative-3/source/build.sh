#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPYCACHEPREFIX="$HERE/cache"
unset PYTHONDONTWRITEBYTECODE
exec python "$HERE/build_cache.py"
