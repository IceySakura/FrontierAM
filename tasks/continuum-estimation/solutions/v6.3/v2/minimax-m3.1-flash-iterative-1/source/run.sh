#!/bin/sh
# Entry point: read the input file, estimate the continuum limit, write the result.
#
#   run.sh [INPUT_JSON] [OUTPUT_JSON]
#
# With no arguments the paths mandated by the task are used:
#   INPUT  = /workspace/inputs/input.json
#   OUTPUT = /workspace/result/output.json
set -eu

# One logical CPU is available: keep the numerical libraries single threaded.
OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS \
       NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

INPUT=${1:-/workspace/inputs/input.json}
OUTPUT=${2:-/workspace/result/output.json}

OUTDIR=$(dirname -- "$OUTPUT")
[ -n "$OUTDIR" ] && mkdir -p -- "$OUTDIR" || true

# ---------------------------------------------------------------------------
# Locate an interpreter that can import NumPy.  The verification environment
# puts its bundled interpreter first on PATH, but we do not rely on that: every
# candidate is checked before it is used, and an interpreter with SciPy is
# preferred over one without.
# ---------------------------------------------------------------------------
FIRST=
FULL=
for CAND in python3 /workspace/runtime/bin/python3 /opt/continuum-runtime/bin/python3 \
            /opt/*/bin/python3 /usr/local/bin/python3 /usr/bin/python3 python; do
    if command -v "$CAND" >/dev/null 2>&1; then
        [ -n "$FIRST" ] || FIRST=$CAND
        if [ -z "$FULL" ] && "$CAND" -c "import numpy, scipy" >/dev/null 2>&1; then
            FULL=$CAND
            break
        fi
        if [ -z "$FULL" ] && "$CAND" -c "import numpy" >/dev/null 2>&1; then
            FULL=$CAND
        fi
    fi
done
if [ -n "$FULL" ]; then
    PY=$FULL
elif [ -n "$FIRST" ]; then
    PY=$FIRST
else
    PY=python3
fi

exec "$PY" "$HERE/src/estimate.py" "$INPUT" "$OUTPUT"
