#!/bin/sh
# Continuum-limit estimator.  Usage: sh run.sh [INPUT_JSON OUTPUT_JSON]
# No-argument behaviour reads /workspace/inputs/input.json and writes
# /workspace/result/output.json.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PY=/workspace/runtime/bin/python3
if [ ! -x "$PY" ]; then
    PY=python3
fi
if [ "$#" -ge 2 ]; then
    exec "$PY" "$HERE/estimate.py" "$1" "$2"
elif [ "$#" -eq 1 ]; then
    exec "$PY" "$HERE/estimate.py" "$1" /workspace/result/output.json
else
    exec "$PY" "$HERE/estimate.py"
fi
