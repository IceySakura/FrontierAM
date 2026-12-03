#!/bin/sh
# Estimate the limit of the observed sequence.
#   usage: run.sh [INPUT_JSON] [OUTPUT_JSON]
# Defaults follow the task specification.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PY=python3
if [ -x /workspace/runtime/bin/python3 ]; then PY=/workspace/runtime/bin/python3; fi
if [ "$#" -ge 2 ]; then
  exec "$PY" "$HERE/solver.py" "$1" "$2"
fi
exec "$PY" "$HERE/solver.py"
