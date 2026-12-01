#!/bin/sh
# Entry point for the conic solver.
#   ./run.sh --input INPUT_PATH --output OUTPUT_PATH
# The solver is a pure Python program that only needs numpy/scipy, both of
# which are pre-installed in the evaluation image, so no build step is
# required.
set -e
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "no python interpreter found" >&2
    exit 127
fi
exec "$PY" "$DIR/solver.py" "$@"
