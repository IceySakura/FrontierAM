#!/bin/sh
# Usage: run.sh [INPUT_JSON OUTPUT_JSON]
set -eu
PYTHONDONTWRITEBYTECODE=1
export PYTHONDONTWRITEBYTECODE
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -ge 2 ]; then
    exec python3 "$DIR/estimator.py" "$1" "$2"
elif [ "$#" -eq 1 ]; then
    exec python3 "$DIR/estimator.py" "$1" /workspace/result/output.json
else
    exec python3 "$DIR/estimator.py" /workspace/inputs/input.json /workspace/result/output.json
fi
