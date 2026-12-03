#!/bin/sh
# Continuum estimation: read the input JSON, write {"estimate": z}.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
IN=${1:-/workspace/inputs/input.json}
OUT=${2:-/workspace/result/output.json}
exec python3 "$DIR/solution.py" "$IN" "$OUT"
