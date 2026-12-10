#!/bin/sh
# Continuum estimation: read INPUT (default /workspace/inputs/input.json),
# write OUTPUT (default /workspace/result/output.json).
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
INPUT=${1:-/workspace/inputs/input.json}
OUTPUT=${2:-/workspace/result/output.json}
PY=python3
if [ -x /workspace/runtime/bin/python3 ]; then PY=/workspace/runtime/bin/python3; fi
exec "$PY" "$HERE/estimate.py" "$INPUT" "$OUTPUT"
