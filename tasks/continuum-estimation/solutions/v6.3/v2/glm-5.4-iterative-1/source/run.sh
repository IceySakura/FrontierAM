#!/bin/sh
# Continuum estimation: read INPUT, write OUTPUT (defaults follow the task protocol).
INPUT="${1:-/workspace/inputs/input.json}"
OUTPUT="${2:-/workspace/result/output.json}"
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$HERE/estimate.py" "$INPUT" "$OUTPUT"
