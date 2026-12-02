#!/bin/sh
# Usage: ./run.sh --input INPUT_PATH --output OUTPUT_PATH
exec python3 -B "$(dirname "$0")/solver/main.py" "$@"
