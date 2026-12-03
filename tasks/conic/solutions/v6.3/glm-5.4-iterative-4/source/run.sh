#!/bin/sh
# Conic solver entry point.
# Usage: ./run.sh --input INPUT_PATH --output OUTPUT_PATH
# Argument order is handled by the Python entry point.
exec python "$(dirname "$0")/solver.py" "$@"
