#!/bin/sh
# Entry point: ./run.sh --input INPUT_PATH --output OUTPUT_PATH
DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$DIR/conic" "$@"
