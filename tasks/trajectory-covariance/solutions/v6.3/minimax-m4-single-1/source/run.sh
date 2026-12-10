#!/bin/sh
# usage: ./run.sh INPUT.npy OUTPUT.npy
set -e
dir=$(cd "$(dirname "$0")" && pwd)
exec python3 "$dir/estimate.py" "$1" "$2"
