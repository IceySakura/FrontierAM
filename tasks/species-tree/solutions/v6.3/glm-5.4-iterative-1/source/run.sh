#!/bin/sh
# Species tree inference from gene trees.
# Usage: ./run.sh INPUT OUTPUT
set -e
DIR=$(cd "$(dirname "$0")" && pwd)
if [ ! -x "$DIR/infer" ]; then
    g++ -O2 -o "$DIR/infer" "$DIR/infer.cpp" 1>&2
fi
exec "$DIR/infer" "$1" "$2"
