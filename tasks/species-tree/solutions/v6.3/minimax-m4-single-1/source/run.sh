#!/bin/sh
# usage: ./run.sh INPUT OUTPUT
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/spp" ]; then
    (cd "$DIR" && g++ -O2 -o spp spp.cpp) 1>&2 || exit 1
fi
exec "$DIR/spp" "$1" "$2"
