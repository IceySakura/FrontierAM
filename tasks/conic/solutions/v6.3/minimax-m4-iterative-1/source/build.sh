#!/bin/sh
# Build the solver binary (offline; only a C compiler and libm are required).
DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DIR/bin"
CC=${CC:-cc}
command -v "$CC" >/dev/null 2>&1 || CC=gcc
"$CC" -O2 -o "$DIR/bin/conicsolver" "$DIR"/src/*.c -lm || exit 1
exit 0
