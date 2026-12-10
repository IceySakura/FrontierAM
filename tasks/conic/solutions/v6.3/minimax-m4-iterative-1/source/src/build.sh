#!/bin/sh
# Build the solver binary (offline, no dependencies beyond a C compiler and libm).
DIR=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DIR/bin"
if [ -x "$DIR/bin/conicsolver" ] && "$DIR/bin/conicsolver" --selftest >/dev/null 2>&1; then
    exit 0
fi
CC=${CC:-cc}
command -v "$CC" >/dev/null 2>&1 || CC=gcc
"$CC" -O2 -o "$DIR/bin/conicsolver" "$DIR"/src/*.c -lm || exit 1
exit 0
