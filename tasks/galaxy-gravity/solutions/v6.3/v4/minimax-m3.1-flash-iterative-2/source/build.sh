#!/bin/sh
# Offline build of the solver.  No network access is required.
set -e
cd "$(dirname "$0")"
CC=${CC:-cc}
FLAGS="-O3 -march=native -funroll-loops"
if ! $CC $FLAGS -o solve solve.c -lm 2>/dev/null; then
    $CC -O3 -o solve solve.c -lm
fi
chmod +x solve
