#!/bin/sh
# Offline build: single C translation unit, no external dependencies beyond libm.
set -e
cd "$(dirname "$0")"
gcc -O3 -funroll-loops -fno-math-errno -o famexp famexp.c -lm
./famexp --selftest
