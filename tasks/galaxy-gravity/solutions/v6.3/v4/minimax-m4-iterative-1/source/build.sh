#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -ffast-math -funroll-loops -fno-math-errno -o solve solve.c -lm
