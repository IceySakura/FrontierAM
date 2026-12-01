#!/bin/sh
# Reproducible offline build: compile the single C source with the system cc.
set -e
cd "$(dirname "$0")"
cc -O3 -march=x86-64 -mtune=generic -fno-math-errno -funroll-loops -o solve solve.c -lm
