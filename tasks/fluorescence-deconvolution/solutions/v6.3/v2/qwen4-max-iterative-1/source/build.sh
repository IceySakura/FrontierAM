#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -ffast-math -funroll-loops -fPIC -shared kernel.c -o libkernel.so
