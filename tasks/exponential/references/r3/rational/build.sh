#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec g++ -std=c++17 -O3 -march=native -DNDEBUG -Wall -Wextra \
    -fno-math-errno -ffp-contract=fast -fopenmp-simd \
    rational.cpp -l:libcholmod.so.3 -l:liblapack.so.3 -o "${1:-rational}"
