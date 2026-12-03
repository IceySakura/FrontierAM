#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-g++} -O3 -DNDEBUG -std=c++17 -march=x86-64-v3 -mtune=znver2 \
    -ffp-contract=fast -fno-math-errno -DEIGEN_DONT_PARALLELIZE -isystem /usr/include/eigen3 \
    -Wall -Wextra solver.cpp -lmvec -l:libfftw3.so.3 -l:libfftw3l.so.3 -o solver
