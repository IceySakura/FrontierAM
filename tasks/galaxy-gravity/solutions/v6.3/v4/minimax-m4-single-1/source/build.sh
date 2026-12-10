#!/bin/sh
# Build the solver.  Uses AVX2/FMA when the toolchain accepts it.
set -e
cd "$(dirname "$0")"
CXX=${CXX:-g++}
BASE="-O3 -std=c++17 -fno-math-errno -funroll-loops"
if $CXX $BASE -mavx2 -mfma -o solve galaxy.cpp 2>/dev/null; then
    echo "built with AVX2+FMA"
else
    $CXX $BASE -o solve galaxy.cpp
    echo "built portable (no AVX2)"
fi
