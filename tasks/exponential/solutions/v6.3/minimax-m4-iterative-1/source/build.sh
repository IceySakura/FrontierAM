#!/bin/sh
# Offline build of the solver (g++ only, no network, no downloads).
cd "$(dirname "$0")" || exit 1
CXX=${CXX:-g++}
$CXX -O3 -march=x86-64 -fno-math-errno -fno-trapping-math -o solver src/solver.cpp || \
$CXX -O2 -o solver src/solver.cpp
