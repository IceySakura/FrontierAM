#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -mavx2 -mfma -ffast-math -fno-math-errno -DNDEBUG -c cartesian.cpp -o cartesian.o
g++ -std=c++17 -O3 -mavx2 -mfma -ffast-math -fno-math-errno -DNDEBUG solve.cpp cartesian.o -o solve
