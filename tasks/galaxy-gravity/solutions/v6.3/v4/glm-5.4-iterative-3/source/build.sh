#!/bin/sh
set -e
cd "$(dirname "$0")"
g++ -O3 -mavx2 -mfma -march=native -fno-math-errno -fPIC -o solve solve.cpp -lm
