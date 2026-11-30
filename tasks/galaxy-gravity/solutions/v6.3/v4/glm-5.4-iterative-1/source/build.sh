#!/bin/sh
set -e
cd "$(dirname "$0")"
g++ -O3 -march=native -funroll-loops -fno-math-errno -o solve solve.cpp
