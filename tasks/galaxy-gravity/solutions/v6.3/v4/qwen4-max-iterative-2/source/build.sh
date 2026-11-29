#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -march=native -mtune=native -std=c++17 -fno-math-errno -ffp-contract=fast -o solve solve.cpp
