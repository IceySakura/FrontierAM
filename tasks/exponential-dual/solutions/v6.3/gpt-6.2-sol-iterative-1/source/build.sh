#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -std=c++20 -O3 -march=x86-64-v3 -DNDEBUG -Wall -Wextra solve.cpp -lmvec -o solver
