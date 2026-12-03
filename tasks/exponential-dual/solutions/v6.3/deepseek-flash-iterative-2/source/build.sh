#!/bin/sh
set -eu
CXX="${CXX:-g++}"
"$CXX" -std=c++20 -O3 -DNDEBUG -march=x86-64-v2 -mtune=native \
  -isystem /usr/include/eigen3 \
  -fno-math-errno -fno-trapping-math -funroll-loops \
  -Wall -Wextra -Wpedantic -Wno-maybe-uninitialized solver.cpp -o famexp
