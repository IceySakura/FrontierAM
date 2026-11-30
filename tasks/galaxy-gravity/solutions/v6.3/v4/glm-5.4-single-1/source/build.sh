#!/bin/sh
set -e
cd "$(dirname "$0")"
g++ -O3 -march=native -ffast-math -funroll-loops -std=c++17 -o solve solve.cpp
