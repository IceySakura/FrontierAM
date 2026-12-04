#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -march=native -ffast-math -std=c++17 -shared -fPIC kernels.cpp -o kernels.so
