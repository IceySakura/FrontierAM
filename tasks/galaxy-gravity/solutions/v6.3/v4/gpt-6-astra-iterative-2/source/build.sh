#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 generate.py
g++ -O2 -std=c++17 -mavx2 -mfma -ffast-math -fno-math-errno -DNDEBUG main.cpp -o solve
