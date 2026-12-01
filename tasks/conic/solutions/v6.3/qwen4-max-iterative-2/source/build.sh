#!/bin/sh
set -e
cd "$(dirname "$0")"
g++ -O3 -std=c++17 psd_solver.cpp -o psd_solver \
    -Llib -l:libscipy_openblas-b75cc656.so -Wl,-rpath,'$ORIGIN/lib'
g++ -O3 -std=c++17 soc_solver.cpp -o soc_solver \
    -Llib -l:libscipy_openblas-b75cc656.so -Wl,-rpath,'$ORIGIN/lib'
python3 -m compileall -q solver.py || true
