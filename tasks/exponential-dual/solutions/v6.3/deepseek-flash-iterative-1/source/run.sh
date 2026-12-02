#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x solver || solver.cpp -nt solver ]]; then
    g++ -O3 -DNDEBUG -std=c++17 -march=x86-64 -mtune=generic \
        -fno-math-errno -fno-trapping-math -w \
        solver.cpp -o solver -llapacke -llapack -lopenblas
fi

exec ./solver
