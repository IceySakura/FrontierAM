#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 \
  -fopenmp-simd -ffp-contract=fast -fno-math-errno -DNDEBUG -Wall -Wextra \
  fused_cheb.cpp -o "${1:-fused-cheb}"
