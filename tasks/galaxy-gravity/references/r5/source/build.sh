#!/bin/sh
# r5 reference (frozen 2026-11-29, SELECTION.md / CALIBRATION.md): code-generated kernels and the cost model on, budget
# 0.70 x GALAXY_CPU_LIMIT_S, near-field thresholds (N_crit, N_cc, N_cs) = (128, 128, 320). fmm_unrolled.hpp is the
# output of gen_unrolled.py and is kept in the source, so the build needs no Python.
set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -march=x86-64-v3 -funroll-loops -fno-math-errno -fno-trapping-math \
    -DFMM_DEFAULT_UNROLLED=1 -DFMM_DEFAULT_AUTOTUNE=1 \
    -DFMM_DEFAULT_NCRIT=128 -DFMM_DEFAULT_NCC_POST=128 -DFMM_DEFAULT_NCS=320 \
    solve.cpp -o solve
