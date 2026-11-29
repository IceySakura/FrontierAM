#!/bin/sh
# Offline single-core build.  Produces ./solve in the submission root.
set -e
cd "$(dirname "$0")"
g++ -O3 -mavx2 -mfma -ffast-math -funroll-loops -DM2L_GATHER -DP2P_EXACT \
    -o solve fmm.cpp
chmod +x solve
