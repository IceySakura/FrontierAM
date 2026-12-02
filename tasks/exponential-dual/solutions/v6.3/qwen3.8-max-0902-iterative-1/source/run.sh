#!/bin/sh
# Runs the FAMEXP2 solver. Builds on demand if the binary is missing.
cd "$(dirname "$0")"
if [ ! -x ./solver ]; then sh ./build.sh >&2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       OPENBLAS_MAIN_FREE=1 OPENBLAS_THREAD_FREE=1
exec ./solver
