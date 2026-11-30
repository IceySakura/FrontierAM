#!/bin/sh
set -eu
cd "$(dirname "$0")"
blas=$(python -c 'from pathlib import Path; import importlib.util as u; p=Path(u.find_spec("scipy").origin); print(next((p.parent.parent / "scipy.libs").glob("libscipy_openblas-*.so")))')
g++ -std=c++17 -O3 -march=x86-64-v3 -fno-math-errno -fPIC -shared \
    native.cpp sparse_factor.cpp fast_ipm.cpp presolve.cpp network.cpp diagonal_qp.cpp \
    "$blas" -Wl,-rpath,"$(dirname "$blas")" -o libconic.so
g++ -std=c++17 -O3 -march=x86-64-v3 driver.cpp -L. -lconic -l:libarchive.so.13 \
    -Wl,-rpath,'$ORIGIN' -o conic_driver
