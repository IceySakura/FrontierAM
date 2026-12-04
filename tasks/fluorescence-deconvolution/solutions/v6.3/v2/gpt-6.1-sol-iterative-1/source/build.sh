#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -shared -fPIC native.cpp -lfftw3f -o native.so
python3 -I -B -c 'import ctypes,os; lib=ctypes.CDLL(os.path.abspath("native.so")); lib.prepare_wisdom.argtypes=[ctypes.c_char_p,ctypes.c_int]; assert lib.prepare_wisdom(os.path.abspath("fftw.wisdom").encode(),1)'
