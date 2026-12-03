#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -fPIC -shared kernels.cpp -o kernels.new.so -lfftw3f
mv kernels.new.so kernels.so
g++ -O3 -std=c++17 wisdom.cpp -o wisdom-build -lfftw3f
./wisdom-build fftw.wisdom
rm wisdom-build
