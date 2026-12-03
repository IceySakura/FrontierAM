#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -ffast-math -mavx2 -mfma -shared -fPIC fastnet.cpp -o fastnet.so
