#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -DNDEBUG -march=x86-64-v3 -std=c++17 -fPIC -shared native.cpp \
    -o libsolver.so -llapacke -lopenblas
g++ -O3 -DNDEBUG -march=x86-64-v3 -std=c++17 main.cpp \
    -o solver -llapacke -lopenblas
