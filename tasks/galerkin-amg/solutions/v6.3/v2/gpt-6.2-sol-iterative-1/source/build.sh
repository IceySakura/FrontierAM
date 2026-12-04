#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
${CXX:-g++} -std=c++17 -O3 -DNDEBUG -fPIC -shared kernels.cpp -o kernels.so
