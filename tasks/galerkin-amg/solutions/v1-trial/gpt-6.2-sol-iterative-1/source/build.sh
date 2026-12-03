#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec g++ -O3 -DNDEBUG -std=c++17 -shared -fPIC native.cpp -o amgcore.so
