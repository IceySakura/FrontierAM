#!/bin/sh
set -eu
cd "$(dirname "$0")"
c++ -std=c++17 -O3 -fPIC -shared bundle.cpp -o bundle.so
