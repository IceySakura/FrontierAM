#!/bin/sh
set -e
cd "$(dirname "$0")"
g++ -O2 -march=native -o spp spp.cpp
