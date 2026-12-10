#!/bin/sh
# Build the species tree inference binary (offline, no dependencies beyond a C++ compiler).
set -e
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -o st st.cpp || g++ -O2 -o st st.cpp
