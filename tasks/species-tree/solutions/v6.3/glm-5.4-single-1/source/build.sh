#!/bin/sh
# Offline build of the C++ inference program.
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
g++ -O3 -std=c++17 -o "$DIR/species" "$DIR/species.cpp"
