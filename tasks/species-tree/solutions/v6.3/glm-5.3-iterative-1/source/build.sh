#!/bin/sh
# Compile the species tree program (no arguments, offline).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
g++ -O2 -o "$DIR/species_tree" "$DIR/src/species_tree.cpp"
