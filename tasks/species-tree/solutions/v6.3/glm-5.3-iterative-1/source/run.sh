#!/bin/sh
# Species tree inference from gene trees.
# usage: run.sh /abs/path/genes.tre /abs/path/pred.tre
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$DIR/species_tree"
if [ ! -x "$BIN" ]; then
    # build in place; if that is not possible, build in a temporary directory
    ( cd "$DIR" && sh "$DIR/build.sh" ) >&2 2>/dev/null || true
fi
if [ ! -x "$BIN" ]; then
    TMP="$(mktemp -d 2>/dev/null || dirname "$1")"
    g++ -O2 -o "$TMP/species_tree" "$DIR/src/species_tree.cpp" >&2 && BIN="$TMP/species_tree"
fi
exec "$BIN" "$1" "$2"
