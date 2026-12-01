#!/bin/sh
# Build the conic solver.  Requires gcc and the zlib runtime library (libz.so.1).
set -e
cd "$(dirname "$0")"
if gcc -O2 -I. conic.c npz.c ldl.c -l:libz.so.1 -lm -o conic 2>/dev/null; then
  exit 0
fi
# retry without the -l: syntax (older linkers)
if gcc -O2 -I. conic.c npz.c ldl.c -lz -lm -o conic 2>/dev/null; then
  exit 0
fi
# if a previously built binary exists, keep it
if [ -x ./conic ]; then exit 0; fi
exit 1
