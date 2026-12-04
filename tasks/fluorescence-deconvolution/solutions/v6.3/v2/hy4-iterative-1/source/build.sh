#!/bin/sh
# Optional offline rebuild of the two compiled convolution helpers.
# Prebuilt Linux amd64 shared libraries are shipped, so a missing compiler or
# a failed compile is harmless: both inference modules have NumPy fallbacks.
cd "$(dirname "$0")" || exit 0
if command -v gcc >/dev/null 2>&1; then
    gcc -O3 -ffast-math -fPIC -shared -o dw3d.so.new dw3d.c 2>/dev/null && mv dw3d.so.new dw3d.so
    gcc -O3 -std=c11 -fPIC -shared -o conv3d.so.new conv3d.c -lm 2>/dev/null && mv conv3d.so.new conv3d.so
fi
rm -f dw3d.so.new conv3d.so.new
exit 0
