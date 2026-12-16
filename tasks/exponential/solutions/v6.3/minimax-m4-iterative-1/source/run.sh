#!/bin/sh
# Entry point: run the compiled solver; build it first if the binary is missing.
cd "$(dirname "$0")" || exit 1
if [ ! -x ./solver ]; then
    if [ -x ./build.sh ]; then ./build.sh >/dev/null 2>&1 || true; fi
fi
if [ -x ./solver ]; then exec ./solver; fi
exec python3 fallback.py
