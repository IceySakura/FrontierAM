#!/bin/sh
# Entry point: run the exponential-propagation solver on the FAMEXP2 stdin/stdout protocol.
# The binary is prebuilt by build.sh; if it is missing or unusable it is rebuilt here
# (this happens before READY, i.e. outside the measured interval).
cd "$(dirname "$0")" || exit 1
if [ ! -x ./famexp ] || ! ./famexp --selftest >/dev/null 2>&1; then
    if command -v gcc >/dev/null 2>&1; then
        gcc -O3 -funroll-loops -fno-math-errno -o famexp famexp.c -lm || exit 1
    elif command -v cc >/dev/null 2>&1; then
        cc -O3 -o famexp famexp.c -lm || exit 1
    else
        echo "famexp: no usable binary and no compiler" >&2
        exit 1
    fi
    ./famexp --selftest >/dev/null 2>&1 || exit 1
fi
exec ./famexp
