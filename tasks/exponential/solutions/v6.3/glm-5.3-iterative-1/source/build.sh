#!/bin/sh
# Offline build of the FAMEXP2 solver. No network, no external dependencies
# beyond a C compiler and libm.
set -e
cd "$(dirname "$0")"
CC=${CC:-cc}
command -v "$CC" >/dev/null 2>&1 || CC=gcc
OPT="-O3"
# Prefer a native-tuned build when the toolchain supports it, otherwise fall back.
if "$CC" $OPT -march=native -funroll-loops -o fameexp2 fameexp2.c -lm 2>/dev/null; then
    :
elif "$CC" $OPT -march=x86-64-v2 -o fameexp2 fameexp2.c -lm 2>/dev/null; then
    :
else
    "$CC" $OPT -o fameexp2 fameexp2.c -lm
fi
chmod +x fameexp2
