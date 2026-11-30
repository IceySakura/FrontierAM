#!/bin/sh
set -eu
cd "$(dirname "$0")"
if grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo; then
    exec ./lanczos_avx2 "$@"
fi
exec ./lanczos_generic "$@"
