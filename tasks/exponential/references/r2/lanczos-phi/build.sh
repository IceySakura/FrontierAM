#!/bin/sh
set -eu
cd "$(dirname "$0")"

common="-std=c99 -Wall -Wextra -Wpedantic -DNDEBUG"
gcc $common -O3 -march=x86-64-v3 -ffp-contract=fast -Wl,-z,now \
    src/stream_lanczos.c -llapack -lopenblas -lm -o lanczos_avx2
gcc $common -O2 -march=x86-64 -Wl,-z,now \
    src/stream_lanczos.c -llapack -lopenblas -lm -o lanczos_generic
