#!/bin/sh
# Build inside the frozen task image. Upstream vendor_expokit/expokit.f is unmodified.
# Links system OpenBLAS + LAPACK (documented in vendor_expokit/README) instead of the
# minimal reference blas.f/lapack.f substitutes, with eager ELF binding (-Wl,-z,now).
set -eu
cd "$(dirname "$0")"
build() {
    out=$1; shift
    # Fortran 77 passes workspace arrays across types; gfortran >= 10 needs this to accept it.
    gfortran "$@" -fallow-argument-mismatch -w -c vendor_expokit/expokit.f -o /tmp/expokit_r2.o
    gcc "$@" -std=c99 -D_POSIX_C_SOURCE=200809L -c src/stream_expokit.c -o /tmp/stream_expokit_r2.o
    gfortran "$@" -Wl,-z,now -o "$out" /tmp/stream_expokit_r2.o /tmp/expokit_r2.o -llapack -lopenblas
}
build expokit_avx2 -O3 -march=x86-64-v3 -ffp-contract=fast
build expokit_generic -O2 -march=x86-64
