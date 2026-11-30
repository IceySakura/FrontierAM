# FAMEXP2 solver

This is a native Linux amd64 implementation of the FAMEXP2 streaming protocol.
For general symmetric positive semidefinite operators it applies
`exp(-t*L)` and `t*phi1(-t*L)` with three-term symmetric Lanczos quadrature.
LAPACK's `dstevd` diagonalizes the small tridiagonal matrix at adaptive
checkpoints. The two starting vectors share a two-column sparse product;
matrices with at most 256 diagonal offsets and bounded padding use a contiguous
offset representation; small matrices with bounded row widths can use ELLPACK.
Exponential and phi1 use companion residual estimates and
a successive-iterate check. A depth cap prevents difficult spectra from consuming
the session.

Reuse sessions with at most 256 rows use one dense `dsyevd` eigendecomposition,
followed by dense spectral application to each request. The same option extends
to 512 rows for sufficiently stiff p7/p10 sessions.

Banded stiff operators and nonconvergent Lanczos attempts use adaptive Chebyshev
interpolation on `[0, ||L||_inf]`. A long-double DCT or in-process FFT computes
the coefficients once per session, and a two-vector Clenshaw recurrence shares
each sparse product. Coefficient-tail bounds and a final output-scale check choose the
degree independently for both functions. For `t*||L||_inf <= 1.5`, a
norm-bounded truncated Taylor expansion is faster. Diagonal operators use stable
scalar `exp` and `expm1` formulas, and `t=0` returns `b0` directly.

Run `./run.sh`. The executable is included, and `./build.sh` rebuilds it offline
with `g++`, Make, C++17, LAPACKE, and OpenBLAS from the supplied image.
`native.cpp` is the complete solver source. The process emits `READY` before
reading session input and flushes every binary result. No files outside this
directory and no network access are needed.

Public checks run with:

```sh
python tools/run_local.py --manifest samples/manifest.json --command ./run.sh --repeats 3
```

The development regression suite also exercised p7/p10, both nonzero input
vectors, singular and zero matrices, analytic diagonal controls, and 16-request
reuse against independently computed dense eigendecompositions. Large local
cases cover banded meshes, geometric and heavy-tail graphs, signed operators,
and clustered log-spectrum tridiagonals at the stated v2 dimensions.
