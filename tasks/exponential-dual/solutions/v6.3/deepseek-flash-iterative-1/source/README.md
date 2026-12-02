# FAMEXP2 exponential propagation solver

## Build and run

The submission is self-contained and uses only the installed C++ toolchain,
LAPACKE, LAPACK, and OpenBLAS.

```sh
./run.sh
```

`run.sh` compiles `solver.cpp` if the checked-in executable is absent or older
than the source, then starts the FAMEXP2 stdin/stdout protocol. It never
accesses the network and does not read files outside the submission.

The prebuilt `solver` targets Linux amd64. If it is removed, `run.sh` rebuilds
it with:

```sh
g++ -O3 -DNDEBUG -std=c++17 -march=x86-64 -mtune=generic \
    -fno-math-errno -fno-trapping-math -w \
    solver.cpp -o solver -llapacke -llapack -lopenblas
```

## Algorithm

The solver reads the complete symmetric CSR matrix after the `READY` signal.
It computes the exact maximum absolute row sum for the conservative spectral
scale, trims explicit zeros, and handles each right-hand pair independently.
For small cache-resident matrices it uses row-wise CSR; for large matrices it
stores the explicit upper triangle so every symmetric product uses one copy of
each off-diagonal.

For a nonzero `b0`, classical Lanczos is applied to `exp(-tL)b0`. For a
nonzero `b1`, the same recurrence is applied to `t phi_1(-tL)b1`. On each
checkpoint the projected symmetric tridiagonal matrix is diagonalized with
LAPACK's divide-and-conquer eigensolver (`DSTEVD`), and both scalar functions
are evaluated by their spectral decompositions. The `phi_1` value is computed
with `expm1`, including a separate zero-eigenvalue branch.

Convergence is tested from the change between staged projected solutions. The
first admissible checkpoint is delayed by a guard based on
`t * ||L||_infinity` and the requested precision; this avoids the common false
early convergence seen when a strongly damped exponential starts near zero.
The implementation also limits stored Krylov vectors and total sparse
products to stay below the 4 GiB memory and session time limits.

For `t * ||L||_infinity <= 2.25`, a validated truncated Taylor recurrence is
used instead of Lanczos. Truly diagonal operators are evaluated in `O(n)`
time. Tridiagonal sessions through dimension 4096 are diagonalized directly
when they are reused or request `p7/p10`; general matrices through dimension
512 are diagonalized directly. These paths make the analytic-style controls,
tiny singular matrices, very short propagation times, and `t = 0` insensitive
to Krylov roundoff.

## Numerical and dependency notes

- The matrix is guaranteed real symmetric PSD by the protocol. The solver uses
  that guarantee to evaluate the upper triangle symmetrically and treats tiny
  negative dense eigenvalues as numerical zero.
- Lanczos, both matrix functions, and convergence checks use binary64
  arithmetic. The requested mixed absolute-relative infinity norm is tested
  against the full output vector by the supplied evaluator.
- The implementation uses no Python runtime, task SDK files, network access,
  subprocesses, or input-dependent compilation.
- Dependencies are the frozen image's `g++`, `liblapacke`, `liblapack`, and
  `libopenblas`.

## Public checks

The supplied six-case public smoke manifest was run three times per case:

```sh
python3 /workspace/task/tools/run_local.py \
  --manifest /workspace/task/samples/manifest.json \
  --command ./run.sh --repeats 3 --output dev_report.json
```

All six cases passed. Additional local checks covered generated mixed
`p7/p10` 16-request sessions, zero matrices, rank-one PSD matrices, singular
spectra, very small nonzero eigenvalues, `t = 0`, and 120,000-variable sparse
grid operators.

The theory document is in `theory/THEORY.md`. Its Lean project is in
`theory/formal` and was checked with:

```sh
python3 /workspace/tools/lean_check.py
```

The comparator accepted both proved declarations.
