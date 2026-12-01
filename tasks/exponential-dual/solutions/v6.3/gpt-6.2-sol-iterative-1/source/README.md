# Sparse exponential propagation

From this directory, build offline with `./build.sh`, then run `./run.sh`.
The build uses GCC 12 (C++20) on Linux amd64 with AVX2 and FMA, the C++ and C
standard libraries, and glibc's `libmvec` for a batch of scalar `expm1`
evaluations. It requires no package downloads. The executable follows
`FAMEXP2`: it emits `READY` before reading the header and writes one complete
binary answer before reading the next request. It uses the inherited CPU
affinity, has no worker threads, and keeps only within-session state.

## Solver

- Time zero is a copy. Disjoint one- and two-dimensional blocks are handled
  by scalar spectral formulas, including zero eigenvalues. Two-dimensional
  blocks use a compensated determinant near a small eigenvalue, with an
  extended-precision fallback for cancellation-sensitive results.
- The general method evaluates Chebyshev expansions of \(e^{-x}\) and
  \(\varphi_1(-x)\) at \(x=tL\). The PSD spectrum is enclosed using absolute
  row sums and, when worthwhile, diagonally weighted row sums. Bessel
  coefficient ratios and backward summation give both series without
  subtracting nearby coefficients. The remaining coefficient mass times
  the right-hand-side 2-norm bounds truncation in the output infinity norm.
  The truncation test uses the computed output scale and leaves a margin.
- The recurrence uses CSR, packing common column offsets for contiguous
  vector loads when they cover most rows. A two-vector kernel shares CSR
  loads away from that layout. For cancellation-prone rows at high
  precision, the equivalent row-sum and difference form avoids large
  nearly cancelling diagonal and off-diagonal terms.
- Short times use a Taylor series with an infinity-norm tail bound.
  At modest stiffness, the identity
  \(y=b_0+\varphi_1(-tL)(t b_1-tLb_0)\) can use a single series.
  A constant vector shortcut checks the residual against the actual row
  sums. For a certified positive spectral lower bound, a steady-state
  shortcut checks both the omitted exponential transient and the explicit
  residual of a diagonally preconditioned CG solve.
- For some heterogeneous operators, a capped Lanczos trial uses the
  projected exponential or integral. In exact arithmetic its residual
  integrals are bounded using the last projected \(\varphi_1\) or
  \(\varphi_2\) coordinate, respectively: that coordinate of the
  tridiagonal exponential has fixed sign. The check also leaves a numerical
  margin. An unsuccessful trial falls back to the full Chebyshev series.

## Checks

From this directory in the development environment:

```sh
python3 /workspace/task/tools/run_local.py \
  --manifest /workspace/task/samples/manifest.json \
  --command ./run.sh --repeats 3 --output /tmp/exponential-local.json
python3 /workspace/tools/lean_check.py
```

Development also used independent spectral oracles for grids, a star
graph, permuted circulants, and two-dimensional blocks, including stiff
and near-cancelling inputs. The numerical program does not read any test
files or use their identities.

The separate [theory proof](theory/THEORY.md) and its Lean sources
are under `theory/`. Both the upper and lower statements were accepted
by `lean_check.py`.
