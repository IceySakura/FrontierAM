# Sparse exponential propagation

Build with `./build.sh` and run with `./run.sh` from this directory. The
solver implements the FAMEXP2 binary protocol on stdin and stdout. It is a
single C++17 process, with no network access or temporary files.

The build uses the installed G++, Eigen headers, and Linux x86-64 AVX2/FMA
toolchain. It links to the system GNU vector math library and the installed
double and long-double FFTW runtimes. Python, NumPy, and SciPy are needed
only for the optional local tests below.

## Numerical methods

Let \(B=tL\). The default path uses a joint polynomial for the two actions;
its recurrence injects both coefficients at each degree and needs one
sparse product per degree, even when both right-hand sides are nonzero.

- For small scaled row norms, a Taylor expansion is evaluated by Horner's
  rule, with a remainder bound in the infinity norm.
- Otherwise, positive semidefiniteness, Gershgorin bounds, and a two-row
  refinement on positive diagonal similarities enclose the spectrum.
  Extended-precision cosine transforms generate the Chebyshev coefficients
  of \(e^{-x}\) and \(\varphi_1(-x)\). The spectral coefficient tails and
  the measured output norm govern truncation. A modified Clenshaw
  recurrence and signed differences of neighboring values reduce
  cancellation on nearly balanced rows.
- Bounded symbolic fill permits a reusable sparse LDLT factor on some
  particularly stiff p4/p7 matrices. A short polynomial in
  \((I+B/16)^{-1}\) then replaces the high-degree polynomial in \(B\).
  Some other stiff signed matrices use the same shifted operator with
  capped CG, warm starts, and a diagonal or matched 2-by-2 preconditioner.
  The verified inner residuals bound the solve defects in the recurrence;
  a failed work or error check returns to the ordinary Chebyshev path.
- Scalar and 2-by-2 components use direct spectral projectors. Small
  disconnected components use extended-precision Jacobi diagonalization.
  Exactly periodic one- and two-dimensional convolution matrices use
  FFTW after an entrywise check of the periodic pattern. The zero-time case
  returns the initial vector directly.

All setup is reused within a session. Depending on the actual sparsity
pattern, the solver uses locality-improving permutations, packed AVX2
rows, and compact column indices. For a sparse right-hand side, it can
restrict polynomial work to the reachable graph neighborhood and still
returns the full result. Strong cancellation at p10 has an
extended-precision fallback. Matrix-dependent setup is performed after
`READY`; only fixed transform tables are initialized before it.

## Local checks

```sh
./build.sh
python3 /workspace/task/tools/run_local.py \
  --manifest /workspace/task/samples/manifest.json \
  --command ./run.sh --repeats 3 --output /tmp/famexp-report.json
```

`selftest.py` uses independent spectral references for periodic stencils,
similarity-transformed stencils, and local blocks, including cancellation
cases. It can also interleave two executables and report median times.

```sh
python3 selftest.py ./run.sh --side 96 --requests 16 --repeats 3 \
  --kinds mesh signed mixed pair four_blocks cancel_modes --eta 5000 80000
python3 /workspace/tools/lean_check.py
```

The theory write-up is in `theory/THEORY.md`; the separate Lean project in
`theory/formal/` does not participate in the solver build.
