# Memory-constrained convex optimizer

`solver.py` exports `init_state` and `step`. It queries at zero first and
returns the best point actually evaluated. The method uses only the budget
parameters and the value/subgradient replies. It assumes the stated
normalization that the minimum is zero.

## Build and check

Run `sh build.sh` in this directory to compile the small C++ active-set
kernel. There are no downloads or external C++ libraries. The Python code
uses NumPy and the standard library; it has a projected-gradient fallback
for the inner quadratic problem when the shared library has not been built.

In the development workspace, `python3 /workspace/tools/local_eval.py
/workspace/submission` runs the supplied samples through the forked runner.
The theory write-up is in [theory/THEORY.md](theory/THEORY.md). Its Lean
checks run with `python3 /workspace/tools/lean_check.py`.

## Method and persistent state

The first phase is a proximal level bundle method. It rebuilds local affine
models at the incumbent from scaled signed 16-bit gradient codes. A small
dual quadratic program chooses a trial point, with warm multipliers and
eviction based on activity, local value, and recency. Value and gradient
statistics govern whether to switch to conjugate level projection. The
projection phase keeps an implicit orthogonal basis of directions and can
make larger progress on functions whose near-optimal supporting planes
intersect. This is a heuristic, so both phases retain the same full-precision
incumbent. If the projection phase makes too little progress, the solver
returns to the bundle.

In the graded memory regimes the controller uses 27 bytes. Including that
header, a bundle state occupies `47 + 16*d + k*(20 + 2*d)` bytes for `k`
cuts. A projection state has `51 + 16*d` bytes of fixed data plus the packed
triangular Householder records. Record `j` (zero-based) uses a 4-byte scale
and either `d-j-1` signed 8-bit coefficients or `ceil((d-j-1)/2)` bytes of
packed 4-bit coefficients. The bundle computes its row capacity from the
available bytes; projection starts a new basis before any record would
exceed the cap. Decompression, factorization, and the trial-point
computations are transient and nothing outside the returned state persists.
