# Sparse exponential and source propagation

Run `./build.sh` once and then `./run.sh`. The program implements the FAMEXP2
streaming protocol; standard output is reserved for READY and binary results.

Runtime/build dependencies: G++, LAPACKE and OpenBLAS, all supplied by
the environment. No network access or installation is used. Python, NumPy and
SciPy are needed only for the optional Python driver and local test runner.

The solver bounds the spectrum using absolute row sums and positive-vector
Collatz bounds. It expands the exponential and phi1 in Chebyshev polynomials,
computes their coefficients using a normalized, long-double Miller recurrence
for scaled modified Bessel functions, and
evaluates both terms together using a native sparse Reinsch-Clenshaw
recurrence. The recurrence needs one sparse matrix-vector multiply per degree.
Positive coefficient tails and vector norm bounds determine truncation. Safe
lower estimates of the output scale use the input row sums and, for small
times, power-series bounds in the infinity norm. Small disconnected components
are evaluated spectrally, with analytic scalar and 2-by-2 paths, including
singular components. Matrix-dependent setup is retained across requests.
The source also contains a bounded, fully reorthogonalized Krylov pilot for
comparison; `run.sh` selects polynomial-only execution.
Very small operators can use constant, first-order, or second-order Taylor
actions when an explicit infinity-norm remainder bound fits inside the
requested tolerance.
Pure propagation and pure source requests use specialized recurrences.
Spectral bounds and a Jensen/quadratic-form inequality supply lower bounds on their
output scale without changing the requested accuracy.
Structurally zero rows are propagated exactly and contribute known output
components to the scale estimate.

For near-zero row sums or sign-consistent graph structure, a precision-aware
sparse product uses differences and explicitly computed row corrections.
This preserves constant or signed-constant null modes without assuming that
the input is a graph Laplacian. Other matrices retain a general CSR product.
All source terms are handled without requiring an inverse of the input matrix.
Small dense components use long-double Rayleigh corrections near zero
eigenvalues. A long-double polynomial fallback protects small, tightly
cancelled `p10` results.

Scalar and 2-by-2 components use flat coefficient arrays with no per-component
allocation. For stiff, poorly ordered matrices, a reverse Cuthill-McKee
candidate is retained only when it at least halves average edge span.
The permutation is symmetric and is applied to every input and output vector.
An exact rank-one check uses binary128 products of the binary64 entries; accepted
operators use closed-form scalar propagation and compensated long-double sums.

`main.cpp` implements the streaming executable and coefficients; `native.cpp`
contains the numerical kernels. `solve.py` is an optional SciPy-coefficient
driver for cross-checking the native implementation through `libsolver.so`.

Local smoke test, from this directory:

```sh
python3 /workspace/task/tools/run_local.py \
  --manifest /workspace/task/samples/manifest.json \
  --command "./run.sh" --repeats 3 --output /workspace/dev_report.json
```

The mathematical deliverable and its Lean project are in `theory/`.
