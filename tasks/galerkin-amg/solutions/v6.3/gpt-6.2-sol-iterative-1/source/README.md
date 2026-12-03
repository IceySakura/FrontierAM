# Strict Galerkin AMG

## Build and run

```bash
./build.sh
./run.sh input.npz output.npz
```

The build uses the installed C++17 compiler. At runtime the only dependencies
are Python, NumPy, SciPy, and the built shared library. The entry point sets
single-threaded numerical library settings, uses the inherited CPU affinity,
and does not access the network. The submission can be mounted read-only.
For a standalone invocation without a prior build, `run.sh` can compile the
library into a temporary directory in `/tmp`. Set `AMG_DEBUG=1` to see
progress and selected work on stderr.

## Hierarchy setup

The input matrix is the only source of information about the graph. Candidate
transfers include weighted aggregation, sparse rooted and harmonic
interpolation, local spectral bases, and fits to algebraically smooth test
vectors. The builder also tries strong-path interpolation on directional
graphs and lattice interpolation when it can verify an embedding from the
unlabeled support. Some candidates use sparse direct solves to obtain test
vectors or harmonic weights **during setup only**.

Every candidate forms the full Galerkin product `C = P.T @ A @ P`
and symmetrizes it as `0.5 * (C + C.T)`. Truncation and numerical
optimization of a transfer take place before this product. No coarse
matrix is sparsified. The charge at the bottom is `n_L ** 2`; at all
other levels it is
`(2 * sweeps + 1) * nnz(A) + 2 * nnz(P) + gamma * child_charge`.
The builder rejects candidates over the input budget or with a bottom
larger than the input limit.

Ordered SSOR and stable Chebyshev smoothers are compared at fixed work.
A native energy-inner-product Lanczos estimator ranks cycles. Finalists
are rechecked with reorthogonalization, and the selected cycle is screened
for numerical positivity and symmetry. The output contains only the
prolongators, smoother parameters, and cycle indices, so the evaluator
can reconstruct all coarse matrices independently.

## Verification

```bash
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/lean_check.py
```

The independent mathematical work is in `theory/THEORY.md`.
`theory/formal/` contains the Lean 4.35 project; its manifest distinguishes
the fully checked results from the statements whose high-level proofs
are in the write-up.
