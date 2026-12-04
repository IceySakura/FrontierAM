# Work-Constrained Galerkin AMG

```sh
./build.sh
./run.sh input.npz output.npz
```

The build uses a C++17 compiler. Runtime requires Python 3 with NumPy
and SciPy and the compiled sparse kernels. Setup uses one thread,
does not need network access, and does not write to the source tree.
The file protocol is NumPy `.npz` with CSR prolongators and JSON cycle
metadata. Only the supplied sparse matrix and numeric limits are read.

The builder chooses coarse anchors and approximates their harmonic
extensions on sparse patterns. It tries retained-mass direct rows,
heaviest-root contractions, and more flexible absorption patterns with
constrained energy fitting. Strong couplings and short paths are found
from the matrix, without coordinates or family labels. Small tails
may use a dense spectral basis. Ritz estimates rank complete candidates
and determine how to spend the work on SSOR or polynomial smoothing
and recursive calls.

All coarse matrices used in setup are the unmodified symmetrized
Galerkin products. Sparser patterns change \(P\), not \(P^T A P\).
The exact recursive work count checks each layout against the input
budget and the terminal dimension limit. Sparse solves used to form
Dirichlet proposals, project training vectors, and estimate a work
schedule are setup-only. The output specifies only legal local
smoothers, prolongators and cycle indices.

[Theory and experiments](theory/THEORY.md) describe the recursive
defect certificate, its deterministic graph-minor construction, and
its relationship to the tuned code. The root-only variant in
`theory/algorithm/` uses the same heaviest-root kernels as the main
builder and can run by itself after the main build.

Local checks in the task workspace:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm
python3 /workspace/tools/lean_check.py
```
