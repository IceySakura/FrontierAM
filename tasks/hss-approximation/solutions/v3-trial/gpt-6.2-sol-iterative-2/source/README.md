# Black-box HSS approximation

Run `./run.sh` with the task's JSON-line oracle protocol. The solver uses
the installed NumPy and SciPy, inherits the process affinity, and requests
single-threaded numerical kernels. It needs no build, data files, or
network access and does not write to the submission directory.

## Solver

A paired pilot measures symmetry, locality, and smoothness. The solver
uses signed periodic probes, orthogonal block probes, or frequency-coordinate
probes according to those measurements. It does not select methods from
instance IDs. Every test column, including the pilot and independent
validation columns, is charged to the input budget.

The general candidate uses block nullification for nested row and column
bases. A joint least-squares fit estimates the leaf diagonal and sibling
couplings; a differentiated HSS product permits joint basis refinement.
The solver also fits wider candidates to the same sketches before explicit
rank-\(k\) recompression. When the pilot indicates structure, it can
reconstruct an additional sparse, locally interpolated, or spectral proxy.
The tight-budget top-split probes are reserved before fitting and reused
in the final regression.

Held-out products select the output from the legal rank-\(k\) candidates.
An optional blend is recompressed before it is considered. Internally
the output uses disjoint sibling interactions and unconstrained leaf
diagonals, which are packed into the required telescoping arrays.

The theory work motivated separating acquisition of an intermediate
matrix from the final rank constraint. The scored solver uses faster
numerical fits; the exact-model algorithms and their standalone protocol
driver are in [`theory/`](theory/).

## Checks

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/local_eval.py /workspace/submission/theory/algorithm
python3 /workspace/tools/lean_check.py
```

Set `HSS_DIAGNOSTICS=1` to print pilot and candidate information to
stderr. The default output stream contains only protocol messages.
