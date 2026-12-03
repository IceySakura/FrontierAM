# FAMEXP2 solver

The solver implements the streaming `FAMEXP2` protocol directly in C++20. It
uses no network access and has no runtime dependencies beyond the Linux C/C++
runtime.

## Algorithms

For high-frequency sessions, an adaptive Lanczos path evaluates both terms
from stored bases and stops after repeated convergence checkpoints. The two
bases can share one CSR traversal, and exact termination is detected. If that
cannot resolve all active terms, the code falls back to spectral data already
formed for the polynomial path.

The general polynomial path constructs Chebyshev interpolants for
`exp(-t*x)` and `t*phi_1(-t*x)` on
`[0, lambda_upper]`, where `lambda_upper` is the certified row absolute-sum
bound. Clenshaw evaluation of both requests is fused so that each sparse
matrix row is traversed once per polynomial degree. A source-only request uses
a lower-memory one-vector recurrence.

Diagonal matrices use an exact scalar-function path. Matrices whose connected
components have at most 32 vertices are recognized as block diagonal; their
small symmetric blocks are diagonalized once and all subsequent requests are
applied in `O(n)` work.

Zero time and the zero operator are handled exactly.

## Files

- `solver.cpp`: complete solver and wire-protocol implementation.
- `build.sh`: builds `famexp` with the installed C++ compiler.
- `run.sh`: launches the already-built executable.
- `theory/`: the proof and Lean formalization of the integrated `phi_1`
  comparison.

## Local validation

From this directory:

```sh
./build.sh
python3 /workspace/task/tools/run_local.py \
  --manifest /workspace/task/samples/manifest.json \
  --command ./run.sh --repeats 1 --output /tmp/dev_report.json
```

The program uses the installed Eigen headers for small symmetric
eigendecompositions; `build.sh` only invokes the local C++ compiler.  The Lean
theory uses only the preinstalled Mathlib/CSLib package directory:

```sh
python3 /workspace/tools/lean_check.py
```
