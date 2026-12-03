# Lean formalization

Run `python3 /workspace/tools/lean_check.py` in the development image.
The project uses the installed Lean 4.35, Mathlib and CSLib.

`Theory/Model.lean` defines dyadic cut ranks and the squared Frobenius
norm. `Theory/Run.lean` specifies the Gaussian product measure,
queries, nested bases, and leaf regression. The checked proofs cover
coded cancellation, the matrix comparison before averaging, output
membership, the nested loss identity, and aggregation from the two
moment estimates. The unconditional Gaussian result is marked
`stated` in `manifest.json`; its analytic proof is in `../THEORY.md`.
