# HSS approximation from matrix-vector products

Run `./run.sh` to start the JSON-lines oracle client. The only dependencies
are Python 3, NumPy, and SciPy from the evaluation image. There is no build
step, network access, or write to the submission directory. BLAS runs
single-threaded on the inherited CPU affinity.

## Solver

- The input probes are randomized with orthogonal rows in a sliding local
  window. A forward sketch spends half the budget, then two matching transpose
  probes test symmetry. The remaining columns extend the forward sketch for
  symmetric inputs or the transpose sketch otherwise. The symmetry probes
  count against the same budget.
- The solver first tests a banded inverse model. If \(H=A^{-1}\) is
  local, \(H(AX)=X\) is a collection of small linear regressions by row.
  For a wider nonsymmetric band the solver can also fit the transpose
  identities jointly. It checks predictions on excluded columns and checks
  that the recovered matrix reproduces the observations before using it.
- Otherwise, it builds nested row and column bases by block nullification
  and SVD, reusing the sketches through the levels. For fixed bases, one
  matrix-free least-squares problem fits all leaf diagonals and sibling
  couplings against the available sketches. Both the operator and its
  adjoint are implemented using the tree. Symmetric inputs share bases and
  have symmetric fitted coefficients.
- A few columns already in the sketches are left out to compare candidate
  fits. The candidates include fitting directly at rank \(k\), refining its
  bases with preconditioned local coordinates, and fitting at larger ranks
  before truncating. A blend of the narrow and wide fits is considered when
  it improves the predictions of both. Dense compression of a recovered matrix or intermediate
  approximation uses two SVD-based initializations and orthogonal basis
  updates that increase captured energy. The selected fit is rebuilt with
  all observations. None of these steps queries the oracle again.

The result uses the prescribed little-endian float64 arrays. The internal
diagonal factors store the interactions between siblings, while the
physical leaf diagonals are stored in full. This gives the nested
telescoping representation at the requested rank. A soft deadline stops
optional refinement before the per-instance time limit.

## Checks

In the development container:

```sh
python3 /workspace/tools/local_eval.py /workspace/submission
python3 /workspace/tools/lean_check.py
```

The proofs concern explicit greedy HSS approximation, not the numerical
solver above. See `theory/THEORY.md` and the Lean project in `theory/formal/`.
