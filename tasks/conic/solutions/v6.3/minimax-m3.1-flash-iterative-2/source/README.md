# Conic interior-point solver (success-v2)

Solver for

```
minimize   1/2 x' P x + q' x + c0
subject to A x + s = b,   s in K
```

where `K` is the product of the cone blocks listed in `metadata_json`
(`zero`, `nonnegative`, `soc`, `exponential`, `psd`).

## Running

```sh
./run.sh --input INPUT_PATH --output OUTPUT_PATH
```

`run.sh` `exec`s `python3 solver.py` with the same arguments.  There is no
build step: only the pre-installed `numpy` 2.3.5 and `scipy` 1.16.3 are used.
The output is an NPZ file with `metadata_json` (`schema_version`, `status` and,
for `solved`, the two objective values) plus the vectors `x`, `s`, `z`
required by the status.

Reported statuses: `solved`, `primal_infeasible`, `dual_infeasible`,
`unresolved`.  `unresolved` is written whenever no certificate can be
produced, so the output file is valid in every case.

## Method

* **Algorithm** – primal-dual interior-point method with Mehrotra
  predictor-corrector steps, a fraction-to-boundary rule and a static
  regularisation of the dual block.  The Newton system is the
  quasi-definite KKT system

  ```
  [ P + dI   A'  ] [dx]   [ -r_d ]
  [ A       -H   ] [dz] = [ -r_p - rc ]
  ```

  which is factorised with a sparse LU (`scipy.sparse.linalg.splu`, ordering
  `MMD_AT_PLUS_A`).  If a factorisation is numerically impossible the solver
  retries with a larger regularisation.

* **Scaling** – the problem is first equilibrated by a column scaling
  `x = D x'` (`D` diagonal) so that the columns of `A` have comparable
  norms; the scaling is undone on the solution.  The regularisation `d` is
  small enough not to affect the requested accuracy.

* **Cone scalings** – per cone block the linearised complementarity is
  written as `ds + H dz = rc`.
  * *non-negative*: the Nesterov-Todd scaling `H = diag(s/z)`.
  * *zero*: the block carries no cone constraint; its rows are equalities and
    the corresponding dual variables are free.  A small regularisation is
    added to those rows so that the KKT matrix stays non-singular when the
    constraint matrix has a left null space.
  * *second-order*: the barrier (primal-dual interior point) scaling
    `H = mu (hess f(s))^{-1}` with the Lorentz cone barrier
    `f(s) = -log(s0^2 - ||s1||^2)`.
  * *semidefinite*: the classical symmetric-matrix linearisation
    `Z dS + S dZ = -(S Z - mu I)`, i.e. `H` is the operator
    `dZ -> Z^{-1} S dZ`.
  * *exponential*: the barrier scaling with the exponential-cone barriers
    `f(u,v,w) = -log(v log(w/v) - u)` and
    `f*(a,b,c) = -log(e c - a exp(b/a))`.

* **Cone sub-problems** – projections onto the cones are used to build
  strictly feasible starting points; the maximum step lengths are computed
  from the exact one-dimensional conditions (`min{-s_i/ds_i}` for the
  non-negative cone, the root of the quadratic cone condition for the Lorentz
  cone, the eigenvalue bound `1/lambda_min(S^{-1/2} dS S^{-1/2})` for the
  semidefinite cone and a bisection on the cone membership for the
  exponential cone).

* **Certificates** – when the interior-point iteration stalls or diverges the
  problem is most likely infeasible or unbounded, and two linear programs
  (`scipy.optimize.linprog`, HiGHS) are solved for problems whose cone is a
  product of zero/non-negative blocks:
  (i) a Farkas certificate `z` with `A'z = 0`, `z` in the dual cone and
  `b'z < 0` (reported as `primal_infeasible`), and
  (ii) a recession direction `d` with `A d + s = 0`, `s` in the cone and
  `q'd < 0` (reported as `dual_infeasible`).
  Both are re-verified against the independent conditions of the task
  statement before they are reported.

* **Time management** – the solver runs under an internal wall-clock budget
  (measured from the start of the process, larger for larger instances) and
  always writes a valid output file, also when it has to stop early.  Small
  problems are solved with a dense `numpy` factorisation and a pure-`numpy`
  input reader, so that `scipy` (and its ~0.4 s import cost) is not loaded at
  all; larger problems use the sparse LU of `scipy.sparse.linalg`.

## Files

| file | content |
| --- | --- |
| `run.sh` | entry point (execs `solver.py`) |
| `solver.py` | the complete solver (input/output, cones, interior-point method, certificates) |

## References

* Nesterov & Todd, *Nesterov-Todd scaling for the semidefinite cone*;
  Vandenberghe, *Lecture notes on interior-point polynomial methods*
  (cone scalings, primal-dual barrier formulation).
* Juntunen & Stenggård, *A primal-dual barrier method for nonsymmetric
  exponential-cone optimization* (exponential-cone barriers).
* Mehrotra, *On the numerical complexity of a primal-dual interior point
  method* (predictor-corrector).
* Dahl & Andersen, *A primal-dual interior-point algorithm for nonsymmetric
  exponential-cone optimization* (homogeneous self-dual embeddings and cone
  scaling points).
* Bauschke & Combettes / Vandenberghe & Boyd, *Farkas' lemma* and the
  primal-dual formulation of conic infeasibility certificates.
