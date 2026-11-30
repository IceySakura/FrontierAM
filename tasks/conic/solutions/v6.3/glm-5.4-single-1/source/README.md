# Conic Solver

## Running

```sh
./run.sh --input INPUT.npz --output OUTPUT.npz
```

The entry point is `run.sh`, which execs `python3 solver.py`.  The solver is
self-contained and uses only NumPy, SciPy, and SciPy's bundled HiGHS 1.8
(`scipy.optimize._highspy`).  No network access or external packages are
required.

## Method

* **Zero and nonnegative cones (LP/QP).**  The problem is passed directly to
  SciPy's native HiGHS 1.8 through its low-level `HighsLp`/`HighsHessian`
  interface.  Tight feasibility and optimality tolerances are used.  The
  returned point is polished by an active-set KKT solve: zero-cone rows are
  always active, tiny-slack nonnegative rows are active, and violated inactive
  rows are added iteratively.  This removes the small dual residual and duality
  gap left by HiGHS's interior-point QP solution.
* **Infeasibility certificates.**  For LP/QP, `primal_infeasible` and
  `dual_infeasible` certificates are found by auxiliary HiGHS LPs.  The primal
  certificate maximizes `-b'z` over `A'z=0`, `z` in the dual cone and
  `|z|_inf <= 1`; the dual certificate minimizes `q'x` over `Px=0`,
  `Ax+s=0`, `s` in the primal cone and bounded `x,s`.
* **SOC, PSD, exponential cones.**  A best-effort primal-barrier
  path-following interior-point solver (`conic.py`) is included.  It uses the
  log barriers for the nonnegative, second-order, positive-semidefinite, and
  exponential cones, eliminates the dual variable as `z = -mu grad phi(s)`, and
  solves the condensed Newton system with dense Cholesky/saddle solves.  The
  implementation is guarded by a strict internal residual check; if it cannot
  meet the checker tolerances it returns `unresolved` rather than an invalid
  answer.

## Numerical notes

* The PSD vector encoding follows the contract: upper triangular by columns,
  with off-diagonal entries multiplied by `sqrt(2)`.
* The exponential barrier is
  `-log(w - v exp(u/v)) - log v`, differentiated analytically.
* All returned vectors are checked in the original problem coordinates with
  the same normalization as the independent checker before being emitted.

## References

* HiGHS 1.8.0, `scipy.optimize._highspy` (LP/QP).
* Nesterov, *Introductory Lectures on Convex Optimization* (barrier methods).
* O'Donoghue, Chu, Parikh, Boyd, *Conic Optimization via Operator Splitting and
  Homogeneous Self-Dual Embedding* (conic formulations and certificates).
* Andersen, Roos, Terlaky, *On implementing a primal-dual interior-point method
  for conic optimization*.
