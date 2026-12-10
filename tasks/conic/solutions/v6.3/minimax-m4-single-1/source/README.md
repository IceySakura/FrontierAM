# Conic solver (zero / nonnegative / SOC / PSD / exponential)

Solves

    min  1/2 x'Px + q'x + c0      s.t.  A x + s = b,  s in K

and writes `solved` / `primal_infeasible` / `dual_infeasible` / `unresolved`
in the NPZ result format of the task.

## Run

    ./run.sh --input INPUT.npz --output RESULT.npz

`run.sh` execs `python3 solver.py` with the arguments forwarded (single
threaded BLAS).  No build step is needed (`build.sh` is intentionally absent:
nothing is compiled and no dependency is installed).

## Dependencies (preinstalled, pinned)

Python 3.12.14, NumPy 2.3.5, SciPy 1.16.3 (HiGHS through
`scipy.optimize.linprog`, SuperLU through `scipy.sparse.linalg.splu`,
LAPACK through `scipy.linalg`).  Nothing else is required and nothing is
downloaded.

## Method

1. **Pure LPs** (only zero + nonnegative cones and `nnz(P) == 0`) are solved
   by HiGHS (`scipy.optimize.linprog`, tight feasibility tolerances).  The
   returned primal/dual pair is re-checked with an exact implementation of the
   acceptance conditions before it is written.  When HiGHS reports
   infeasibility/unboundedness, two auxiliary bounded LPs are solved to obtain
   the certificates required by the task:
   * `min b'z` s.t. `A'z = 0`, `z_nn >= 0`, `-1 <= z <= 1` (primal
     infeasibility certificate),
   * `min q'x` s.t. `A_nn x <= 0`, `A_z x = 0`, `P x = 0`, `-1 <= x <= 1`
     (dual infeasibility certificate).
   Both certificates are validated with the task's exact conditions; if the
   validation fails the general solver below is used as a fallback.

2. **General conic problems** are solved by an infeasible-start primal-dual
   interior point method with a Mehrotra predictor-corrector:
   * nonnegative, second-order and PSD cones use Nesterov-Todd scaling
     (closed form for the nonnegative cone, the Lorentz-boost form
     `W = sqrt(c) * Lambda(w)` for the second-order cone, and the matrix
     geometric-mean scaling `X S X = Z`, `W = X^{1/2} (x) X^{1/2}` for the PSD
     cone);
   * the exponential cone uses the Hessian of the self-concordant barrier
     `phi(u,v,w) = -log(v log(w/v) - u) - log(v)` as scaling, with the
     complementarity linearised around the barrier central path
     `z = -mu grad phi(s)`; the step length is obtained by bisection on the
     exact interior predicate of the primal and dual exponential cones;
   * the Newton system is reduced to `(P + A_c' H^{-1} A_c, A_e'; A_e, 0)`,
     where `H^{-1}` is applied blockwise (diagonal for nonnegative, rank-2
     update `I + U D U'` for second-order, 3x3 blocks for exponential, and
     batched `X M X` products for PSD), factorised densely for small systems
     and with SuperLU otherwise, with a small proximal regularisation;
   * termination uses an exact re-implementation of the acceptance conditions
     (primal/dual residual, per-block cone defects, absolute/relative gap)
     with a safety margin below `1e-8`; primal/dual infeasibility
     certificates are extracted from the iterates and validated with the
     task's certificate conditions.

## Known limitations

* The conic interior point path is still under development: the PSD and
  exponential scalings and the degenerate (boundary-optimum) step control are
  not yet reliable, so instances from the `soc`, `psd` and `exponential`
  groups frequently end as `unresolved`.  The LP path (HiGHS) is robust, and
  quadratic problems with only zero/nonnegative cones are solved by the
  interior point path when it converges.
* Large instances are limited by the Python/SciPy sparse factorisation; the
  normal-equations reduction is used, which can fill in for problems with
  dense columns.

## References

* Y. Nesterov, M. Todd, *Primal-dual interior-point methods for self-scaled
  cones*, SIAM J. Optim. 8 (1998).
* A. Domahidi, E. Chu, S. Boyd, *ECOS: An SOCP solver for embedded systems*,
  ECC 2013 (second-order and exponential cone scalings).
* L. Vandenberghe, *The CVXOPT linear and quadratic cone program solvers*,
  2010 (Nesterov-Todd scaling formulas).
* P. Goulart, Y. Chen, *Clarabel: An interior-point solver for conic programs
  with quadratic objectives*, 2024.
* S. Mehrotra, *On the implementation of a primal-dual interior point method*,
  SIAM J. Optim. 2 (1992).
