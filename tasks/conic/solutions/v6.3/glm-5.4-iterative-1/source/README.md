# Conic Solver

## Usage

```
./run.sh --input INPUT.npz --output OUTPUT.npz
```

`run.sh` simply execs `python3 solver.py`.  There is no build step
(`build.sh` is not needed): everything is plain Python plus the NumPy and
HiGHS binaries that ship with the preinstalled SciPy.

## Dependencies

* Python 3.12
* NumPy 2.3.5 (preinstalled)
* SciPy 1.16.3 (preinstalled); only its bundled HiGHS 1.8.0 shared library
  is loaded, directly through `importlib`, so the SciPy Python package is
  never imported (this keeps process start-up around 0.25 s).

## Method

The problem is

```
min 0.5 x'Px + q'x   s.t.  Ax + s = b,  s in K
```

with `K` a product of zero, nonnegative, second-order, positive
semidefinite and exponential cones.

* If `K` contains only zero / nonnegative blocks the problem is an LP or a
  convex QP.  It is handed to HiGHS (bundled with SciPy) through its
  native `HighsLp` / `HighsHessian` interface.  The primal slack is
  recomputed as `s = b - Ax` so the equality residual is at round-off.
  When HiGHS reports infeasibility or unboundedness, a Farkas certificate
  is recovered from an auxiliary box-constrained LP, which yields vectors
  that satisfy the required normalised certificate conditions.
* All other instances are solved by a primal-dual interior-point method
  written in NumPy.  Each cone supplies the gradient and Hessian of its
  log barrier (nonnegative: `-sum log`, SOC: `-log(t^2-||v||^2)`,
  PSD: `-logdet`, exponential: `-log(w - v e^{u/v}) - log v`).  The
  Newton step uses a Mehrotra predictor-corrector with a fixed per
  iteration scaling matrix `G = mu * H(s)` and a condensed normal-equation
  system `P + A'GA`, plus a saddle-point correction for the zero-cone
  (equality) rows.  Step lengths are the exact fraction-to-the-boundary
  for each cone (quadratic for SOC, eigenvalue based for PSD, safeguarded
  bisection for the exponential cone).  Iterates are rescaled
  (column equilibration, uniform row scaling and objective scaling) when
  the raw data is badly scaled.

Convergence is declared only when the independent checker conditions
(primal/dual residual, cone defects and absolute or relative duality gap,
all at 1e-8) are met; otherwise the solver returns `unresolved`.

## References

* J. Nesterov and M. Todd, *Primal-dual interior-point methods for
  self-scaled cones*, SIAM J. Optim. 8 (1998).
* Y. E. Nesterov and A. S. Nemirovski, *Interior-Point Polynomial
  Algorithms in Convex Programming*, SIAM, 1994 (barrier Hessians).
* A. Domahidi, E. Chu and S. Boyd, *ECOS: An SOCP solver for embedded
  systems*, ECC 2013 (cone factorisation practice).
* Q. Huangfu and J. A. J. Hall, *Parallelizing the dual revised simplex
  method*, Math. Prog. Comp. 10 (2018) - HiGHS.
