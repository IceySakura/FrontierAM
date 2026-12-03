# Cubature under a fixed evaluation budget

`run.sh` reads the JSON-lines protocol on stdin and writes the estimate to stdout.

## Method

The estimator is a **control variate built from a fitted surrogate**:

    estimate = integral(m) + mean_i w_i (f(x_i) - m(x_i))

* `m` is a ridge-regularised least-squares fit on a feature dictionary whose
  features all have *exact* integrals over the cube: multivariate Legendre
  products (additive, pairwise and total-degree blocks) plus axis-aligned hinge
  features `max(x_j - c, 0)`, which let the surrogate follow kinks and steps
  that polynomials cannot represent.
* The residual term is a quasi-Monte Carlo (scrambled Sobol') or tensor
  Gauss-Legendre mean, so the estimator stays consistent even when the
  surrogate is useless, and `integral(m)` is exact.

Two choices are made per instance from the data alone:

1. the ridge strength, and
2. which dictionary (of a dimension-dependent set) to use,

both by K-fold **cross-validation of the control-variate integral itself**
rather than of pointwise prediction: the fold estimates of the integral are
compared by their spread, which is a direct proxy for the integration error.
This is what makes the method collapse gracefully to plain quadrature when the
surrogate does not help (e.g. smooth functions in low dimension, where a tensor
Gauss-Legendre rule is already exact) and lean on the surrogate when it does.

Design by dimension: tensor Gauss-Legendre for d=2 (high-order resolution of
smooth structure), scrambled Sobol' for d>=3.

## Safety

* Queries are batched to at most 512 points and never exceed `budget`.
* Every candidate estimate must be finite and lie inside the observed range of
  the function; otherwise the plain design mean is used.
* A deadline aborts model selection early; any unexpected exception falls back
  to the mean of the values obtained so far, so a finite estimate is always
  written.
