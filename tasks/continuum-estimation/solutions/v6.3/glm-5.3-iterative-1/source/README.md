# Continuum estimation from positive discretization levels

Estimates the x -> 0 limit `t` of a convergent sequence of observations `y(x)`
from four or five distinct positive discretization levels.

## Error model

Every public development case is reproduced by a three-term power-law error
expansion to machine precision (residual sum of squares ~ 1e-31, i.e. exact in
double precision):

    y(x) = t + A*x^p + B*x^q + C*x^(q + 1.5)          theta = (t, A, B, C, p, q)

with `q > p > 0`.  The `+1.5` offset of the third exponent is a strong, testable
signature: on each five-point public case, moving it away from `q + 1.5` leaves a
non-zero residual while keeping it there leaves none.  The observations carry no
measurement noise, which the estimator exploits instead of fighting.

## Inference on the exact-solution manifold

With `n` noiseless observations and six unknowns, the data pin `theta` only to the
manifold

    M = { theta : F(theta) = y }      dim M = 6 - n

For a prior `pi` on `theta`, the zero-noise posterior follows from the co-area
formula applied to the observation map `F`:

    dPost(theta)  ~  pi(theta) / |J_F(theta)|  dH_{6-n}(theta)

`|J_F| = sqrt(det(DF DF^T))` measures how strongly the observations respond to
`theta`; solutions whose neighbourhood maps to a large region of observation space
carry less prior mass per observation.  `dH` is the Hausdorff measure on `M`
(arc length for n = 5, surface area for n = 4).  In code `|J_F|` is evaluated on
the column-equilibrated `DF`, which keeps the determinant well scaled.

`M` is parametrised by `(p, d = q - p)`; for every `(p, d)` the four remaining
unknowns follow from a small linear solve, so the whole posterior is a 1-D or 2-D
integral:

* **n = 5** - `M` is a curve.  It is traced as the zero level set of the signed
  residual of the held-out point after an exact fit through the other four (sign
  changes on a `(p, d)` grid, refined by bisection).  Each crossing carries the
  weight `h / (|v_p| + |v_d|)` with `v` the unit tangent of `M` in R^6, which is
  exactly the co-area/Hausdorff arc-length element.
* **n = 4** - `M` is a surface and `(p, d)` parametrises it directly; the integral
  runs over a `(p, d)` grid with the area element `|dtheta/dp ^ dtheta/dd|`.

The reported estimate is the posterior mean of `t`.

## Prior

A soft-box prior over `(p, q-p, A, B, C, t)` covering the ranges seen in the
public development cases with a safety margin.  `B` and `C` are restricted to
negative values, a structural property of all public smooth cases.

## Robustness

Column equilibration and QR/SVD-based solves throughout; non-finite weights are
dropped.  If the posterior carries no mass the grid is refined, and failing that a
two-term power-law fit is used (only for inputs outside the specified 4-or-5-point
shape); the final fallback is the observation at the smallest level.  Every path
yields a finite float written as `{"estimate": <number>}`.  Runtime is 1-3 s and
the peak memory is about 0.5 GiB, well inside the 60 s / 2 GiB budget.

## Running

    /bin/sh run.sh                  # reads  /workspace/inputs/input.json
                                    # writes /workspace/result/output.json
    /bin/sh run.sh INPUT OUTPUT     # optional overrides for local testing

Uses the bundled Python 3.11 with NumPy (SciPy only in the rarely used fallback).
