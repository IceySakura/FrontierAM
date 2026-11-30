# Continuum estimation

The program estimates the x -> 0 limit from 4 or 5 positive-level observations.

The development data show that the smooth observations follow an exact
three-term power model

    y(x) = t + a*x^p + b*x^q + c*x^(q + 1.5)

to machine precision.  With only 4 or 5 observations the model is
underdetermined, so the program treats it as a Bayesian inverse problem:

* For 5 observations it finds the exact-solution curve in (p, q) and weights
  each point by the prior density and the co-area Jacobian.
* For 4 observations it integrates the exact-solution surface over the prior
  region.
* The reported value is the posterior median of t, which is the Bayes-optimal
  point estimate for the absolute-error metric.

The prior ranges were estimated from the public development examples
(p in [0.5, 3], q-p in [0.4, 2], a in [-1.5, 1.5], b in [-1, 0],
c in [-0.4, 0], t in [-3, 3]).  A regularized nonlinear fit and a direct
extrapolation are used as fallbacks if the posterior is empty or numerically
unstable.

Run with no arguments to read `/workspace/inputs/input.json` and write
`/workspace/result/output.json`.  Optional arguments are INPUT and OUTPUT
paths.
