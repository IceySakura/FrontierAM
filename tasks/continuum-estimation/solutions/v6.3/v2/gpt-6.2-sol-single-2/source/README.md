# Continuum estimator

Run `/bin/sh /workspace/submission/run.sh`. It reads
`/workspace/inputs/input.json` and writes a single finite JSON number in
`/workspace/result/output.json`, in the object `{"estimate": ...}`.
Two optional arguments override the input and output paths for local tests:

```sh
PATH=/workspace/runtime/bin:$PATH /bin/sh /workspace/submission/run.sh INPUT OUTPUT
```

The program uses the bundled Python 3.11, NumPy, and SciPy. No build,
downloads, or persistent data are needed. The shell entry point sets
numerical-library thread counts to one.

## Method

The program sorts the positive levels, works in units of the largest
level, and subtracts the finest observation before fitting. It treats the
limit as an unknown constant and compares models for the error that
vanishes at zero:

- Power ladders, irregular power mixtures, powers with logarithms, and
  correlated higher-order corrections.
- Separate regular and singular error contributions, as in composite
  quadrature, and inverse-power series tails.
- Sparse power models and a small set of more constrained shapes from
  numerical methods. These use projected residuals and a local Jacobian
  to assess whether an exact or near-exact fit is supported and stable.

For the broad models, the linear coefficients have Gaussian priors at a
common unknown scale. QR factorization conditions the model on the
observed differences; integrating the scale gives a Student predictive
distribution for the limit. Small deterministic grids and Sobol rules
integrate the leading order and other shape parameters. Models are
weighted by the marginal density of the observed differences.

The returned value approximately minimizes the posterior expected log of
absolute error, using the scoring floor to limit how much a prediction
can benefit from numerical precision. The model weights are generic,
not keyed to a particular set of levels, observations, or case IDs.
Four or five points do not determine an arbitrary smooth continuation;
when several error models are plausible, the method uses their combined
predictions. Constant data and numerical failures have a finest-value
fallback. A wall-clock guard leaves time to write the result on a slow
input.

## Local verification

```sh
sh /workspace/public/self_check.sh
```
