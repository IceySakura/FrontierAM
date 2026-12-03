# Continuum estimation

## Running

```sh
/bin/sh /workspace/submission/run.sh
```

The program reads `/workspace/inputs/input.json` and writes the finite
number `estimate` to `/workspace/result/output.json`. It creates the
result directory if necessary. For local use, pass input and output
paths as the first two arguments and put `/workspace/runtime/bin` on
`PATH`. The program uses only the supplied Python, NumPy, and SciPy
runtime, with one computational thread. It needs no build step or cache.

## Method

The estimator sorts the levels and works with differences in the observed
values, so a shift in the ordinates is not mistaken for a convergence
term. The levels are normalized by the coarsest level. The models
include integer and free leading orders, sparse power expansions,
logarithmic corrections, and rational factors. When the spacings are
consistent with reciprocal integer subdivision counts, the estimator
also considers quadrature, time-stepping, and sum-tail error profiles.
Those profiles are hypotheses compared with the generic expansions, not
assumptions about which calculation produced the input.

For each candidate basis, a small QR factorization integrates out the
linear coefficients and their overall scale. Candidate leading orders
are integrated numerically, with extra resolution around sharp
likelihood peaks. The resulting limit predictions are combined by
minimizing an approximation to expected logarithmic error, with an
allowance for disagreement among models. This favors accurate
predictions when a short expansion is well supported without assuming
that four or five values determine a unique expansion.

Run `sh /workspace/public/self_check.sh` to check the public examples.
