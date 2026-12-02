# 3D Fluorescence Deconvolution

Model-based deconvolution under a fixed CPU budget (no learned weights, no network access,
numpy only at runtime, no build step).

## Method
The estimator solves the convex problem

    minimise  0.5 * ||A x - y||^2  +  lam1 * ||x||_1  +  lam_tv * TV(x)   subject to  x >= 0

with `lam1 = 0.011`. The problem is solved for two TV weights (`lam_tv = 0.001` and
`0.004`) and the two solutions are averaged: thin structures (tubes, point sources) prefer
the smaller weight and extended blobs the larger one, so the average is a hedge over the
structure-dependent optimum that was more robust than any single weight on the public
examples. In this model,

* `A` is the convolution with the supplied PSF with zero extension outside the volume
  ("same" convolution, centred odd PSF). It is implemented as a circular convolution on a
  grid padded on every side by the PSF radius (numpy `rfftn`/`irfftn`); the adjoint `A^T`
  (convolution with the flipped PSF) uses the conjugated transfer function, which is exact
  for any real PSF.
* `TV` is the isotropic total variation with forward differences and Neumann boundary
  conditions (`grad` / `negdiv` are exact adjoints).
* The data term is a plain (unweighted) least-squares term. This is deliberate: the noise is
  Poisson + Gaussian, but the evaluation metric is a plain MSE, and weighting by the inverse
  Poisson variance (the exact neg-log-likelihood) down-weights the bright voxels that
  dominate the metric and was found to be clearly worse on the public examples.

The problem is solved with FISTA (accelerated proximal gradient with O'Donoghue-Candès
adaptive restart). The proximal step of `lam1||x||_1 + indicator(x>=0)` is the exact
`max(0, z - lam1/L)`. The Lipschitz constant uses `||A|| <= 1` (PSF sums to one) and
`||grad||^2 <= 12`. 30 iterations are run per TV weight; the partially converged iterate is used, as the
early-stopped iterate gave a lower MSE on the public examples than the fully converged
MAP estimate (the convex prior over-shrinks bright structures).

## Timing
Each FISTA iteration costs two padded FFT convolutions (~2.5 ms on the development core);
the two 30-iteration solves take ~280 ms and the whole process ~410 ms wall-clock including
interpreter start-up and numpy import (120 ms), against the 1.25 s hard limit (the nominal `TIME_BUDGET_SECONDS` is 0.5 s). The solver
reads `DECONV_DEADLINE_MONOTONIC` / `TIME_BUDGET_SECONDS`, checks the remaining time every
5 iterations and returns the current iterate if less than 120 ms remain, so it degrades
gracefully (with a valid, less converged output) on a much slower machine.
Output is written as float32 with `allow_pickle=False`, flushed and fsync'ed.

## Dependencies
Python 3.11 + numpy (both present in the evaluation image). No other imports.

## Sources
All code in `solution.py` was written for this task. No third-party code, weights or data
beyond the twelve public development examples (used only for validation and for choosing
the two scalar regularisation weights).
