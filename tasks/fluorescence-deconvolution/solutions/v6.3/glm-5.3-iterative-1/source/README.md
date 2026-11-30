# 3D fluorescence deconvolution

`solution.py` — a single file, pure numpy (scipy is *not* imported: interpreter
start-up is part of the measured wall clock).

```
python3 -I -B solution.py /abs/path/raw.npz /abs/path/pred.npy
```

No build step, no offline assets, no data files. Everything the program needs is
derived from the single input file it is given.

## Forward model (reverse engineered from the twelve public examples)

    y = clip( A x + n , 0 )
    A  = 'same' linear convolution with zero extension (odd, centred psf)
    n  = N(0, sigma)  +  (Poisson(gain*c) - gain*c)/gain     with c = A x

The two noise regimes of the generator are `sigma = 8e-3` (gain ~ 90) and
`sigma = 2.5e-3`... more precisely 2.5e-2 (gain ~ 22). About half of the
background voxels are clipped at zero, which is a strong and usable signal.

`sigma` is recovered from the observation alone with a CDF-ratio estimator: for
a clipped Gaussian `n(0 < v <= tau) / n(v == 0) = erf(tau / (sigma*sqrt(2)))`,
so the ratio of the number of voxels below a small quantile to the number of
exact zeros gives sigma (accurate to ~2 % on all public examples). The Poisson
gain is then inferred from sigma (its exact value moves the result by only a few
per cent). A direct simulation check (Poisson + Gaussian + clip on the known
clean volume) reproduces the observed mean/std/zero-fraction of every public
case, which validates the model.

## Estimator

Penalised maximum likelihood with a **censored ("tobit") Gaussian likelihood**:

    min_{x>=0}  sum_i NLL_i((A x)_i) + lam * TV(x) + mu(x) * |x|_1

* A voxel with `y == 0` contributes `-log Q(c/s)` instead of `(0-c)^2`: it is
  evidence that the *latent* value was negative, not an observation of zero.
  This removes the `sigma/sqrt(2 pi)` positive background bias of a plain
  least-squares fit, which is a large fraction of the signal in the dim cases.
* Per-voxel variance `sigma^2 + c/gain` (heteroscedastic); the quadratic model
  of the NLL is refitted every 25 sweeps (IRLS-style working weights/targets).
* **anisotropic TV** (separate l1 per axis - a cheaper prox and at least as
  accurate here) plus an l1 term, non negativity.

**Solver** - Chambolle-Pock primal dual with `K = [A ; grad]`.  The data term is
kept in the *dual*: its convex conjugate is quadratic, so the prox is a one
liner, and the brutal conditioning of the data term (curvature `1/sigma^2` up to
1.5e4) never slows the iteration down (a plain FISTA/gradient scheme needs
orders of magnitude more iterations for the same accuracy).

**Three sweeps with a restart in between** (`170 + 60 + 60` iterations).  After
each sweep the estimate is

1. low-pass filtered with a radial Tukey window in frequency (pass band up to
   0.18 cycles/voxel, cosine roll-off to 0.45; 0.22/0.55 for small isolated
   blobs - decided by the effective support volume `(sum x)^2 / sum x^2`, which
   separates the point-like cases from extended structures), applied through a
   padded FFT with a *periodic* extension (a zero extension darkens the rim,
   which showed up as a systematic bias in the boundary cases), and
2. globally rescaled by the ML amplitude (`argmin_alpha sum_i NLL_i(alpha*(A x)_i)`,
   a 1-D convex problem, 2 Newton steps).

The MAP estimate of a penalised problem is both too sharp at mid frequencies and
too noisy at high ones (the radial low-pass fixes the spectral shape) and is
shrunk by the l1/TV penalties (the ML rescale undoes exactly that part of the
bias).  Re-starting the primal-dual iteration from that cleaned, re-scaled
estimate is worth ~6 % nMSE over one long sweep.

**Regularisation scaling.**  `lam` is scaled by the psf width
(`0.0065*exp(-1.106*sigma_geo^2)`, `sigma_geo` from a log-quadratic fit of the
psf marginals): the data term's spectral weight is
`w*|P(omega)|^2 = w*exp(-omega^2 sigma^2)`, so the crossover with the TV term -
which happens near the cut-off frequency - is psf-width dependent but *noise*
independent (the weights already carry the noise).  The l1 weight is additionally
scaled by the local coverage `A^T 1` (exponent 0.7): the normal operator is weaker
near the faces, so an unweighted l1 over-shrinks there (that was the rim bias of
the boundary cases).

## Cost

Per primal-dual sweep: two exact convolutions plus ~27 element-wise array
operations.  A convolution with a separable psf is three dense mat-muls against
folded banded Toeplitz matrices (the zero padding is folded into the matrix, so
no padded copies are needed) - ~0.18 ms per 3-D convolution in float32.
Non-separable psfs fall back to a truncated separable SVD expansion or, failing
that, a zero padded numpy FFT convolution, with fewer sweeps.

Wall clock per case: **0.36-0.38 s** (0.09 s numpy import + ~0.24 s compute +
output), inside the 0.5 s limit with a wide margin.  A monotonic-clock deadline
(`DECONV_DEADLINE_MONOTONIC` if provided, otherwise a self-imposed cap taken
*before* the numpy import, so a slow import can only shrink the compute, never
the total) truncates the sweep loop every 4 iterations, and the (cheap)
post-processing is skipped if the process is already past its budget; any
unexpected error falls back to writing a clipped copy of the observation, so the
output contract (float32, finite, non negative, right shape, no pickle) is always
satisfied.

## Tuning

All constants (`lam`'s psf law, `mu`, the cut-offs, the sweep split, the
coverage exponent) were tuned by grid search on the twelve public examples only.
No hidden data, no stored answers, no state between cases.
