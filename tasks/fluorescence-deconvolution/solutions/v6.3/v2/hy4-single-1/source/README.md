# Three-dimensional fluorescence deconvolution

`solution.py` is a self-contained, single-threaded CPU solver.  It is invoked as

```sh
python3 -I -B solution.py INPUT.npz OUTPUT.npy
```

and writes one finite, nonnegative `float32` array with the same shape as
`observed`.

## Method

* **Exact forward/adjoint operator.** The centred odd PSF is embedded around the
  frequency origin of a zero-padded grid of size `N + K - 1` (40³ for the
  standard 32³ / 9³ input).  A real FFT gives `H`; convolution is
  `irfftn(rfftn(x) * H)` cropped to the observed grid and its adjoint is the
  same operation with `conj(H)`.  This reproduces zero-extension / `same`
  convolution exactly, including the boundary sensitivity loss.
* **Censored-noise likelihood.** Photon counts plus read noise, clipped at zero,
  bias empty regions positive.  The read-noise scale is estimated from the MAD
  of first differences.  Positive observations are debiased by `0.25 sigma`;
  clipped zeros are replaced by a negative censored target whose strength grows
  with the observed fraction of zeros (`-(1 + 2 f0) sigma`).  This turns the
  clipped likelihood into a quadratic data term without amplifying noise into a
  spurious background.
* **Regularised ADMM reconstruction.** The objective is a weighted quadratic
  data term plus a Tikhonov spectral penalty (`lambda (1+|k|^2)^1.5`), an
  isotropic total-variation term and nonnegativity.  The quadratic x-step is
  solved by a warm-started conjugate gradient preconditioned in the Fourier
  domain; the z-step is a short primal-dual TV proximal operator.  Each CG
  iteration uses two FFT convolutions, so the whole reconstruction takes well
  under 0.3 s.
* **Post-processing.** One separable binomial smoothing pass removes the last
  deconvolution ringing; high-frequency detail is kept only where it exceeds
  `8 sigma` (soft shrinkage), and a fixed 1.2 amplitude correction compensates
  the systematic shrinkage of bright structures.

A cheap linear Tikhonov estimate is written immediately as a fallback and is
overwritten by the ADMM result.  All iteration loops check
`DECONV_DEADLINE_MONOTONIC` (with a 0.14 s safety margin) so the process always
exits normally.

## Dependencies and sources

* Python 3.11, NumPy 1.26.4, SciPy 1.12.0 (`scipy.fft` only).  Nothing else is
  imported at run time; no network, no compiled extension, no offline weights.
* All parameters were tuned on the twelve public development cases in
  `/workspace/public-dev` using `check.py`.  No generator, hidden case, or
  cross-case information is used.  The implementation is original and uses only
  standard published ingredients (Wiener/Tikhonov filtering, Richardson–Lucy's
  censoring idea, Chambolle–Pock TV denoising, ADMM / plug-and-play splitting,
  wavelet-style soft thresholding).
* `build.sh` is not provided: no build step is needed.

## Development measurements

Full process (`python3 -I -B`, including interpreter start, imports, I/O and
normal exit) on the twelve public examples: 0.56-0.62 s, against the 1.25 s
limit.  Mean capped nMSE on those examples: 0.166.
