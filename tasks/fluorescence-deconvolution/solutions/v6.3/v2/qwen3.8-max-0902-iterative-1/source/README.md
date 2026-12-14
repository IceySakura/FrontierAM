# 3-D Fluorescence Deconvolution under a Fixed CPU Budget

`solution.py` — single-file solver, NumPy only.

```sh
python3 -I -B solution.py INPUT.npz OUTPUT.npy
```

## Method

The forward model is `same` 3-D convolution with zero extension outside the
grid, then Poisson noise, additive Gaussian read noise, and clipping at zero.
The solver minimises, over nonnegative volumes,

    1/2 ||A x - y||^2  +  lam/2 ||L^(2s) x||^2  +  sum_i mu_i x_i

with `A` the convolution operator, `L` the 3-D finite-difference gradient and
`s = 2.5`.  It is solved by ADMM:

* **x-step** — `A^T A` and `L^T L` are both diagonalised by the DFT, so the
  step is an exact spectral solve, `X = (H* B) / (|H|^2 + lam |D(f)|^(2s) + rho)`,
  costing two real FFTs on the zero-padded grid `(Z+Kz-1, Y+Ky-1, X+Kx-1)`.
* **z-step** — the closed-form nonnegative soft-threshold `max(v - mu_i/rho, 0)`.
* **u-step** — the usual dual update.

Fifteen iterations are enough (verified flat out to 30 and to `rho` in
[0.1, 0.5]).  `A^T y` and the denominator are computed once and reused.

### Why this formulation

* **Richardson–Lucy is unusable here.** 30–45 % of the observed voxels are
  clipped to exactly zero; the multiplicative update drives those voxels'
  estimate permanently to zero and the whole volume collapses. Measured on the
  twelve development examples, 20 RL iterations score ~0.69 mean capped nMSE —
  worse than returning the observation unchanged (0.55).
* **Clipping rectifies the read noise into a spurious floor.** `E[max(0,n)] =
  0.4 sigma`, so dark regions carry a positive offset that plain least squares
  reproduces as a background up to 80x the true one (measured on the
  development examples: estimate 0.0153 against a true background of 0.0002).
  The L1 term removes exactly that floor.
* **But L1 also eats genuine smooth background.** So `mu_i` is ramped to zero
  where a 5x5x5 local mean of the observation is more than a few times the
  noise scale — averaging over ~125 voxels puts a real background well above
  the noise even when a single voxel does not. This alone was worth 0.007 mean
  nMSE on a 720-case simulation set and 0.017 on the twelve development
  examples (0.2225 -> 0.2154 and 0.2464 -> 0.2299).
* **Bias, not variance, dominates the residual error** (decomposition on the
  development examples: e.g. 0.44 bias against 0.10 noise on the hardest
  case), which is why a steeper penalty (`s = 2.5`, i.e. `|D(f)|^5`) beats a
  plain gradient penalty, and why debiasing / reweighted-L1 refits were tried
  and rejected — they made things worse (0.283 and 0.295 against 0.246).

### Per-case adaptation

Neither the photon budget nor the read noise is supplied, so both weights are
derived from the observation.

* **Noise scale `nu`.** A 3x3x3 high-pass of a PSF-blurred image is essentially
  pure noise, because the true image has already been blurred by the PSF. Its
  local energy `box3(hp^2)` is sampled at its median -- low enough to sit in the
  dimmer parts of the volume rather than on the bright structures -- and divided
  by 0.6817, the variance of `max(0, N(0,1))`, to undo the clipping.
  `nu` is a proxy for the local noise scale, not an unbiased read-noise
  estimate: across the twelve development examples it lands within a factor
  0.7-1.9 of the read noise fitted from the truths (median 0.84), running high
  exactly in the shot-noise-dominated cases. That turned out to be the right
  behaviour -- the threshold that minimises nMSE tracks `nu` closely -- and it
  beat both a pure read-noise estimate and a regression of local variance on
  local mean. Quantiles 0.3-0.6 of the local energy all score within 0.003.
* **`lam = 0.010 * (nu / 0.013)^1.2`**, floored at 5e-4.
* **`mu_i = k * nu * g_i`** with `g_i` the ramp above and `k` taken from
  `(0.40, 0.50, 0.62)`; the three solutions are averaged. The optimum in `k`
  is flat, so averaging is slightly more accurate than any single member and
  less sensitive to a mis-estimated `nu`.

All constants were fitted on 360-1080 simulated cases built by re-noising the
twelve development truth volumes through five of the development PSFs with
photon budgets G = 10..200 and read noise 0.005..0.07, i.e. spanning and
exceeding the range measured in the development data. They were then confirmed
on simulation sets built from independent noise seeds (0.2139 mean capped nMSE
on 720 cases, 0.2136 on a 360-case set) and on the untouched development cases
themselves (0.2289, against 0.2464 for a spatially uniform threshold and
0.2849 for the non-adaptive spectral filter).

Optima are flat, which is the main reason for trusting them on unseen cases:
+-20 % in `lam`, `k`, the ramp end-points and the noise quantile each move the
mean by less than 0.003, and a per-noise-group oracle over the whole (k, ramp)
grid is only 0.003 below the single global setting, so no regime-dependent
scheduling is warranted.

Rejected after measurement: EM with an explicit censored-Gaussian likelihood
(0.30 -> 0.31, the background bias it removes is worth less than the extra
smoothing it forces); inverse-variance weighting for the shot noise (0.30 ->
0.32); TV in place of the smoothness penalty (0.285 -> 0.329); a ridge term
(0.2458 -> 0.2463 at its best, and 0.2836 at weight 0.1); extrapolating the
read noise from a regression of local variance on local mean (0.246 -> 0.334);
an axial/lateral anisotropic penalty (0.2136 -> 0.2151 at best); and rebuilding
the threshold ramp from the first-pass estimate instead of the observation
(0.2136 -> 0.2234).

## Dependencies

* Python 3 standard library and NumPy only (developed against numpy 1.26.4).
* No SciPy, no PyTorch, no network access, no data files, no shipped weights.
  (`import scipy.ndimage` costs 0.12 s of the budget and `import torch` 1.3 s —
  more than the whole limit — so both were ruled out.)
* `build.sh` is a no-op: nothing needs to be compiled or downloaded.

## Numerical and timing safety

* Single-threaded NumPy only; the FFT backend (pocketfft) does not thread and
  no BLAS routine is used.
* Measured wall clock is **0.246 s** per case including interpreter start-up,
  NumPy import, reading the `.npz`, writing and fsyncing the `.npy`, and normal
  exit — a 5x margin under the 1.25 s limit. Nothing is cached between cases.
* `DECONV_DEADLINE_MONOTONIC` and `TIME_BUDGET_SECONDS` are read at import; a
  0.30 s safety margin is subtracted. The plain spectral (linear) estimate is
  computed first and kept as the result, then each ADMM member is added only
  while at least 0.12 s remain, and the ADMM loop itself re-checks the clock
  every four iterations. So a slow machine degrades to fewer ensemble members,
  then to the linear estimate, never to a timeout.
* The output is always finite, nonnegative `float32` of the input shape,
  `nan_to_num`-cleaned, flushed and fsynced. Any unexpected exception falls
  back to a guaranteed-valid output and exits 0 rather than exiting abnormally.
* Degenerate inputs are safe: an all-zero observation gives `nu = 0`, which
  yields the floored `lam` and a zero threshold, and an all-zero output.

## Sources

All code was written for this task. No third-party weights, models or data are
shipped, and nothing is read from outside the input path given on the command
line.
