# Three-dimensional fluorescence deconvolution (v2)

## Summary

`solution.py` recovers the nonnegative clean volume from one blurred, noisy
observation volume and its point-spread function. It is a single
self-contained Python file with **no offline weights and no dependencies
beyond NumPy and SciPy** (both listed in the task `requirements.txt`).
Measured on the twelve public development cases the mean capped nMSE is
**0.279** (all-zero output is 1.0, 20 Richardson–Lucy iterations measures
0.694 on the same cases), and one case takes ~0.26 s end-to-end including
interpreter start and imports — a ~5x margin under the 1.25 s limit.
Edge cases (all-zero input, delta PSF, unnormalised PSF, other volume
shapes, values spanning 1e-9 to 1e3, already-expired deadlines) were all
checked to produce a valid output and a normal exit.

## Method

The forward model is the exact `same` convolution with zero extension,
followed by Poisson + Gaussian noise and clipping at zero. The solver is a
noise-aware Richardson–Lucy (RL) scheme with four per-case adaptations:

1. **Exact FFT operator.** The linear operator and its true adjoint are
   zero-padded real FFTs of size `(Nz+Mz-1, ...)`. The adjoint of `same`
   convolution is `same` correlation, which equals the forward convolution
   of the reversed PSF; both OTFs are precomputed once. Both were verified
   against `scipy.ndimage.convolve/correlate` (`mode='constant'`) to machine
   precision, including for strongly asymmetric (tilted) PSFs, and the
   adjoint identity `<Ax, y> = <x, A^T y>` holds exactly. One RL iteration
   costs four float32 FFTs of 40^3 (~1 ms).

2. **Read-noise / clipping-bias correction.** Clipping
   `Poisson(g c)/g + N(0, sigma)` at zero makes the observation positively
   biased, which inflates any plain RL reconstruction (largest at low photon
   budgets, where the raw observation can be worse than an all-zero output).
   `sigma` is estimated from the observation alone: signal-free voxels
   observe `max(0, n)`, a distribution with an atom of 1/2 at zero whose
   75th percentile is `0.6745 sigma`; with `p0` the fraction of exactly-zero
   voxels the signal-free fraction is `~2 p0`, so the `0.75 * 2 p0` quantile
   of the volume estimates `0.6745 sigma` (validated against truth-derived
   values on the development cases, ratio 0.90–0.94 before the 1.09
   calibration). A constant background `b = 0.44 sigma` is added to the
   predicted mean inside the RL update, removing the systematic offset of
   the reconstruction.

3. **Stopping rule.** Regularisation is by early stopping. The optimal RL
   iteration count was measured per development case and is dominated by the
   PSF blur width, so the count is `round(0.45 * S)`, `S` being the PSF
   second moment `sum_h h |centre(h)|^2`, clipped to [1, 24]. With this rule
   the development error (0.2785) is within 1.5% of the oracle that picks
   the best iteration count per case (0.2747).

4. **Amplitude (contrast) restoration.** Early stopping leaves the iterate
   damped, `x_k ~ T_k(H) x_true`: peaks too low, background too high. The
   damping is estimated self-consistently as the regression slope of the
   (background-corrected) observation on the modelled observation `A(x)`
   (equal to `1 / T_k` in the linearised regime) and undone as a
   mean-preserving stretch, clamped to [0.6, 2.0]. This step alone lowers the
   development error from 0.302 to 0.289.

The iteration starts from a constant equal to the observation mean (much
better than starting from the observation itself, which amplifies the noise),
is clamped nonnegative each step, and is protected by NaN/Inf guards.

## What was tried and rejected (measured on the development cases)

* Total-variation post-denoising (Chambolle) and RL-TV: consistently worse
  at every noise-scaled weight — the specimens are not piecewise constant.
* Wiener / Tikhonov linear filters, including per-case oracle power
  spectra: far worse (0.85–0.95) — the volumes are sparse and strongly
  non-stationary, so linear estimators blur the structures away.
* The exact clipped-Gaussian mean function in place of the constant
  background offset: within 0.001 of the constant offset, so the simpler
  model was kept.
* Starting the iteration from the observation, thresholding the output,
  averaging trailing iterates: all worse.
* Additional RL iterations beyond the stopping rule: monotonically worse.

## Robustness

* The process honours `DECONV_DEADLINE_MONOTONIC` (falling back to
  `TIME_BUDGET_SECONDS`) and breaks out of the iteration loop 0.18 s before
  the deadline; the output is always written, flushed and fsynced.
* Any failure in the main path falls back to writing the (nonnegative,
  finite) observation itself, so the output contract is always met.
* Works for any input shape and any odd PSF side lengths; the PSF is
  renormalised to unit sum.
* All parameter decisions use float64; the heavy FFT work is float32. Peak
  memory is a few 40^3 float32/complex64 arrays (< 10 MB).

## Sources

* Richardson–Lucy deconvolution (Richardson 1972, Lucy 1974) with a constant
  background term — the standard treatment of a known additive background in
  Poisson data.
* Early stopping as regularisation, with the stopping count and the
  constants (`BG_MULT`, `K_PER_MOMENT`, `SIGMA_CAL`, the stretch clamp)
  selected on the twelve public development cases only.

No build step is needed (`build.sh` is intentionally absent). No network
access, no cross-case state, no cached answers: each run reads only its own
input file.
