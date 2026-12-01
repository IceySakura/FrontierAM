# 3D Fluorescence Deconvolution — submission

## Method (model-based, no trained weights, no external assets)

1. **Noise identification.** The observation is `Kx` corrupted by Poisson shot noise,
   Gaussian read noise and clipping at zero. A noise scale is estimated from the low
   positive voxels: for `N(0, s)` clipped at zero the positive part is a half-normal
   whose 25th percentile is `0.3186 s`. This statistic cleanly separates the two
   noise regimes of the data (background std 0.0047 vs 0.0145 in the public set).
2. **Background removal.** Clipping leaves a positive background with mean
   `s * sqrt(2/pi)`; it is subtracted (and the result clipped at zero) before
   deconvolution so that Richardson–Lucy flux conservation does not turn background
   into false structure.
3. **Regularised Richardson–Lucy.** Multiplicative Poisson updates
   `x <- x * K^T(y / Kx) / (K^T 1 + lam * |grad TV(x)|)` with an isotropic-magnitude
   TV prior in the denominator (`eps`-smoothed). `lam` is proportional to the
   estimated noise scale, so smoothing adapts to the noise regime.
4. **Stopping rule.** The iteration count is derived from the noise level
   (`clip(0.50/s, 8, 28)` where `s` is the estimated noise scale): low-noise cases
   benefit from many sharpening iterations, high-noise cases must stop early. A wall-clock guard reads
   `DECONV_DEADLINE_MONOTONIC` / `TIME_BUDGET_SECONDS` and stops with a reserve.
5. **Safety.** A valid nonnegative float32 output is written after initialisation and
   refreshed every 4 iterations, so the case can never end without a valid file.

The forward operator is the zero-extension `same` convolution implemented with
numpy's pocketfft (real FFTs on the `(N+P-1)` grid); the adjoint is the conjugate
kernel with the corresponding crop. Everything is float64.

## Dependencies

* Python 3.11, `numpy` 1.26 (installed in the environment). No `scipy`, no compiled
  extensions, no network, no offline assets. `build.sh` is not needed and not shipped.

## Usage

```
python3 -I -B solution.py /absolute/path/raw.npz /absolute/path/pred.npy
```

Reads `observed` (Z,Y,X) and `psf` from the `.npz`, writes one float32 `.npy` of
shape (Z,Y,X), finite and nonnegative.

## Development results (public set, 12 cases, full process wall time)

mean nMSE 0.131, max wall 0.29 s / case (limits: 1.25 s hard, 0.5 s nominal).

Public case nMSE: 01 0.030, 02 0.115, 03 0.055, 04 0.273, 05 0.112, 06 0.230,
07 0.053, 08 0.139, 09 0.037, 10 0.218, 11 0.149, 12 0.167.

Robustness checks performed: missing env vars, already-expired deadline (writes the
safe fallback and exits in 0.12 s), non-cubic volumes with non-cubic PSFs, all-zero
input, 64^3 volumes with 11^3 PSF (0.42 s, deadline guard engages).
