# 3-D Fluorescence Deconvolution under a Fixed CPU Budget

`solution.py` — one reusable, self-tuning deconvolution estimator.

```sh
python3 -I -B solution.py INPUT.npz OUTPUT.npy
```

## Dependencies and sources

**None beyond the preinstalled `numpy` (1.26.4).** No network access, no package
downloads, no shipped weights, no cached answers, no cross-case state. Every
number the algorithm uses is derived at run time from the supplied `observed`
volume and `psf` of the current case only.

`scipy` and `torch` are present in the image but deliberately **not** imported:
their import cost (~0.20 s and ~1.08 s measured with `python3 -I -B`) would
consume a large share of the 1.25 s per-case budget for no accuracy gain. The
one thing scipy would have been used for, the inverse normal CDF, is done with
a 50-step scalar bisection on `math.erf`.

`build.sh` is a no-op validator (see below); nothing needs to be compiled or
downloaded.

## Method

The observations are heavily noise dominated. On the public examples 5–46 % of
the voxels of `observed` are clipped to exactly zero and the residual standard
deviation is often several times the mean forward-projected signal. In that
regime Richardson–Lucy amplifies noise almost immediately (20 iterations scores
≈ 0.69 mean capped nMSE on `public-dev`, worse than returning `observed`
itself at ≈ 0.55). What pays is a strongly shrunk, **bias-corrected** Wiener
filter whose spectral shape is measured from the data.

1. **Rectification (clipping) bias removal.** With `y = max(z, 0)` and
   `z ~ N(mu, s^2)` treated as homogeneous, the two observable moments
   `p0 = P(y == 0)` and `E[y]` pin down `mu` and `s`: with `u = Phi^{-1}(p0)`,
   `E[y] = s*(phi(u) - u*(1-p0))` and `mu = -s*u`. Subtracting `E[y] - mu`
   removes the upward DC bias that clipping introduces — without it every
   deconvolution systematically overshoots, because the noiseless forward
   projection is *smaller* on average than the rectified observation. On the
   public examples this closed-form offset reproduces the oracle offset (the
   one computed from the hidden truth) to three decimal places, and drops the
   mean capped nMSE from 0.277 to 0.243 by itself.

2. **Noise power `V`.** The PSF is a low-pass operator, so inside the stop band
   of the OTF the data carry only noise. `V` is the median of a lightly smoothed
   periodogram over the 10 % of frequencies with the smallest `|H|^2`. Using a
   percentile rather than a fixed `|H|^2 <= 0.02*max` threshold is what keeps
   the estimate defined for a near-delta PSF (public `case_10`), where a fixed
   threshold selects an empty band and the noise power collapses to zero.

3. **Signal power and Wiener weight.** `S = (smooth(|Y|^2) - vf*V)_+`,
   `W = S/(S+V)`. Smoothing the single-realisation periodogram with a periodic
   5-tap separable moving average is what makes the PSD estimate usable.
   `vf = 1.35 > 1` deliberately over-subtracts the noise floor: the public-case
   sweep showed uniformly better MSE with extra shrinkage than with extra
   resolution at these SNRs.

4. **Filter and project.** `X = conj(H)*Y*W/(|H|^2 + alpha)` with
   `alpha = 0.01`, then `x = max(real IFFT(X), 0)`.

The whole pipeline is invariant to the overall intensity scale of a case, which
matters because the photon budget is not supplied and varies continuously.

### Forward operator

`Oper` implements the required `same` convolution with zero extension as a
padded circular convolution on an `M = N + P - 1` grid. Because `M` is chosen
exactly that way, the wrap-around never reaches the non-zero support, so
cropping the `M`-grid result back to `N` reproduces the linear operator.
Verified against `scipy.signal.convolve(..., mode='same')` to 5e-16, and the
adjoint verified by the inner-product identity `<Ax,v> == <x,A^T v>` to 0.0.
The same reasoning makes `A^T A x` computable as `crop(IFFT(|H|^2 * FFT(pad x)))`.

### Tuning

`alpha`, `vf`, `ws`, `wv`, `vpct` were chosen by a grid sweep on the twelve
`public-dev` cases only. The optimum is a broad plateau (`alpha` 0.01,
`vf` 1.2–1.5, `ws` 5, `vpct` 5–20 all land within 0.0006 of each other), so the
chosen centre is not a knife-edge fit to twelve samples. Mean capped nMSE on
`public-dev`: **0.2339**, against 0.694 for 20 Richardson–Lucy iterations,
0.547 for returning `observed` unchanged, and 0.302 for the best fixed-parameter
gradient-penalised Tikhonov filter we measured.

A non-negativity-constrained FISTA refinement of the same quadratic (which
enforces the constraint consistently instead of clipping) and a
Tobit/censored-Gaussian EM with spatially varying noise were both prototyped.
Neither beat the plain pipeline on `public-dev` (0.245–0.272 vs 0.234), so
neither is shipped; the runtime margin was left as safety instead.

## Timing and robustness

Measured end-to-end (`python3 -I -B solution.py …`, from process launch to
normal exit, on the shared development core): **0.131–0.135 s per case**, i.e.
roughly 11 % of the 1.250 s limit. The margin is deliberate — the development
core shares L3 and memory bandwidth with other work, and the grading core is
only authoritative for itself.

* `DECONV_DEADLINE_MONOTONIC` is honoured when present and finite, and is
  intersected with `TIME_BUDGET_SECONDS` measured from the module's own start,
  so a stale or absurd environment value can never be trusted on its own.
  When neither variable is set the default 1.25 s budget applies.
* The whole body of `main` is wrapped: if anything raises, or if the estimate
  comes back with the wrong shape, a valid `max(observed, 0)` array is written
  instead. If even that is unavailable a zero array is written. The process
  always exits 0.
* Output is `nan_to_num`'d, clamped to `>= 0`, cast to `float32`, written with
  `np.save(allow_pickle=False)`, then flushed and `fsync`'d before exit.
* Memory: peak allocation is a handful of `40^3` float64/complex128 arrays
  (≈ 0.5 MB and 1 MB each), far under the 8 GiB limit.
* Single-threaded: only numpy is used, the process inherits the harness CPU
  affinity, and no CPU index is hard-coded anywhere.
* Tested edge cases, all producing a valid `float32`, finite, non-negative
  `(32,32,32)` output: an all-zero `observed`; a `1x1x1` (identity) PSF; a
  non-cubic `15x9x11` PSF; and invocation with neither environment variable set.

## `build.sh`

Executable, takes no arguments, runs in well under 300 s. There is nothing to
build — no compilation, no downloads, no generated weights. It only
byte-compiles `solution.py` and re-runs the self-checks above so that a broken
submission directory fails loudly at build time rather than silently at case
time. `solution.py` never depends on its output.
