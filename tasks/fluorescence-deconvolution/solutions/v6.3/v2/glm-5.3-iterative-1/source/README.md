# 3D Fluorescence Deconvolution under a Fixed CPU Budget

## Method

The observation model is `y = max(Poisson(g*lam)/g + N(0, sigma), 0)` with `lam = A x`,
where `A` is the `same` convolution with the supplied 9x9x9 PSF and zero extension
outside the grid. Both the photon gain `g = 1/a` and the read noise `sigma` are unknown
per case; they are estimated from the observation alone, and the rectification at zero
is modelled explicitly. This matters: in these volumes the clipped noise floor is a
large fraction of the signal, so a method that ignores it (e.g. plain Richardson-Lucy)
systematically inflates the background.

Per case:

1. **Noise estimation**. Voxels are binned by a *leave-one-out* 26-neighbour mean, so
   the binning is independent of the noise of the centre voxel (no selection bias).
   Within a bin the noise variance is estimated from the median of the squared
   4th-order difference (annihilates locally smooth signal, white for the noise) and
   `var = a*lam + b` is fitted robustly (Huber weights); `b` comes from the second
   moment of the censored normal in the darkest bin. The slope is calibrated on the
   public development cases.
2. **Regularised censored Richardson-Lucy** (20 iterations). Each iteration:
   `mu = E[max(z,0)]` for `z ~ N(Ax, a*Ax + b)` (censored-normal mean — this is what
   keeps the estimate from fitting the noise floor), the ratio `y/mu` is Gaussian
   smoothed (`sigma = 1.4`, replicate boundary) which suppresses the noise
   amplification that otherwise makes RL diverge on photon-starved data, and the
   multiplicative update `x <- x * A^T(smooth(y/mu)) / (A^T 1)` uses the actual PSF and
   the exact adjoint (boundary-corrected by the sensitivity `A^T 1`). All convolutions
   are FFT-based on a 40^3 grid.
3. **Learned refinement** (1 step). A data-consistency term is computed from the warm
   start (the censored-model RL update `u`, the observation `y` and the local noise level
   `sqrt(a*Ax+b)`) and a small 3D convolutional prior (6 layers, 3^3 kernels, 12 channels,
   ReLU, residual output) predicts an additive correction, applied with weight 0.75 and
   clipped to be nonnegative.
4. Output: nonnegative float32 on the same 32^3 grid.

The convolutional weights in `weights.npz` are trained offline (PyTorch, CPU) on ~1200
synthetic volumes generated from the problem statement (curved/branching filaments of
varying width and brightness, puncta of varying size/shape/orientation including
clusters, membrane-like curved sheets, textured cell bodies, smooth background; Gaussian,
tilted-Gaussian, widefield-with-aberration and confocal PSFs; Poisson + Gaussian noise
with clipping), with the capped per-case nMSE of the evaluation metric as the loss and
random perturbations of the assumed noise parameters so the refinement is robust to
estimation error. Only the forward pass runs at inference; it is re-implemented in numpy
(shifted-GEMM conv3d), so no ML framework is imported at run time.

## Files

- `solution.py` — the solver (numpy + scipy only).
- `weights.npz` — the trained convolution weights (~75 kB).
- `build.sh` — no-op (nothing to compile).

## Dependencies

numpy 1.26 and scipy 1.12 as provided by the environment; no downloads, no network,
single-threaded numerics (`scipy.fft(..., workers=1)`).

## Timing

~0.47 s wall clock per case on the shared development core (10-30% slower than the
grading core) including interpreter start-up and imports (~0.23 s), against the 1.25 s
limit. A `DECONV_DEADLINE_MONOTONIC` check stops
the unrolled refinement early if the budget is at risk, and any failure of the network
path falls back to the regularised RL result, so the process always exits normally with
a valid output.
