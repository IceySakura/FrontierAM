# 3D fluorescence deconvolution (32^3 volume, 9^3 PSF, 1.25 s CPU budget per case)

## Method

**Forward model assumed:** `obs = max(0, Poisson(g * (H x)) / g + N(0, sigma^2))` with `H` the supplied PSF applied as a
zero-extension `same` convolution, `g` the (unknown) detector gain and `sigma` the (unknown) read-noise standard deviation.

### Stage 1 — classical estimate (~40 ms)
1. Estimate `g` by regressing the local high-pass residual variance against the local mean
   (`Var[d | m] = (7/6)(m/g + sigma^2)`), using the brighter half of the volume to avoid the clipping bias.
2. Estimate `sigma` from half-normal statistics of voxels in dark regions (`sigma = median(obs[obs>0]) / 0.6745`).
3. Solve the bi-Laplacian-regularised normal equations in closed form on a zero-padded FFT grid:
   `x = F^-1[ conj(H) Y / (|H|^2 + lam |k|^4) ]_+`, with `lam = 0.3 * noise_variance / signal_power`.
4. Correct the clipping bias `E[obs | c] = c Phi(c/s) + s phi(c/s)`, `s^2 = c/g + sigma^2`, by re-solving with
   `Y = obs - bias(c) + c` (3 passes).
5. Two auxiliary estimates feed the refiner: a less-regularised solution (`lam/4`) and a sparsity-refined solution
   (10 preconditioned projected-gradient steps with an l1 penalty, nonnegativity kept).

### Stage 2 — learned refiner (~130 ms per pass, numpy inference)
A small 3D CNN (4 conv layers of 16 channels with 3^3 kernels + ReLU, final 1x1x1) predicts an additive residual to the
classical estimate. Inputs (10 channels, scaled by the 99.5th percentile of the observation): classical estimate,
observation, `H x`, gradient magnitude of `x`, 3^3 local energy of `x`, `sigma`, `sqrt(lam)`, PSF width, the low-lambda
estimate and the l1-refined estimate. Output is clipped at zero.

Inference uses test-time augmentation over 4 symmetry transforms (identity, two flips, one axis swap); the residual is
averaged over passes. Additional passes are only started while at least 0.40 s remain before `DECONV_DEADLINE_MONOTONIC`
(or before a conservative 1.15 s internal budget), so a slow machine degrades to fewer passes instead of timing out.
The refiner is wrapped in a try/except: any failure falls back to the classical estimate.

Training (PyTorch, CPU only): volumes simulated from the problem statement (filaments, puncta, sheets, textured bodies,
smooth background, random combinations; Gaussian / tilted / widefield-with-aberration / confocal PSFs; clipped
Poisson+Gaussian noise with random gain 8-120 and read noise 0.008-0.09), plus the 12 public examples, with random axis
permutations and flips. Loss = the task's normalised MSE. The network was pre-trained on simulated data and fine-tuned
with the public examples mixed in. Weights are shipped as `refiner.npz`; inference uses numpy only (im2col + BLAS sgemm).

Timing on the (shared) development core: ~0.80 s total process wall time per case with all 4 passes
(0.25 s of interpreter/scipy import). On the public cases the mean nMSE is 0.159 (classical stage alone: 0.263).

## Dependencies
Python 3.11, numpy 1.26.4, scipy 1.12.0 (preinstalled). No network access, no other packages. `build.sh` is a no-op.

## Files
- `solution.py` — solver, invoked as `python3 -I -B solution.py INPUT OUTPUT`
- `refiner.npz` — CNN weights (numpy arrays, float32)
- `build.sh` — no-op build step
