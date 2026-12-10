# 3D fluorescence deconvolution under a fixed CPU budget

## Contents

* `solution.py` – the complete solver (no external assets, no build step required).
* `build.sh` – optional no-op build script (verifies that NumPy/SciPy are importable).

## Dependencies

Only what is already installed in the image (no downloads, no network):

* Python 3.11
* NumPy 1.26.4
* SciPy 1.12.0 — only `scipy.fft` is imported (pocketfft, single-threaded).

No weights, no data files and no generated code are shipped: everything is computed
from the `observed` / `psf` arrays of the current case.

## Forward model

Analysis of the public examples (truth vs. observation) shows the generative model is

```
mu = conv(x, psf)          # zero extension outside the clean grid, 'same' crop
y  = max(0, Poisson(g*mu)/g + N(0, sigma^2))
```

with the photon gain `g` (13–120 photons per unit intensity in the public cases) and
the read noise `sigma` (0.008–0.076) varying from case to case and not supplied.
Because `g*mu` is frequently below one photon, 30–45 % of all voxels are clipped to
exactly zero; treating those voxels as ordinary zero-valued observations biases the
background, so they are modelled explicitly (censored normal / Tobit likelihood).

## Algorithm

1. **First pass** – a 12-iteration ADMM deconvolution with a crude noise guess
   (sigma from the RMS of the positive voxels, 1/g fixed) gives an estimate of the
   blurred mean `mu`.
2. **Noise estimation** – `(g, sigma)` are fitted by maximum likelihood on the
   censored Poisson–Gaussian model (Gaussian approximation of the Poisson part with
   the exact mean/variance, exact `Phi` factor for clipped voxels) on a 6000-voxel
   subsample, by a coarse-to-fine grid search. This handles the clipping exactly and
   is what makes the data weights reliable in the photon-starved regime.
3. **Main reconstruction** – MAP estimation with an isotropic total-variation prior:

   ```
   min_{x>=0}  sum_i D_i((A x)_i) + lambda * TV(x)
   ```

   solved with a three-way ADMM (z = A x, d = grad x, v = x) on a **padded 40^3 FFT
   grid**. The padding makes the circular FFT convolution exactly equal to the
   zero-extended `same` convolution of the problem statement (no wrap-around), the
   x-update is a single FFT solve, the z-update is the EM/IRLS proximal step of the
   Poisson–Gaussian likelihood (3 inner EM steps per iteration), the d-update is a
   vector soft-threshold, and the v-update enforces non-negativity and support inside
   the object grid. Each iteration costs 4 real FFTs of 40^3 plus elementwise work
   (about 4.5 ms on the development core).
4. **Regularisation strength** – `lambda = 0.0034 * sqrt(w)` with `w` the mean data
   weight `1/mean(mu/g + sigma^2)`. The exponent was calibrated on the twelve public
   cases (the optimum is flat, the rule is within a few percent of the per-case
   oracle), and it automatically adapts to the photon budget and the read noise.
5. **Amplitude correction** – the MAP estimate is systematically shrunk (the L2
   metric is dominated by the bright structures); a fixed factor 1.12 is applied to
   the output.

## Runtime and safety

* Iterations are interrupted by an absolute deadline: the process clock is sampled
  before the imports, and the solver stops as soon as `min(T0+0.95 s,
  0.76*TIME_BUDGET_SECONDS, DECONV_DEADLINE_MONOTONIC-0.22 s)` is reached. A complete
  run takes about 0.8 s on the development core (imports included).
* A valid output file (first-pass reconstruction) is written as soon as it exists and
  is overwritten by the final result, so a partially completed run still leaves a
  contract-conforming `.npy` (finite, non-negative, float32, same shape).
* Any exception falls back to the non-negative observed volume, and the output is
  sanitised (NaN/Inf removed, clipped at zero) before writing.

## Development results (12 public cases, capped nMSE)

| method | mean capped nMSE |
| --- | --- |
| all-zero output | 1.000 |
| 20 Richardson–Lucy iterations (reference U) | 0.694 |
| **this submission** | **0.298** |

Per case: 0.301, 0.107, 0.599, 0.154, 0.153, 0.446, 0.508, 0.199, 0.181, 0.091,
0.742, 0.099.

## Source of code and parameters

All code was written for this task. The only tuned constants are `LAM_C = 0.0034`,
`SCALE = 1.12`, the ADMM penalty rules (`rho_z = rho_nn = 0.5*w`,
`rho_tv = 20*lambda`) and the iteration counts; they were selected on the twelve
public development cases (plus a Monte-Carlo check of the noise model against the
public truths).
