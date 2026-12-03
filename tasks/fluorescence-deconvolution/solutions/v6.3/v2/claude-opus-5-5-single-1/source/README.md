# 3-D fluorescence deconvolution (censored-likelihood TV, Condat–Vũ)

`python3 -I -B solution.py INPUT.npz OUTPUT.npy`

## Method
* **Forward model**: exact `same` linear convolution with zero extension. It is implemented with zero-padded real FFTs
  (`scipy.fft`, grid 32+9-1=40), and the adjoint uses the conjugate OTF. Boundary voxels are therefore modelled correctly.
* **Noise estimation from the observation only**:
  * `v`, the mean noise variance, is the mean power of the observation spectrum at frequencies where the PSF's OTF is
    below 1e-3 and away from the frequency axes, so boundary leakage is excluded.
  * `s`, the Gaussian read-noise standard deviation, comes from background voxels whose 3×3×3 neighbourhood is at
    least 45 % zeros. These voxels follow a clipped half-normal, so `s = sqrt(2·mean(y²))`.
* **Objective** (x ≥ 0):
  `Σ_{y>0} (Ax−y)²/2 + s²·Σ_{y=0} −log Φ(−(Ax)/s) + λ·TV(x)`.
  Observations clipped at zero are treated as *censored* (Tobit likelihood), which removes the positive background bias
  of the clipped data. The inverse Mills ratio uses the Börjesson–Sundberg approximation. The estimated `s` is
  inflated by 1.3, a value tuned on the public cases.
  TV is Huber-smoothed, with a threshold of 1 % of max(observed), to reduce staircasing.
* **Regularisation weight**: `λ = 34.3 · (Σ psf²)^0.40 · v`. The two constants were fitted on the 12 public
  development cases. Sharper PSFs (more PSF energy) need relatively stronger TV.
* **Solver**: Condat–Vũ primal–dual splitting for isotropic 3-D TV, with nonnegativity and the smooth data term
  (τ=1, σ=1/24, L≤1 because the PSF sums to one). It runs up to 130 iterations in float32, and the result has converged
  after about 100. A guard on
  `DECONV_DEADLINE_MONOTONIC` stops iterating early if time runs short. The fallback on any error is the clipped
  observation.

## Dependencies / sources
Only `numpy` and `scipy` (`scipy.fft`) from the provided environment. There are no weights or external code: all code
was written for this task. There is no build step.

## Public development result
The mean capped nMSE over the 12 public cases is 0.188, against 0.555 for 20 Richardson–Lucy iterations (my
implementation). Each case takes about 0.6 s wall time, including interpreter start, against the 1.25 s limit.
