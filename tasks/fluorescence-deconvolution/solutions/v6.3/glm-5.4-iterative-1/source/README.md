# 3-D Fluorescence Deconvolution

Poisson + total-variation deconvolution followed by a local signal-to-noise
shrinkage of the solution.

## Method

1. **Forward operator.** Zero-padded, centred "same" convolution with the
   supplied PSF.  The PSF is decomposed into a rank-K canonical-polyadic
   (separable) form, so the operator and its adjoint are applied as three
   banded matrix products per rank-1 term (about 0.2 ms each for 32^3
   volumes).  If the CP fit is not accurate (a non-separable PSF) the code
   falls back to an FFT-based operator, so any centred odd PSF is handled.
2. **Deconvolution.** The Poisson negative log-likelihood with isotropic
   total-variation regularisation,

       min_{x >= 0}  sum(Hx - y log Hx) + lam2 * TV(x),   lam2 = 0.012,

   is solved with a Chambolle-Pock primal-dual scheme (120 iterations) on the
   observation rescaled by a robust scale factor, which makes the estimator
   invariant to the intensity scale of the input.
3. **Local SNR shrinkage.** The residual noise standard deviation `sig` is
   estimated from a [1,2,1]/4 high-pass residual.  A 3^3 local mean `m` of the
   solution gives a per-voxel signal-to-noise ratio, and the solution is
   multiplied by

       w = 1 - exp(-(m / (3.8 sig))^2),

   which drives voxels that are indistinguishable from noise to zero while
   keeping the structures intact.  This step alone reduces the normalised
   squared error by roughly 25 % on the development examples.
4. **Time budget.** The solver is stopped by the monotonic deadline supplied by
   the harness (`DECONV_DEADLINE_MONOTONIC`, capped by
   `TIME_BUDGET_SECONDS`); a whole invocation takes about 0.22 s on the
   development machine, well inside the limit.

## Dependencies

NumPy only (Python standard library + NumPy).  No network access, no compiled
extensions, no model weights.

## Usage

    python3 -I -B solution.py INPUT.npz OUTPUT.npy

`INPUT.npz` must contain `observed` and `psf`; the output is a non-negative
`float32` array with the shape of `observed`.
