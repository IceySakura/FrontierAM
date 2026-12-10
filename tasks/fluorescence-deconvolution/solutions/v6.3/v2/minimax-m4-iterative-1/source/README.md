# 3D fluorescence deconvolution under a 1.25 s budget

`solution.py` reconstructs a clean 32x32x32 intensity volume from a noisy,
clipped observation and the 9x9x9 PSF using only NumPy and SciPy at run time.
It combines a model-based MAP estimate with a small learned refinement network
whose weights are shipped in `refine.npz` (numpy inference, no torch needed).

## Observation model

    y = clip( A x + e , 0, inf ),   e ~ Poisson(g*mu)/g - mu + N(0, s2)

`A` is the zero-extended centred convolution, evaluated exactly on a padded
40^3 grid with one real FFT pair.  The noise variance is `v(mu) = a*mu + s2`
with `a = 1/g`.  Because a large fraction of the voxels is clipped at zero, the
likelihood of the *censored* normal is used (Tobit likelihood: Gaussian density
for `y>0`, `Phi(-mu/sqrt(v))` for `y<=0`), which removes the upward bias that
plain least squares or Richardson-Lucy suffer from in the background.

## Stage 1 - classical MAP estimate

1. **Noise estimation** - a robust MAD of the finest-scale second differences
   bounds the noise variance; a censored-normal maximum likelihood fit
   (Nelder-Mead on `log a`, `log s2`, alternating with a Tobit E-step that
   imputes the clipped voxels) gives `a`, `s2` and a smooth signal estimate.
   The fit is repeated on the blurred MAP estimate of the first solve.
2. **Regularisation strength** - Stein's unbiased risk estimate evaluated in
   closed form on a linear Wiener surrogate over a grid of `lambda`.
3. **MAP estimation** - L-BFGS-B on the censored Poisson-Gaussian negative
   log-likelihood plus `lambda * 0.5 * ||D^2 x||^2` (second-order/Hessian
   smoothness prior, Neumann boundaries) under a non-negativity bound.

## Stage 2 - learned refinement

A small depthwise-separable 3D CNN (8 input channels, 16 channels, four
3x3x3 blocks, ~10k parameters) is applied three times in cascade to the MAP
estimate, recomputing the data-consistency channels between applications.
Its inputs are the (per-case standardised) current estimate, the observation,
the blurred estimate, the natural gradient of the censored likelihood, the
log noise level, the clipping mask and two PSF moments; it predicts a residual
correction.  It is evaluated with FFTs in numpy (circular padding, which is how
it was trained) in ~30 ms per application.

The network was trained here, on 1000 synthetic volumes produced by a generator
written for this task (curved/branching filaments with varying width and
brightness, ellipsoidal puncta in clusters, curved sheets, textured cell bodies,
smooth background, random PSFs of the Gaussian/tilted/aberrated kinds and the
public PSFs, Poisson-Gaussian noise over the observed parameter range), each
pushed through stage 1 to obtain the network input.  Four of the twelve public
volumes were held out for validation; the classical stage alone scored 0.27
mean capped nMSE on them and the refined estimate 0.19.

## Deadline safety

Every function evaluation of the solver checks the monotonic deadline and the
last iterate is used if the budget runs out; the refinement and the output are
always written, and a smoothed observation is written if anything fails.  The
output is finite, non-negative float32 of the input shape.  Nominal run time is
about 0.78 s per case including interpreter start-up and imports.

## Dependencies

Python 3.11, `numpy==1.26.4`, `scipy==1.12.0` (already installed in the image).
No build step is required (`build.sh` is not provided).

## Sources

All code and the shipped weights were produced for this task; no third-party
code or pretrained weights are used.
