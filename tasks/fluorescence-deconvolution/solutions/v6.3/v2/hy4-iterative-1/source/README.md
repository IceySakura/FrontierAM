# Three-dimensional fluorescence deconvolution

`solution.py` is a CPU-only solver. Runtime dependencies are Python 3.11,
NumPy 1.26 and the standard library; PyTorch and SciPy are not imported. The
submission includes four small float32 weight files (`model.npz`,
`linear_model.npz`, `full_model.npz`, `full_model_strong.npz`), pure-NumPy inference modules
(`model_infer.py`, `linear_infer.py`, `full_infer.py`), C sources/helpers for
3D convolution (`dw3d.c`/`.so`, `conv3d.c`/`.so`), and an optional `build.sh`
that recompiles the helpers with `gcc`. Prebuilt Linux amd64 `.so` files are
shipped; both inference paths also have pure NumPy fallbacks. No network
access, pretrained external weights or hidden data are used.

## Method

1. An exact FFT implementation of `same` convolution with zero extension uses
   an FFT grid of side `image_side + psf_side - 1`; the reversed PSF gives the
   adjoint and a boundary normalization map.
2. Read noise is estimated from the censored lower tail of the observation. A
   robust high-pass variance-vs-intensity regression estimates photon gain.
   Positive pixels are debiased and pixels clipped to zero become negative
   pseudo-observations.
3. Twenty-four regularized Richardson-Lucy updates use a Gaussian image prior
   on alternating iterations, a noise-scaled denominator floor and a
   nonnegative projection. A final Gaussian filter, two short total-variation
   gradient steps, a peak-restoring gain and two noise-adaptive 3D
   nonlocal-means passes produce the classical reconstruction.
4. Three complementary learned corrections are applied in deadline order: a
   five-block, 24-channel depthwise 3D residual CNN; an 81-feature ridge-regression
   prior; and two multi-scale full-convolution residual CNNs with cheap
   data-consistency stages (8 and 10 hidden channels). Their estimates are
   averaged with weights 0.2 / 0.3 / 0.2 / 0.3; the two strongest residual CNNs use
   a calibrated 1.5 correction strength. Each intermediate weighted estimate is written, so the
   output is always the best available result. Monotonic deadline checks skip
   models when the process is running behind schedule.
5. Every output is a finite, nonnegative float32 `.npy` array with the input
   shape. A valid fallback is written first and every refinement is installed
   by an atomic rename. Numerical libraries are constrained to one thread.

## Code and weight sources

All solver and inference code is original. Models were trained offline with
PyTorch or ridge regression on procedurally generated volumes (curved and
branching filaments, puncta, curved sheets, textured cell bodies, smooth
background, combinations, boundary crossings) and augmented versions of the
twelve `public-dev/` clean volumes. Training observations used simulated
Gaussian/tilted/widefield/confocal PSFs, Poisson photon noise, Gaussian read
noise and clipping at zero, all consistent with `problem.md`; losses used
per-case normalized squared error. No clean volumes from scored cases were
used. Weight files contain raw float32 arrays and no pickles. The evaluator
never runs training code.

`dw3d.c` implements zero-padded depthwise 3x3x3 correlation; `conv3d.c`
implements a generic dense/strided/dilated 3D convolution. Both are original.
`build.sh` is optional and only rebuilds these helpers; if it is not run or
compilation is unavailable, the shipped `.so` files or NumPy fallbacks are used.
