# 3D fluorescence deconvolution under a 1.25 s per-case CPU budget

`solution.py` reconstructs a non-negative 3D intensity volume from a blurred,
noisy observation and its point-spread function.

    python3 -I -B solution.py INPUT.npz OUTPUT.npy

`INPUT.npz` contains `observed` (Z,Y,X) float32 and `psf` (odd sided, centred,
summing to 1) float32.  The program writes `OUTPUT.npy`, a float32 array with
the same shape as `observed`, finite and non-negative.

## Method

The measurement is a `same` 3-D convolution with zero extension outside the
clean grid.  Because the data are *cropped* to the input grid, the convolution
and its adjoint differ: the adjoint is a correlation with the flipped PSF.
Both are evaluated exactly with padded FFTs (the FFT grid is `Z+psz-1` per
axis, so the circular convolution equals the linear one).

On top of that operator the solver runs a small **learned unrolled
deconvolution refiner** (weights in `refiner_weights.npz`, executed with NumPy
only):

1.  A robust read-noise estimate is computed from the data (MAD of the
    residual to a 3x3x3 box mean over the un-censored voxels) and the whole
    problem is expressed in units of that noise, so the network sees a
    unit-noise image and the signal-to-noise ratio of the case is directly
    visible to it.

2.  A classical ridge-regularised deconvolution
    (`min_{x>=0} 0.5||Ax-y||^2 + (lam/2)||x||^2`, diagonally preconditioned CG)
    is computed.  `lam` blends a fixed strength with the Wiener-optimal
    noise-adaptive value `sigma^2/mean(y^2)` in log space, so a mis-estimated
    noise level can only move the strength by a square-root factor.

3.  Three refinement blocks are applied.  Each block performs a gradient
    data-consistency step with the exact operator,
    `z = x + tau * A^T (y - A x)`, and then a residual 3D CNN
    (`3x3x3` convolutions, 12 channels, evaluated as im2col + one BLAS matrix
    product) that maps `[z, y]` to a correction of `z`.  If a second weight
    file `refiner_weights2.npz` is present its estimate is averaged with the
    first one (only one file is shipped here).

The CNN was trained offline (PyTorch, CPU) on synthetic volumes produced by a
simulator written for this task that mimics the specimen and PSF families
described in `problem.md` (curved/branching filaments, puncta, membrane-like
sheets, textured cell bodies, smooth background; Gaussian, tilted, widefield
and confocal PSFs; Poisson + read noise with clipping).  The generator also
randomises the structure scale and the noise level over wide ranges so that
the learned prior adapts to the case in front of it.

If the weights are missing, or anything goes wrong, the classical
ridge-regularised estimate is written instead, so a case can never fail to
produce a valid output.  The supplied deadline
(`DECONV_DEADLINE_MONOTONIC` / `TIME_BUDGET_SECONDS`) is honoured: the
refinement blocks are skipped when the remaining budget is too small.

## Runtime

One case takes ~0.42 s wall clock end to end on the development machine
(0.10 s of that is interpreter start-up plus `import numpy`), i.e. a factor
of three below the 1.25 s limit; the deadline checks keep a margin even on a
much slower machine.  Only NumPy is used, single threaded, no network access,
well under 100 MB of RAM.

## Accuracy

On the twelve public development cases the mean capped nMSE is 0.220, versus
0.369 for the classical ridge estimate alone and 0.567 for the raw
observation.

## Files

* `solution.py` – the complete solver (NumPy only).
* `refiner_weights.npz` – weights of the learned refiner (~64 kB, trained
  offline, float32).
* `build.sh` – optional, no-op build step (no compilation or downloads).
* `README.md` – this file.

## Sources

All code is original and was written for this task.  The only shipped asset is
`refiner_weights.npz`, produced offline by the training script that accompanies
this submission (not part of the runtime).  The simulator used for training is
also original; no external data, code or weights are included.
