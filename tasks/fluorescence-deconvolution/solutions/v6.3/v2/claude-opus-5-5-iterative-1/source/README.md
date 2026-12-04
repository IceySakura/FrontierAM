# 3D fluorescence deconvolution (32^3 volume, 9^3 PSF, 1.25 s CPU budget)

Run: `python3 -I -B solution.py INPUT.npz OUTPUT.npy` (no build step; `build.sh` is not needed).

## Method
1. **Physics candidates (numpy FFT).** The forward operator ('same' linear convolution with zero extension) and
   its adjoint are evaluated with real FFTs on a 36^3 grid (exact, no wrap-around). Boundary-normalised
   Richardson-Lucy (RL, `x <- x * H^T(y / Hx) / H^T 1`) starts from a flat volume at the observed mean; the
   observation and the RL iterates after 1, 2, 4, 8, 16 and 32 iterations are the 7 *candidate* volumes.
2. **Network inputs.** Candidates, their square roots, the indicator of exactly-zero observed voxels (clipping
   at zero), and auxiliary maps: `H^T 1` (boundary information), PSF second moments (z, y, x), the log of the
   observed mean and the global fraction of zero voxels (noise-level / background cues). 22 channels.
3. **Learned refinement.** A small 3D U-Net (16/32/64 channels, two average-pooling levels, a global
   average-pooling branch in the bottleneck) outputs, per voxel, softmax weights over the 7 candidates plus an
   additive correction; the result is clipped at zero. This lets the network choose the effective amount of
   deconvolution locally and per case (from the observation and PSF) and denoise it.
   Inference is pure numpy (float32): each 3x3x3 convolution is 27 shifted matrix products on a zero-padded,
   channels-last, flattened layout. About 0.45 s per case in total on the development machine.
4. **Safety.** Single-threaded BLAS is forced. If the deadline (`DECONV_DEADLINE_MONOTONIC`) is too close, the
   shape is unsupported, or anything fails, the 2-iteration RL estimate is written instead. Output is always
   finite, nonnegative float32 of the input shape, written with `allow_pickle=False` and flushed.

## Training (offline; not executed during evaluation)
`weights.npz` was trained by the author during development with PyTorch 2.2 (CPU, single thread,
about 3 hours in total, warm-started across several runs) on synthetic data from a simulator written from the problem statement only
(`training_src/sim.py`): curved and branching filaments with varying width and brightness, single and clustered
anisotropic puncta, larger blobs, curved sheets, textured cell bodies and smooth backgrounds, rescaled to a
random maximum in [0.5, 0.95]; PSFs of four kinds (Gaussian, tilted Gaussian, scalar widefield with Zernike
aberrations, confocal = product of two widefield PSFs); Poisson noise with a gain of 9-230 photons per unit
intensity, Gaussian read noise with sigma 0.003-0.085, clipping at zero. Degradation and the RL candidates are
recomputed on the fly for every training batch (new PSF and noise each time). Loss: per-volume normalised MSE
(the evaluation metric). Adam with cosine learning-rate decay and adaptive gradient clipping. The twelve public
development cases were used only for validation and checkpoint selection; no external data, code or pretrained
weights were used.

Development results (12 public examples, mean capped nMSE): 20-iteration Richardson-Lucy about 0.55-0.69,
best single RL iterate chosen with the truth (oracle) about 0.27, this submission 0.155. Runtime about 0.47 s per
case including interpreter start-up (limit 1.25 s).

`training_src/` holds the development scripts for reference only (simulator, model definition, training loop,
weight export); they are not imported by `solution.py`.

## Dependencies
Python 3.11 and numpy 1.26 (as installed in the evaluation image). Nothing else at run time.

## Files
- `solution.py` - the program.
- `weights.npz` - trained U-Net weights (float32, about 0.37 M parameters).
- `training_src/` - offline training code (documentation only).
