# Offline fluorescence deconvolution

`solution.py` reads `observed` and `psf`, estimates the noise level from the
observation, and runs a small unrolled data-consistency / learned-prior solver.
The forward and adjoint operators use zero-extension FFT convolution matching
the supplied centered PSF. A compact 3D convolutional prior is evaluated by a
locally compiled C kernel (`kernel.c` -> `libkernel.so`) to avoid heavy runtime
imports. A PSF-width-dependent Gaussian post-smoothing step suppresses residual
noise for sharply focused observations. If the learned assets are unavailable, a nonnegative Tikhonov
conjugate-gradient fallback is used.

## Build
Run `./build.sh` once. It compiles the C kernel with the system `gcc`.

## Dependencies
- Python 3, NumPy, SciPy (already installed; see `/workspace/requirements.txt`).
- A C compiler for `build.sh`.
- No network access or package downloads are used.

## Assets
`model.npz` contains float32 weights trained offline for this task. Training
used the public development specimens with geometric/intensity augmentation,
procedural synthetic specimens, PSF variations, and Poisson-Gaussian noise.
No hidden cases or evaluator files are accessed at runtime.

## Runtime
The solver is single-threaded and checks the supplied monotonic deadline.
Output is a finite, nonnegative float32 `.npy` array with the input shape.
