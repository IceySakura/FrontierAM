# Fluorescence deconvolution

Run `python3 -I -B solution.py INPUT.npz OUTPUT.npy` from this directory.
No build or network access is needed. The runtime dependencies are the
installed Python 3, NumPy 1.26.4 and SciPy 1.12.0. Numerical libraries run
with one thread; the program leaves CPU affinity unchanged.

## Reconstruction

Mixed high-frequency differences and the fraction of clipped samples are
used to estimate the shot and read noise. FFTs implement the supplied
linear convolution and its adjoint with zero extension and the correct
crop, including for asymmetric PSFs.

Two nonnegative regularized inverses and observation statistics feed a
compact conditional 3D convolutional model. A second stage reblurs that
estimate and computes signed, regularized inverse features from the
residual. A voxelwise model uses these features and local neighborhoods at
several scales to refine the estimate. A separate branch uses spectral
regularization and a shifted-Poisson likelihood approximation, and its
estimate is blended in when the time budget allows.

The inference code uses NumPy matrix multiplication with symmetry
averaging. Iterative solvers and optional refinements check a soft
monotonic deadline and leave a margin for output and process exit.

## Sources

The solver, model architectures, and training simulations were written for
this submission. The `.npz` files contain trained float32 coefficients,
not reconstructed volumes.

- `reconstruction_a.npz`: trained offline in PyTorch on procedural
  filaments, puncta, sheets, textured bodies, and backgrounds.
- `reconstruction_b.npz`: initialized from the first model and trained
  on independent procedural volumes mixed with transformed public clean
  development specimens, with fresh forward simulations.
- `reconstruction_d.npz`: trained on residual features computed from the
  first model on independently generated procedural volumes, then
  fine-tuned with a mixture that included deformed public development
  specimens under newly simulated observations.

Training used randomized Gaussian and diffraction-like PSFs, including
perturbations of the public example PSFs, and simulated Poisson counts,
Gaussian read noise, and zero clipping. The training software and public
examples are not read at runtime.
