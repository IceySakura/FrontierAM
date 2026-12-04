# Fluorescence deconvolution

```sh
./build.sh
python3 -I -B solution.py INPUT OUTPUT
```

The build uses the installed C compiler on Linux x86-64 to produce a small
shared library. Runtime uses Python 3, NumPy, and SciPy (FFT, BLAS, image
filters, and numerical optimization). Numerical libraries run on one thread.
No downloads, PyTorch, or training are needed during the build or evaluation.

## Reconstruction

The solver estimates the Poisson gain and Gaussian read noise from the
observation's local variance and clipping statistics. It uses a table of
censored Poisson-Gaussian scores to form a variance-weighted linearization.
The forward operator and its adjoint use the supplied PSF with zero extension
and the exact same-size crop. Preconditioned and projected inversions at several
regularization strengths supply features to a conditional 3D convolutional
network. The network is conditioned on the noise estimates and PSF descriptors.
Additional features come from a short regularized multiplicative photon
update. The network combines these with the other inverse features and uses
spatial context on a coarse grid.

When time permits, the solver averages reflected predictions and uses the
blurred-data residual to fit small local amplitude, width, or position
adjustments. More specialized peak and sheet fits require a compatible
predicted shape and supporting measurements. The absolute monotonic deadline
limits optional work; the solver retains the last complete estimate for
output. Results are written as finite, nonnegative float32 arrays.

## Code and Weights

The Python and C code and the `prior.npz` weights are original to this
submission. PyTorch was used offline to train on new simulations of puncta,
filaments, sheets, bodies, backgrounds, PSFs, and sensor noise. The public
development fixtures informed the simulation ranges and provided transformed
specimens for training augmentation. Only the trained parameters, not the
training images, are shipped. The evaluator uses no per-case information
other than `observed` and `psf` from its input.
