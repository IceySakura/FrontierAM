# 3D Fluorescence Deconvolution

Run `python3 -I -B solution.py INPUT.npz OUTPUT.npy`.

The solver estimates Poisson and read-noise levels from local Haar differences
and clipped Poisson-Gaussian moments. It corrects clipping bias and constructs
five nonnegative reconstructions with different second-order regularization
strengths. A compact residual 3D convolutional network combines these with the
estimated noise, PSF widths, and boundary sensitivity. Convolution and its
adjoint use the specified zero-extension and cropping. When the deadline permits,
four learned refinements alternate FFT-preconditioned conjugate-gradient
data-consistency steps with small conditioned 3D convolutional priors. The
supplied monotonic deadline is checked within the native iteration loops;
incomplete work falls back to the last completed nonnegative estimate.

Run `./build.sh` once to compile `native.cpp` and plan the FFTs locally. The build
is offline and takes no arguments. Dependencies are the installed Python 3,
NumPy, SciPy, C++ compiler, single-precision FFTW3, and NumPy's bundled OpenBLAS.
Numerical libraries run with one thread and inherit the process CPU affinity.
PyTorch was used for offline training only and is not loaded during inference.

All implementation code and network weights are original to this submission.
Weights were trained on augmented public development clean volumes and original
procedural volumes containing spots, curved filaments, sheets, and textured
bodies, with simulated blur and Poisson/read noise. No external datasets,
downloaded weights, network services, or per-case caches are used.
