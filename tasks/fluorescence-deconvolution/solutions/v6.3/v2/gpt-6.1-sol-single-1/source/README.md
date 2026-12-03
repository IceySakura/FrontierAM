# Fluorescence deconvolution

Run:

```sh
./build.sh
python3 -I -B solution.py INPUT.npz OUTPUT.npy
```

The program estimates the read-noise scale from the clipped observations,
corrects the zero-valued observations, and computes several nonnegative,
quadratically regularized inverse estimates. The forward and adjoint operators
implement the supplied PSF with zero extension and the original-grid crop.
A compact three-dimensional residual encoder-decoder combines these estimates
and the observation, conditioned on PSF moments and measured noise statistics.
Reflection averaging is used when the supplied monotonic deadline permits it.
The output is a finite, nonnegative float32 NumPy array.

## Dependencies and build

Runtime: Python 3, NumPy, and the installed single-precision FFTW library.
Build: the installed C++17 compiler and FFTW development headers. No downloads
are performed. The build compiles `kernels.cpp` and measures a small FFT plan;
all generated files remain in this directory. Numerical computations are
single-threaded and use the inherited CPU affinity.

`solution.py` implements network inference with NumPy matrix multiplication
and native patch extraction; PyTorch is not imported at runtime.
`kernels.cpp`, `wisdom.cpp`, and the Python solver are original implementation
code. The learned weights in `model.npz` were trained locally using only the
supplied public development clean volumes, their supplied PSFs, and generated
Gaussian PSFs and Poisson/read noise. Training used the installed PyTorch,
NumPy, and SciPy, with spatial, intensity, and noise augmentation. There are no
external pretrained weights or external training data.

## Development verification

The final clean-copy build and all twelve example invocations passed the
shape, dtype, finiteness, nonnegativity, and 1.25-second process checks.
One final development run measured mean public nMSE 0.1392, maximum
launch-to-exit time 1.047 seconds, and peak memory approximately 162 MiB.
The public volumes were used for training; this is not a held-out score.
Zero, very faint, constant, and shortened-deadline inputs were also checked.
The supplied public checker was run successfully on a complete solver output.
