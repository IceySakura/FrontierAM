# Fluorescence Deconvolution

Run `./build.sh` once, then:

```sh
python3 -I -B solution.py INPUT.npz OUTPUT.npy
```

The solver estimates signal-dependent noise and read noise from the current
observation, accounting for clipping at zero. It alternates weighted
data-consistency updates with a compact learned three-dimensional denoiser.
The missing negative readings are completed with a tabulated Poisson-Gaussian
conditional expectation.
Conjugate gradients use the supplied PSF and its exact adjoint, with zero-padded
linear convolution and cropping. Rotated denoiser evaluations reduce directional
bias. Regularization strength is adjusted mildly using the PSF's squared norm.
The final estimate is finite, nonnegative float32.

The numerical libraries are restricted to one thread. Iteration-boundary deadline
checks reserve time for output and normal process shutdown. No cross-case state,
network access, or external data is used.

## Dependencies and Sources

- Installed Python 3.11, NumPy 1.26.4, and SciPy 1.12.0.
- Installed GNU C++ compiler; the native inference kernel uses x86-64 AVX2/FMA.
- `solution.py` and `fastnet.cpp` are original implementations for this task.
- `weights.npz` contains locally trained convolutional denoiser weights. Training
  used only the supplied public clean volumes, with random crops, spatial
  permutations, reflections, spatial rescaling, intensity scaling, and synthetic Gaussian noise.
  The network has seven 3x3x3 convolutional layers and twelve hidden channels.
  No pretrained or downloaded weights were used. PyTorch 2.2.2 was used during
  development only; inference does not import or depend on PyTorch.

The build is offline and only compiles `fastnet.cpp` into `fastnet.so`.

## Development Checks

Three fresh-process runs of each of the twelve public cases passed the output
contract and the 1.250-second deadline. Mean public nMSE was 0.12497; the slowest
of those 36 runs took 0.984 seconds, including interpreter startup and exit.
Peak resident memory was approximately 73 MiB. Twelve additional blank,
constant, and noisy inputs passed, as did shortened-deadline checks.

These are development measurements. The public data was used for training and
tuning, so these results are not an estimate of the hidden-set score.
