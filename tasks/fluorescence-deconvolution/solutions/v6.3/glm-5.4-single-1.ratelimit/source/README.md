# 3-D Fluorescence Deconvolution

## Method

`solution.py` implements a Poisson Richardson-Lucy (EM) deconvolution with an
explicit fitted background component:

```
x_{k+1} = x_k * K^T ( y / (K x_k + b) ) / (K^T 1)
b_{k+1} = (1/N) * sum_i y_i * b / (K x_k + b)_i
```

The background `b` absorbs the positive bias produced by clipping a Poisson +
Gaussian observation at zero. This is the main quality driver: it prevents the
noise floor from being reconstructed as diffuse structure while keeping the
multiplicative Poisson update, which handles the low-count data much better
than a least-squares or TV/L1 model on this data.

Regularization and work are set from the observation and PSF:

* The PSF is assumed centered and is used through exact zero-extended `same`
  convolution (FFT, pocketfft single precision).
* The geometric-mean PSF width selects the number of EM iterations
  (wider kernels need more iterations).
* The background fluctuation level (3x3x3 local-mean statistics of dark
  voxels) selects the noise regime; the high-noise regime uses 30% fewer
  iterations.
* A mild separable Gaussian post-filter (sigma 0.4) suppresses residual
  pixel noise without visibly blurring structures.

All parameters were tuned on the twelve public development examples only.
There are no learned weights and no external assets.

## Dependencies

* Python 3.11
* numpy 1.26.4
* scipy 1.12.0 (`scipy.fft` for single-precision FFTs)

Both packages are already installed in the evaluation image. No build step is
required (there is no `build.sh`). The program is single-threaded and uses
only the supplied input and the submission directory.

## Invocation

```
python3 -I -B solution.py INPUT.npz OUTPUT.npy
```

It writes a nonnegative finite `float32` array with the input shape, and
honors `DECONV_DEADLINE_MONOTONIC` / `TIME_BUDGET_SECONDS` by stopping the
EM loop early (a valid estimate is always written and the process exits
normally).
