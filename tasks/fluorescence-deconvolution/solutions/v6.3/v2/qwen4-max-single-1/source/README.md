# Fluorescence deconvolution submission

`solution.py` implements a single reusable, nonnegative deconvolution algorithm for
the supplied 3D observation and PSF.

## Method

- Exact centered `same` convolution with zero extension, evaluated by real FFTs on
  the padded grid. The adjoint uses the reversed PSF and the same crop.
- A Chambolle-Pock primal-dual solver for a Poisson data term plus isotropic
  total variation, with a nonnegativity constraint. The TV weight is selected
  from the supplied PSF peak concentration and clamped to a conservative range.
- A fixed 7x7x7 linear post-filter with bias, applied by FFT convolution and
  clipped at zero.
- The iteration loop checks the supplied monotonic deadline and stops early with
  a safety margin if needed. Output is always written as finite float32.

## Offline assets

- `weights.npy`: 344 float64 values (343 kernel entries plus one bias).
  These were trained only on the twelve public development examples in
  `/workspace/public-dev`, using ridge regression from the solver's intermediate
  reconstructions to the public clean volumes. No hidden data, evaluator files,
  or network resources were used.

## Dependencies

Uses the installed Python 3, NumPy 1.26.4, and SciPy 1.12.0 (`scipy.fft`).
No package downloads or build steps are required. Numerical libraries are kept
single-threaded.

## Invocation

```sh
python3 -I -B solution.py INPUT OUTPUT
```

The program reads only `INPUT` and its own `weights.npy`, and writes only `OUTPUT`.
