# Long-run covariance estimator

Single-trajectory estimator of the asymptotic covariance
`H = lim_{n->inf} n Cov(\bar X_n)` of a vector time series.

## Method

1. Fit an OLS vector autoregression of orders `p = 0, ..., 8`.  `p=0` is the
   iid model, for which `H` is the sample covariance.  Order selection uses
   AIC with the innovation-covariance parameter count omitted (it is common
   to all models).
2. For a low selected order the implied long-run covariance of the VAR is
   returned:
   `H = (I - sum_j A_j)^{-1} Sigma_e (I - sum_j A_j)^{-T}`.
3. A selected order of 7 or 8 indicates dynamics that a short VAR cannot
   represent (moving-average-like or long-memory behaviour).  In that case a
   flat-top lag-window estimator is used with bandwidth
   `K = round(1.5 * M^(1/3))`.
4. The result is symmetrized and projected to the positive semidefinite cone.

All operations are equivariant under invertible linear transformations of
the coordinates, up to the order-selection rule (AIC is invariant).

## Dependencies

Python 3 and NumPy only.  No build step is required.

## Usage

```sh
./run.sh /absolute/input.npy /absolute/output.npy
```

The input is a C-contiguous little-endian float64 `.npy` array of shape
`(M, d)`.  The output is a `(d, d)` float64 `.npy` array.

## Files

- `estimate.py` - estimator implementation.
- `run.sh` - entry point.
- `README.md` - this file.
