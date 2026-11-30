# Long-run covariance estimation from a single MCMC trajectory

`run.sh INPUT.npy OUTPUT.npy` reads one trajectory `X` of shape `(M, d)` (rows in
time order) and writes a `d x d` estimate `H` of the long-run covariance

    Sigma = lim_{n -> inf} n * Cov(X_bar_n),

so that `H / M` estimates the covariance of the trajectory mean.

## Dependencies

Python 3 with NumPy.  Nothing else is needed, so no build step is required
(`build.sh` is a no-op).

## Running

```sh
./run.sh /absolute/input.npy /absolute/output.npy
```

`run.sh` pins BLAS to one thread and launches `run.py`.  Runtime is dominated
by the FFT autocovariance passes (three estimator runs: the full trajectory
plus the two halves used for the shrinkage diagnostic); the largest inputs
(M = 80 000, d = 6) take about 2.5 s and 140 MB on a single core, comfortably
inside the limits.

## Method

The estimator is a *prewhitened* long-run covariance estimator, which is
equivariant under affine changes of the input coordinates (the error metric is
invariant under such changes, so this costs nothing and buys scale
robustness).

1. **Autocovariances.** `Gamma(k) = (1/M) sum_t (x_t - xbar)(x_t+k - xbar)^T`
   for all lags at once with a zero-padded FFT.  The divisor `M` (rather than
   `M-k`) makes the estimated sequence a positive semidefinite one, which the
   next step relies on.  Memory is bounded by processing one component at a
   time.

2. **VAR(p) prewhitening.** Yule-Walker fits of every order `p = 0..40` are
   obtained from the block Toeplitz system with one Cholesky factorisation.
   The order is chosen by AICc, but only among fits whose innovation covariance
   is positive definite *and* whose companion matrix has spectral radius below
   0.999.  This stability filter matters: unconstrained Yule-Walker/least
   squares VAR fits of too high an order are frequently non-stationary, and
   `Psi(1) = (I - sum A_i)^{-1}` then explodes.

3. **Residual bandwidth.** The fitted model gives
   `H = Psi(1) Lambda Psi(1)^T` with `Lambda` the long-run covariance of the
   residuals `u_t = x_t - sum_i A_i x_{t-i}`.  `Lambda` is estimated with a
   Bartlett kernel whose bandwidth is chosen by a *block* significance rule:
   lags are grouped in blocks of 32 and a block is kept while the whitened sum
   of its autocovariances exceeds its own sampling noise.  Testing lags in
   blocks instead of individually is essential - a residual chain can carry an
   autocorrelation that is individually insignificant at every lag yet still
   accumulates to a sizeable contribution (typical when a moving-average-like
   process is prewhitened by a short autoregression).

4. **Shrinkage.** The estimate is finally shrunk toward zero by a factor
   `c = d/(d+v)`, where `v` - the squared whitened error of the estimate - is
   estimated from a split-half replication: the estimator is run again on each
   half of the trajectory and their disagreement measures how variable it is.
   For a variance-dominated error this is the factor that minimises the
   expected Frobenius error; it is close to one when the trajectory is long
   enough for the estimate to be precise and smaller when it is not.  The
   whole step is equivariant because the disagreement is measured in the
   metric of the estimate itself.

5. **Output.** `H` is symmetrised and projected back to the positive
   semidefinite cone if it has a negative eigenvalue beyond the allowed
   tolerance, then written as a C-order little-endian float64 `.npy`.

The whole computation uses only the current input; no state is carried between
calls and no randomness is used.

## Design notes

* Because the metric whitens by the reference matrix, relative errors matter
  and scale-dependent tuning does not; every step above is invariant (exactly,
  not approximately) under `x -> C x + b`.
* The two ingredients cover complementary regimes: the parametric part
  extrapolates geometrically decaying tails (near-integrated dynamics, where a
  truncated kernel sum is badly biased), while the kernel part on the
  prewhitened residuals absorbs model misspecification (moving-average-like or
  non-linear chains, where the parametric part alone is biased).
* Fallbacks: if the VAR stage fails for any reason the estimator reduces to a
  plain Bartlett-kernel sum of the raw autocovariances; if that fails too it
  returns the lag-zero covariance, and only if even that is impossible the zero
  matrix.
