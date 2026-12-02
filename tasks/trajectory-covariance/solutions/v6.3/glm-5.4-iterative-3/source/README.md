# Long-run covariance estimator

Estimates H = lim_{n->inf} n Cov(Xbar_n) (the asymptotic covariance of the sample
mean of a single MCMC trajectory) from one trajectory x_1..x_M.

## Method

1. **Center** the trajectory: y_t = x_t - xbar.

2. **Select a VAR order** p in 1..10 by AICc (small-sample corrected Akaike
   information criterion) computed from the residual covariance of each least
   squares fit.  AICc is used rather than cross-validation because it is more
   stable for the strongly autocorulated regimes and slightly more accurate in
   experiments; the order is capped so that at least 12 d observations per
   parameter block remain.

3. **Fit VAR(p)** by ridge least squares (ridge = 1e-8 relative to the mean
   diagonal of the Gram matrix, for numerical stability only):
        y_t = sum_{k=1..p} A_k y_{t-k} + e_t,   Cov(e) = Sigma_e.

4. **Model-implied long-run covariance.**  With the companion matrix
        C = [A_1 ... A_p ; I 0 ... 0]
   and Sigma the noise covariance embedded in the top-left block, the stationary
   covariance of the companion state is X = C X C' + Sigma, i.e.
        X = (I - C)^{-1} Sigma (I - C)^{-T},
   and H is the leading d x d block of X.  Equivalently
        H = (I - sum_k A_k)^{-1} Sigma_e (I - sum_k A_k)^{-T}.

   This uses every lag through a low-dimensional parameterization, so its
   variance is far below direct truncation of the empirical autocovariances, and
   it stays stable when the autocovariance oscillates (mixed-sign dynamics),
   where lag-window truncation can fail badly.

5. **Fallback.**  If the fit is degenerate (non-finite result or an unstable
   companion matrix), a multivariate Geyer initial-monotone-sequence estimate
   computed from FFT autocovariances is used instead.

6. The matrix is symmetrized and projected onto the PSD cone (eigenvalues below
   zero are clipped; the result is exactly symmetric and PSD).

## Usage

    ./run.sh /absolute/input.npy /absolute/output.npy

`run.sh` invokes `python3 lrc.py INPUT OUTPUT`.  Input and output are single
NumPy `.npy` arrays (C order, little-endian float64, no pickle); the output has
shape (d, d).

## Dependencies

Python 3 with NumPy only.  No build step, no network access, single-threaded.
Runtime is about 0.4 s and peak memory about 85 MB for an 80,000 x 6 trajectory,
well inside the 5 s / 2 GiB limits.

## Source

`lrc.py` contains the whole implementation (autocovariances, Geyer IMSE
fallback, AICc order selection, ridge VAR fit, companion-form long-run
covariance, PSD projection).  No external code is used beyond NumPy.
