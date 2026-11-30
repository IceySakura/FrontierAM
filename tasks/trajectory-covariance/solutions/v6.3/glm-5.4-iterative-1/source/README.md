# Long-run covariance from a single trajectory

This directory contains a self-contained estimator for the long-run covariance
matrix `H = lim n Cov(mean(X_1..X_n))` of a single vector-valued trajectory.

## Usage

```sh
./run.sh /absolute/input.npy /absolute/output.npy
```

The input is a C-order, little-endian `float64` NumPy array of shape `(M, d)`.
The output is a single `(d, d)` `float64` NumPy array. No build step is needed.

## Dependencies

* Python 3
* NumPy

The implementation is deterministic (the only randomness is a fixed-seed
`numpy.random.default_rng(1)` used for k-means restarts).

## Method

The estimator is adaptive and combines four components:

1. **Exact finite support.** If the trajectory contains a small number of
   repeated rows, the rows are treated as states of a finite Markov chain. The
   transition matrix is estimated from transition counts and the long-run
   covariance is computed exactly from the chain's stationary distribution and
   fundamental matrix. This is essentially exact for a finite-state chain
   observed without noise.

2. **Clustered finite support.** If the rows are noisy but form well-separated
   clusters, k-means labels are used as Markov states. A cheap variance-ratio
   pre-check, an elbow test and a BIC gain test reject arbitrary partitions of
   continuous chains. The same finite-Markov long-run formula is then used.

3. **VAR(p) with BIC order selection.** For continuous chains, a VAR(p) model is
   fitted by least squares for a small grid of orders. The order is selected by
   BIC and the implied long-run covariance is
   `(I - sum A_i)^-1 C (I - sum A_i)^-T`. This is close to exact for linear
   dynamics and is a good Wold approximation for ARMA-like chains.

4. **Capped exponential tail.** The symmetrized sample autocovariances are
   fitted with a single exponential tail. The tail sum is extrapolated
   analytically, but the extrapolation is capped relative to the truncated sum
   and shrunk when the fitted decay rate is too close to one. This is the main
   estimator for slowly mixing reversible chains.

5. **Adaptive lag-window spectral estimate.** A Tukey-window estimate is
   computed with a window length derived from the fitted correlation length.
   For near-unit-root dynamics the finite-order VAR fit can be badly biased in
   the small-eigenvalue directions; the lag-window estimate is much more
   stable there.

6. **Whitened-disagreement blend.** The VAR and spectral estimates are compared
   in the spectral estimate's whitened coordinates. When they agree, the
   efficient VAR fit is used; when they disagree strongly, the estimator moves
   toward the more stable spectral estimate. A similar sample-size-dependent
   blend is used for finite-state chains, where the exact Markov fit is
   accurate at large samples and the spectral estimate is safer at small ones.

The final matrix is symmetrized and projected to the positive semidefinite cone
before being written. The code falls back to the sample covariance if anything
unexpected happens, so a valid matrix is always produced.
