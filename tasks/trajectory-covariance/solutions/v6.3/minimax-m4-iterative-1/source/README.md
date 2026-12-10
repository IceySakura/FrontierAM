# Long-run covariance estimator

`./run.sh INPUT.npy OUTPUT.npy` reads one trajectory `(M, d)` (float64, C order)
and writes the `d x d` long-run covariance estimate `H` (float64, C order,
symmetric, positive semidefinite).  Target: `Sigma = lim n Cov(mean of n steps)`,
scored by the whitened Frobenius error `||S^{-1/2}(H - S)S^{-1/2}||_F`.

## Method

Every step is affine equivariant, so the estimate is invariant under the fixed
invertible linear transform and shift that may have been applied to the input
coordinates.

1. **Centre and whiten.** The trajectory is centred and whitened with the
   symmetric square root of the lag-0 sample covariance; all later steps work
   in these coordinates (lag-0 covariance = identity).
2. **Sample autocovariances** up to a maximum lag by FFT (biased estimator, so
   the autocovariance sequence is positive definite).
3. **VAR(p) by Yule-Walker.** A multivariate Levinson-Whittle recursion gives
   the fitted model for every order `p = 0..pmax` and the implied long-run
   covariance `S_p = (I - sum A_i)^{-1} Omega_p (I - sum A_i)^{-T}`.  Inside the
   same loop the matrix `U_p` (sum of all blocks of the inverse of the `p x p`
   block autocovariance matrix) is accumulated by the recursion
   `U_p = U_{p-1} + (I - A_{p-1}(1)^T) Omega_{p-1}^{-1} (I - A_{p-1}(1)^T)^T`.
   It yields a calibrated estimate of the squared whitened error of `S_p`,
   `V_p = (1/M) [ d(d+1) + 2(d+1) tr(U_p S_p) ]`,
   which was checked against simulation (it matches the empirical mean squared
   error of `S_p` to within a few percent for linear Gaussian chains).
4. **Order selection by estimated MSE.**  The order minimises
   `C(p) = V_p + max(0, ||S_p^{-1/2}(S_{p'} - S_p)S_p^{-1/2}||_F^2 - c (V_{p'} - V_p))`
   with `p' = p + 15` and `c = 1.3`: the variance of the order-`p` estimate plus
   the part of its difference to a longer model that sampling noise cannot
   explain.  Unlike AIC/BIC this charges every extra lag what it actually costs
   at frequency zero, which matters for strongly autocorrelated chains, while
   the noise threshold keeps the order small when the chain is nearly white or
   antithetic (the threshold is raised further when the long-run covariance is
   below the lag-0 covariance).  The order is additionally restricted to at most
   three more than the BIC order (capped by the effective sample size `M / tau`),
   and to the BIC order itself for antithetic chains.  A safety net rejects fits
   whose implied long-run covariance is far larger than the model-free kernel
   estimate and the low-order fits.
5. **Bartlett lag window** with the Andrews (1991) plug-in bandwidth (VAR(1)
   pilot, trace criterion in whitened coordinates) is computed as a model-free
   reference: it bounds the admissible fits (safety net) and provides the
   preliminary autocorrelation time used by the BIC cap.  Mixing it into the
   estimate (weight `w_kern`) was tested on the public set with weights 0.2,
   0.1, 0.05 and 0; the parametric estimate alone was as good or better, so the
   default weight is 0.
6. **Shrinkage.**  The estimate is multiplied by `max(0.8, d / (d + V_p))`, the
   factor that minimises the expected squared whitened error of `c H` for an
   isotropic error of the calibrated size, then mapped back to the input
   coordinates, symmetrised and projected onto the positive semidefinite cone.

The whole pipeline is deterministic, needs only NumPy and takes about 0.2 s for
the largest inputs (80,000 x 6).  If anything goes wrong the program falls back
to a batch-means estimate and finally to the zero matrix, so it always writes a
valid array.

## Dependencies

Python 3 and NumPy only (no SciPy, no compilation, no network).  `build.sh` is
not needed and is not provided.

## Files

- `lrc.py` – the estimator and the command line entry point.
- `run.sh` – wrapper; pins the numerical libraries to one thread and sets
  `SEED=1`.
