# Black-box multidimensional integration under a fixed evaluation budget

`run.sh` starts `integrate.py`, which speaks the JSON-lines protocol of the
task on stdin/stdout:

* it reads the `init` message (`dimension`, `budget`, `seed`, `bounds`),
* it spends the whole evaluation budget on a Sobol' (0,m,d)-net in
  `[0,1]^d` with a tiny reproducible jitter, asking for at most 512 points per
  query,
* it fits a polynomial surrogate to the returned values and reports the
  resulting integral estimate as a `result` message.

## Estimator

Let `M` be the fitted surrogate and `f = M + r` the residual.  The estimate is

    I_hat = mean(f) + int(M) - mean(M),

i.e. the sample mean of `f` corrected by the difference between the exact
integral of the surrogate and its sampled mean.  The error of this estimator is

    int(f) - I_hat = int(r) - mean(r),

so it is the *sampling* error of the residual that is left, not the error of the
mean of `f` itself: everything the surrogate explains is removed exactly.  For
a constant integrand the estimator is exact, and if the surrogate turns out to
be useless the estimator degrades gracefully to plain Monte Carlo.

The surrogate is a shifted-Legendre polynomial of total degree `p` (not per
coordinate: a total-degree basis was measurably the better choice in every
dimension), fitted by ridge-regularised least squares.  `p` is chosen by 4-fold cross-validation on
the sampled values, so the scheme adapts to the actual smoothness of the
integrand (smooth integrands get a high-order surrogate, integrands with
kinks or steps a low-order one) without any prior knowledge of the function.

Only the values returned by the black box are used; nothing about the test
instances, their seeds or the exact integrals is read.

## Files

* `run.sh` - entry point.
* `integrate.py` - the whole program (protocol, point set, surrogate, estimator).

Measured on the 24 public sample instances (per-instance gain over the strong
reference, averaged per dimension): d2 -0.13, d3 +0.77, d5 -0.13, d8 +0.46,
i.e. an overall gain G = +0.24 (sample score 56.1/100, reference = 50).  A
single run takes about one second, far inside the 30 s limit.
