# Overlapping batch means (OBM), NumPy backend

Run `./run.sh INPUT.npy OUTPUT.npy`. This is the same single-chain check
used in the public r3 study, now packaged for the grading image. It is
independent of the Poisson estimator. It implements the batch-size pilot
and covariance formula of CRAN `mcmcse` 1.5-0, `mcse.multi` with method
`obm`, no adjustment and `r=1`. The input is a row-major array of samples;
the output estimates long-run covariance, without division by chain length.

The calculation uses the pilot's final 50,000 rows, a marginal AR order
capped by the dimension, and the release's `b/n` coefficient on the sum
of overlapping batch-mean outer products for `b>1`. See the independent
per-input equivalence criterion in `../OBM_VALIDATION.md`.
