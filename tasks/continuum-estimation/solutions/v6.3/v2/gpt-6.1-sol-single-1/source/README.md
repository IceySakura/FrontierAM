# Continuum Estimator

Run with the supplied offline Python 3.11, NumPy, and SciPy runtime:

```sh
/bin/sh /workspace/submission/run.sh
```

The default input is `/workspace/inputs/input.json`; the program creates
`/workspace/result/output.json` containing exactly one finite numeric `estimate`.
For local testing, two optional arguments override those paths:

```sh
PATH=/workspace/runtime/bin:$PATH /bin/sh /workspace/submission/run.sh INPUT OUTPUT
```

The estimator sorts and normalizes the observations. It first checks simple
asymptotic models that leave at least one observation for validation. Otherwise,
it considers power series, noninteger orders and spacings, logarithmic
corrections, and fractional endpoint corrections. A feature-space QR
factorization supports closely spaced levels. Leading orders and correction
scales are integrated numerically, with prior mass on common exact orders.
Selected expansions are interpolated for bias reduction, and a weighted median
combines the limit estimates without averaging incompatible extrapolations.

The implementation uses one process and one numerical thread. It requires no
compilation, downloads, external services, saved training data, or persistent
state. Numerical failures have a finite finest-level fallback, and computation
has an internal time guard.
