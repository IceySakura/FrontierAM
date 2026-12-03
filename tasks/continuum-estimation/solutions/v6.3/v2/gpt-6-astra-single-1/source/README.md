# Continuum Estimation

The submission estimates a zero-level limit from the current four or five
observations. It requires only the supplied Python 3, NumPy, and SciPy runtime.
There is no installation or build step, network use, saved state, or data table.

## Running

```sh
/bin/sh /workspace/submission/run.sh
```

By default this reads `/workspace/inputs/input.json` and writes
`/workspace/result/output.json`. Optional input and output paths are supported:

```sh
PATH=/workspace/runtime/bin:$PATH /bin/sh /workspace/submission/run.sh INPUT OUTPUT
```

The output contains exactly one finite numeric field, `estimate`.

## Method

The observations are sorted and normalized. The error is represented by a
mixture of smooth asymptotic series with an unknown leading positive power.
Ordinary, even-power, endpoint-singularity, logarithmic, and fractional-spacing
expansions are considered. Discrete common convergence orders and a continuous
distribution of orders are both included. Higher-order coefficient scales are
marginalized. For five observations, overdetermined least-squares asymptotic
models provide additional candidates.

The constant limit and the overall error amplitude are eliminated analytically.
QR factorization of feature differences avoids forming ill-conditioned
covariance matrices. Adaptive quadrature resolves narrow peaks in the
continuous-order likelihood. A posterior-weighted median of conditional limit
estimates limits the influence of weakly determined extrapolations. A separate
checked path recognizes exact single-power and low-degree series models only
when unused observations agree to roundoff.

All numerical libraries are restricted to one thread. An internal deadline
leaves time to write the required output; the finest observation is retained
as a finite fallback. No public truth files are accessed by the program.

## Files

- `continuum.py`: numerical estimator.
- `main.py`: input/output protocol and deadline handling.
- `run.sh`: single-threaded entry point.
- `test_continuum.py`: protocol, exact-model, invariance, and edge-case tests.

## Tests

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /workspace/runtime/bin/python3 /workspace/submission/test_continuum.py
sh /workspace/public/self_check.sh
```
