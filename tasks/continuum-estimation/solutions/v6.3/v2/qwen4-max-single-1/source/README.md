# Continuum estimation

This package estimates the zero-level limit from four or five positive
discretization levels and their computed values.

## Run

```sh
/bin/sh /workspace/submission/run.sh
```

The default input is `/workspace/inputs/input.json`; the default output is
`/workspace/result/output.json`. For local checks, `run.sh` also accepts
`INPUT OUTPUT` arguments.

## Method

The solver sorts the levels and fits small asymptotic correction models of the
form `limit + sum a_j x^{p_j} (log x)^{k_j}`.

For four levels, it searches two-term power/log models on a quarter-order grid
and weights the fit toward the finest levels. For five levels, it also searches
structured three-term power and logarithmic models, plus a continuous
two-exponent generalized Richardson fit. Model choice uses residual size,
leave-one-out prediction, conditioning, and coefficient-scale guards. Nearly
coalescent exponents are treated as logarithmic corrections.

The implementation uses only Python, NumPy, and SciPy from the bundled offline
runtime. It forces single-threaded numerical libraries and writes exactly one
finite JSON number under the key `estimate`.
