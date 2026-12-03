# Continuum Estimator

This offline Python program estimates a zero-discretization limit from four or
five positive levels. It uses the supplied Python 3.11, NumPy, and SciPy runtime;
there is no installation or build step.

Run with the supplied numerical runtime first on `PATH`:

```sh
/bin/sh /workspace/submission/run.sh
```

The default input is `/workspace/inputs/input.json`; the program writes
`/workspace/result/output.json`, containing only a finite numeric `estimate`.
For development, two optional arguments override the input and output paths.

```sh
PATH="/workspace/runtime/bin:$PATH" sh /workspace/submission/run.sh INPUT OUTPUT
```

## Method

The estimator sorts the levels and centers and scales the values, using extended
precision for the scalar normalization. It compares ordinary and fractional
power series, logarithmic corrections, mixed endpoint-singularity expansions,
rational error models, and two-power fits with unknown exponents.

Linear coefficients are eliminated by interpolation or variable projection.
Model evidence integrates over convergence orders and higher-order correction
scales. A mode-seeking decision rule targets logarithmic error, with a numerical
precision floor. Early exact-fit shortcuts require additional observations
that verify their residuals at roundoff scale.

## Execution

The program uses one process and one numerical thread. It does not access the
network, look up answers, or retain state between cases. The numerical search
has a 35-second budget, with a separate 50-second computation guard. A numerical
failure falls back to the value at the finest level so that the output remains
finite.

Source files:

- `estimator.py`: model integration, selection, normalization, and JSON interface.
- `calculations.py`: overdetermined checks for common numerical error functions.
- `rational.py`: pole-free rational extrapolations.
- `two_power.py`: fits with two unknown positive exponents.
- `run.sh`: portable entry point and single-thread environment settings.
