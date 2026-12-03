# Continuum estimation from positive discretization levels

Estimate the limiting value `t = lim_{x -> 0+} y(x)` from a small number
(4 or 5) of positive levels `x` and the corresponding values `y`.

## Usage

```sh
/bin/sh /workspace/submission/run.sh                    # uses the task paths
/bin/sh /workspace/submission/run.sh INPUT OUTPUT       # explicit paths (development)
```

* input : JSON object with exactly the keys `x` and `y` (equal length arrays,
  finite numbers, `x > 0`, all `x` distinct, order arbitrary)
* output: JSON object with exactly the key `estimate` holding one finite number

The program creates the output directory if necessary, writes
`{"estimate": <number>}` and exits with status 0.

## Method

The observations are treated as a truncated asymptotic expansion of the
quantity that is being extrapolated,

```
    y(x) = t + c1 * x**p1 + c2 * x**p2 + ...            (optionally with
                                                       logarithmic factors)
```

so that the wanted limit is the constant term `t` of that expansion.  The
exponents are unknown, which makes the problem a nonlinear least-squares
problem in the exponents only ("variable projection"): for fixed exponents the
coefficients – including the intercept `t` – are obtained by an ordinary
linear least-squares solve.

`solver.py` implements the following pipeline.

1. **Normalisation.**  The levels are rescaled to `u = x / max(x)` so that
   `u**p` is well conditioned for every exponent, and the values are centred
   and scaled.  This keeps the normal equations well behaved for exponents
   between 0 and 8.

2. **Candidate models.**  A small family of expansions is considered, each
   described by the basis functions it uses and the number of free exponents:

   | name   | basis functions                          | free exponents |
   |--------|------------------------------------------|----------------|
   | `pw`   | `x^p`                                    | 1              |
   | `pwl`  | `x^p`, `x^p log x`                       | 1              |
   | `pwp1` | `x^p`, `x^(p+1)`                         | 1              |
   | `pw2p` | `x^p`, `x^(2p)`                          | 1              |
   | `pwl2` | `x^p`, `x^p log x`, `x^p log^2 x`        | 1              |
   | `pwp`  | `x^p1`, `x^p2`                           | 2              |
   | `pwlp` | `x^p1`, `x^p2`, `x^p1 log x`             | 2              |
   | `pwpl` | `x^p1`, `x^p2`, `x^p2 log x`             | 2              |
   | `pw3`  | `x^p1`, `x^p2`, `x^p3`                   | 2              |

   Logarithmic factors are included because endpoint singularities in
   quadrature rules and stiff/oscillatory ODE schemes produce terms such as
   `h^2 log h` in the error expansion.

3. **Global optimisation.**  For one free exponent the residual is scanned on a
   dense grid and refined with a bounded golden-section search.  For two free
   exponents the residual is evaluated on a full two-dimensional grid; the
   grid evaluation is vectorised (the three linear parameters are obtained in
   closed form with Cramer's rule and the residual is evaluated directly, which
   avoids both singular-matrix failures and catastrophic cancellation).  The
   most promising grid points are then polished with a Nelder-Mead simplex.
   This exhaustive start makes the result independent of the initial guess and
   avoids the spurious local minima that a plain local optimiser finds for the
   two-exponent models.

4. **Model selection.**  Every candidate is scored by the root-mean-square
   residual of the fit.  Models that have fewer free parameters than there are
   observations are preferred (they are the only ones whose fit carries
   evidence), then models that reproduce the data to machine precision, then
   the remaining models.  The estimate is taken from the selected model.

5. **Robustness.**  Every step is wrapped so that a numerical failure can
   never prevent a valid answer: the program falls back to progressively
   simpler models and finally to a robust central value of the observations.
   The output is always a finite JSON number.

## Files

* `run.sh`   – entry point (POSIX shell)
* `solver.py`– the estimation program (NumPy / SciPy only)
* `README.md`– this file

No network access, no state outside the given input/output paths and no files
other than ordinary ones are used.
