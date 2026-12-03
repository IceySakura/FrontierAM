# Continuum estimation from positive discretization levels

`run.sh` reads `/workspace/inputs/input.json` (an object with `x` and `y`
arrays) and writes `/workspace/result/output.json` containing a single field
`{"estimate": <float>}` — the estimated limit of `y` as `x -> 0`.

```
sh /workspace/submission/run.sh                # uses the paths above
sh /workspace/submission/run.sh IN.json OUT.json   # local development
```

The program is one Python file (`src/estimate.py`); it needs NumPy, uses SciPy
when it is available and falls back to a NumPy-only implementation otherwise.
It runs in a few seconds per case on one CPU, never touches the network and
keeps no state between invocations.

## Method

A convergent numerical calculation approaches its limit like

```
y(x) = t + sum_j c_j * phi_j(x; p)
```

with `t` the limiting value, `c_j` the amplitudes of the leading correction
terms and `p` the *orders of convergence*, which are unknown and differ from
case to case.  The shapes `phi_j` are powers of the level, optionally
multiplied by logarithmic factors, because endpoint singularities and
logarithmic corrections are typical of quadrature rules with singular
integrands, difference formulas and time-stepping schemes.

The estimator

1. **rescales** the levels into `(0,1]` — every family in the library is closed
   under that change, and it keeps the design matrix well conditioned;
2. **fits the one-term models globally** (dense vectorised scan over the order
   of convergence, then a local polish).  If one of them reproduces the
   observations to round-off level, it is the true structure of the error and
   the limit is determined by the data alone;
3. **otherwise fits the two-term model globally** (differential evolution on the
   variable-projection sum of squares, then a local polish).  When this model
   reproduces the observations exactly, a multi-resolution refinement of the
   orders is added, which locates them to the last digit;
4. **falls back** to the logarithmic variants of the library if neither of the
   two models can represent the observations at all.

### Why the number of correction terms depends on the number of levels

With `n` observations and `k` shape columns the linear part of the model has
`k+1` free coefficients, so the data impose `n-k-1` independent conditions on
the orders of convergence.  The orders are pinned by the data only when there
are at least as many conditions as orders, i.e. `k <= n-3`.  Families with more
columns do fit the observations — they interpolate them — but the limit they
extrapolate to is then no longer determined by the data: the fits spread over a
one-parameter family of answers and different runs of the same fit can differ
by orders of magnitude.

Accordingly:

* **four levels** — only the one-term model has pinned orders, so the
  classical Richardson model `t + c x^p` is used;
* **five levels** — the two-term model `t + a x^p1 + b x^p2` has pinned orders
  and is used.

The library also contains the logarithmic variants of both models
(`c x^p log x`, `c x^p (log x)^2`, `a x^p1 + b x^p2 log x`,
`a x^p1 log x + b x^p2 log x`, `a x^p1 log x + b x^p2`,
`a x^p1 + b x^p2 (log x)^2`).

### Numerical care

* variable projection (the amplitudes are eliminated analytically) keeps the
  number of unknowns small and the search well behaved;
* the levels are rescaled and the columns equilibrated, which matters because
  `x^p` spans many orders of magnitude over the range of levels;
* the estimation is bounded by an internal deadline and by a 50 s alarm, and
  every estimate is checked for finiteness.  If anything goes wrong the program
  falls back to the value at the finest level, so a valid output file is
  always produced.

## Development

`sh /workspace/public/self_check.sh` runs the submission on the eight example
cases of `/workspace/public/dev` and reports the per-case losses and
`R = 12 + mean log10(loss)`.
