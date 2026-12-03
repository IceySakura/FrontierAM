# Continuum estimation from positive discretization levels

Estimates `lim_{x->0} y(x)` from 4–5 observations `(x_i, y_i)` at positive, distinct,
possibly non-uniformly spaced discretization levels, and writes
`{"estimate": <float>}`.

## Run

```sh
/bin/sh /workspace/submission/run.sh                 # reads /workspace/inputs/input.json
                                                     # writes /workspace/result/output.json
/bin/sh /workspace/submission/run.sh INPUT OUTPUT    # local development form
```

Only `python3` (3.11) and NumPy are used — no SciPy, no network, no state between
runs, one thread, no temporary files outside the result path. Typical runtime is
~0.1 s per case including interpreter start-up, far inside the 60 s limit.
`run.sh` creates the result directory if needed and always exits successfully with a
finite estimate: every failure path falls back to a simpler extrapolation and finally
to a plain value, so an invalid or missing output cannot happen.

## Method

The error of a discretization is modelled as a truncated asymptotic expansion

```
y(x) = t + Σ_k c_k x^{p_k} (log x)^{m_k},   m_k ∈ {0,1},   0 < p_1 < p_2 < …
```

which spans the case kinds named in the task: composite quadrature (integer,
half-integer and even ladders; the `x^{1+a}, x^2, x^{3+a}, …` ladders produced by
endpoint singularities), time stepping of order `p`, centred finite differences,
partial sums of convergent series, and expansions with logarithmic factors. Levels
and values are only ever shifted and rescaled by the harness, and this model class is
closed under both operations, so the fit is scale invariant: `x` is normalised by
`x_max` and `y` by its median and spread before fitting.

Three ingredients matter, because with four or five points the problem is
fundamentally under-determined:

1. **Variable projection over a dictionary.** For each model only the exponents are
   nonlinear; `t` and the `c_k` are eliminated by a least-squares solve. The whole
   dictionary is evaluated on grids of exponents with batched normal equations, so
   thousands of candidate fits cost a few milliseconds. Families: fixed integer,
   even and half-integer ladders; arithmetic ladders `p, p+d, p+2d` with `p` on a
   grid and `d` from a curated set; geometric ladders `p, 2p, 3p`; two free
   exponents; and logarithmic variants `x^p log x`, `x^p log x + x^p`,
   `x^p log x + x^{p+1}`.

2. **Asymptotic plausibility filter.** Candidates are kept only if the exponents are
   increasing and separated, the leading exponent is positive and bounded, and the
   fitted contributions `|c_k| x_ref^{p_k}` *decrease term by term* — the defining
   property of an asymptotic expansion. This removes the degenerate solutions
   (near-coincident exponents with cancelling huge coefficients, `p → 0`, exploding
   `t`) that plain least squares happily produces on 4–5 points.

3. **Parsimonious selection with exact-fit tie-breaking.** Models with as many
   parameters as observations fit exactly, so residual size alone cannot rank them.
   The best admissible candidate of every family is scored by
   `log(RSS) + λ · (#effective parameters)` (`λ = 0.3`, RSS floored at 1e-26 on
   normalised data), which prefers the simplest expansion that still explains the
   data, and the winner's exponents are then polished by a guarded coordinate
   descent that is accepted only if the residual does not increase.

The configuration (dictionary, plausibility filter, `λ`, refinement) was chosen on
the eight public examples and on synthetic cases generated from the same families —
random leading exponents (integer, half-integer and arbitrary), 2–5 terms with
geometrically decreasing contributions and random signs, non-uniform level grids
spanning up to three decades, plus arbitrary shifts and rescalings of `x` and `y`.
On that synthetic batch this estimator reaches `R ≈ 6.8` versus `R ≈ 8.6` for plain
polynomial (degree `n−1`) extrapolation and `R ≈ 9.5` for a single fitted power.

## Files

- `run.sh` — entry point invoked by the evaluator.
- `solve.py` — the complete estimator (input parsing, dictionary, selection, output).
- `README.md` — this file.
