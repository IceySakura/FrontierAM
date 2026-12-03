# Continuum-limit estimator

`run.sh` reads `/workspace/inputs/input.json` (or `INPUT OUTPUT` paths supplied
as arguments) and writes `{"estimate": ...}` to `/workspace/result/output.json`.
It uses only the bundled Python 3.11 + NumPy, one thread, and about one second
per case.

## Method

`estimator.py` treats the observations as samples of a smooth asymptotic
expansion at `x = 0`,

    y(x) = t + sum_j c_j x^{p_j} log(x)^{k_j},

and builds a large library of short candidate bases. Each base has `n-1`
terms, where `n` is the number of levels (4 or 5), so that the intercept `t`
is determined by exact interpolation of the data. The libraries cover:

* arithmetic exponent ladders `p, p+d, p+2d, ...` with `d = 1/2, 1, 2` and
  geometric ladders `p, 2p, 3p, ...`;
* several placements of logarithmic factors (none, at every order, at the
  leading order, powers of `log x`);
* leading orders on a grid of quarters (plus thirds) up to order 8.

All interpolation systems and least-squares fits are solved in 80-bit
`numpy.longdouble` with a custom QR/Gaussian elimination; this matters for the
occasional nearly coincident levels.

For every candidate we compute diagnostics: the residual of the fit with one
fewer basis term, the residual with two fewer terms, leave-one-out prediction
errors, the change in the intercept when the highest-order term is removed,
coefficient sizes, and conditioning. Candidates are ranked by a score
dominated by the reduced-fit residual; a mild prior prefers quarter-integer
orders, and a stability filter rejects fits whose intercept changes too much
when the last term is dropped, and a coefficient-size filter rejects badly
conditioned fits. A soft stability penalty further favours well-behaved
expansions. The final answer is a weighted median of the best-scoring
expansion from each ladder family (or, with a different setting, the single
best expansion). Optional alternative bases, filters, score weights and
aggregation modes are selected through `config.json` (see `estimator.py`).

The program always writes a finite single-field JSON object, falling back to
the finest available observation in the unlikely event of numerical trouble.
