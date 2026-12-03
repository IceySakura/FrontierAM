# Continuum estimation (x -> 0 limit from 4-5 levels)

Entry point: `run.sh` (no arguments: reads `/workspace/inputs/input.json`, writes
`/workspace/result/output.json`; optional `INPUT OUTPUT` arguments for local use).
Implementation: `solve.py` (Python 3.11, NumPy, SciPy; single thread, offline).

## Method

The data are modelled as `y(x) = L + sum_k c_k x^{e_k} (log x)^{m_k}`, with `x`
normalised by its largest value.  A library of expansion families is searched:

* arithmetic exponent sequences `p, p+1, ...` and `p, p+2, ...` (long and short),
* logarithmic sequences `x^p log x, x^p, x^{p+1} log x, ...` and `x^p log x, x^p, x^{p+1}, ...`,
* mixtures of a free sequence `p, p+1, ...` with an integer sequence (1,2,3.. / 2,4,6.. / 1,3,5.. / 2,3,4..),
  as produced by quadrature of endpoint-singular integrands,
* two free leading exponents `p, q` each followed by unit steps.

Each candidate is scored by its REML marginal likelihood (the limit `L` integrated out
with a flat prior) under a Gaussian prior on the coefficients whose standard deviation
decays like `r^(e_k - e_0)`; the overall scale is profiled, `r` is chosen from a small
grid and a tiny noise floor represents rounding.  Leading exponents are scanned on a
grid and refined by bounded 1-D (or Nelder-Mead 2-D) optimisation; integer and
half-integer exponents are also tried exactly, and fitted (free) exponents pay a fixed
log-likelihood penalty (Occam factor).  The best-scoring model's leading terms are then
fitted exactly (least squares with at most n-1 terms) to give the estimate.

Safety: a provisional answer (two-level Richardson) is written before the search, the
search has a time budget, every numerical step is guarded, and absurd extrapolations
fall back to the simple estimate, so a finite estimate is always produced.

## Development

Tuned on the eight public examples and on a synthetic bench (composite quadrature with
smooth, algebraic and logarithmic endpoint behaviour, Euler/RK schemes, finite
differences, zeta-type partial sums and synthetic expansions with log factors), all
shifted, scaled and rescaled like the task data.
