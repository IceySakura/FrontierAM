# Continuum limit from positive discretization levels

`run.sh` reads the case's `x`/`y` arrays and writes a single-field JSON file
`{"estimate": <finite number>}`.

* No arguments: `/workspace/inputs/input.json` -> `/workspace/result/output.json`.
* Optional: `sh run.sh INPUT OUTPUT`.

## Method

The observations are exact samples of a limiting value plus a smooth error
expansion, modelled as

    y(x) = L + sum_k c_k x^(p_k) (log x)^(q_k),   q_k in {0,1,2},

with an unknown number of terms, unknown (possibly non-integer, possibly
confluent/repeated) exponents and unknown coefficients.  Four or five levels
cannot identify such an expansion uniquely, so the program combines several
estimates instead of trusting one fit:

1. **Effective order.** Three-point Aitken relations on the finest levels give
   a robust local exponent `p_loc`.  A continuous one-parameter fit of the
   confluent model `y = L + x^p (a + b log x)` gives a second exponent `p_log`
   and its own extrapolated limit; `p_log` is often much closer to the true
   leading order when logarithms are present.  Implausible values are
   discarded and replaced by `p_loc`.

2. **Model dictionary.** About five thousand candidate expansions are fitted
   by linear least squares after an affine normalization of `y` and `x`:
   arithmetic exponent ladders `p0, p0+d, ...` on a fine grid of `p0`, seven
   spacings `d`, six variants with logarithm factors (leading, repeated,
   all-term, confluent, ...), and both one and two terms fewer than the number
   of observations.

3. **Bayesian-style averaging.** Each candidate is weighted by a Gaussian
   prior on `p0` centred at `p_loc`, at `p_log`, or at their midpoint (with
   different widths), by priors on `d` and on logarithm factors, and by
   numerical quality (condition number, residual, coefficient magnitude).
   A weighted median of the candidate limits is taken for each prior.

4. **Robust blend.** Four such weighted medians plus the confluent-log
   extrapolation are combined with a median (a slightly different subset is
   used for four-point inputs, where the confluent fit is degenerate).  The
   final value is clipped to a generous interval around the observed values
   so that no ill-conditioned fit can produce a meaningless answer.

All arithmetic is invariant to shifts/scalings of `y` and rescalings of `x`.
Any unexpected failure falls back to a two-point Aitken/Richardson value and
ultimately to the finest observation, so a finite, valid output is always
produced.

Dependencies: Python 3.11, NumPy 1.26, SciPy 1.12 (the bundled offline
runtime).  Single-threaded; roughly two seconds of CPU per case including
interpreter startup, no network, no persistent state, no build step.
