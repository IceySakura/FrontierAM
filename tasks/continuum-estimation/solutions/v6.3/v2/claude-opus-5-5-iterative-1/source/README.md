# Continuum estimation (x -> 0 extrapolation)

`run.sh` reads `/workspace/inputs/input.json` (`{"x": [...], "y": [...]}`) and writes
`/workspace/result/output.json` (`{"estimate": <float>}`). For local use: `run.sh INPUT OUTPUT`.
Only the bundled Python 3.11 + NumPy are used; no network, no state between runs. Typical run time is
~0.7 s per case (including interpreter start-up), peak memory ~100 MB.

## Method (`gpl2.py`)

The data are modelled as `y(x) = L + sum_j c_j phi_j(x)`, where the correction terms `phi_j` come from an
*exponent ladder* and the coefficients get a Gaussian prior `c_j ~ N(0, sigma^2 r^(2(p_j - p_0)))`
(x is normalised by its largest level, `sigma` is profiled out, `r` is a decay hyper-parameter on a grid).
`L` has a flat prior. For every ladder and `r` the Gaussian-process evidence and the posterior mean/variance of
`L` are computed in closed form with a numerically stable augmented QR factorisation (ridge form,
`det(K)·1'K^-1 1 = eta^m det(M)`), batched over all candidates.

Ladder families (leading order `p0` on a 0.05 grid in [0.15, 6], integers get a prior boost):

* `INT` p0, p0+1, ... (one-step ODE methods, one-sided differences, generic expansions)
* `EVEN` p0, p0+2, ... (trapezoid/midpoint/Simpson/Gauss, central differences, symmetric schemes)
* `ZETA` p0, p0+1, p0+2, p0+4, ... and `EM` p0, p0+1, p0+3, ... (Euler-Maclaurin structures of partial sums,
  rectangle rules, harmonic-type sequences)
* `SING1/2/4` {p0 + j} united with a regular integer/even ladder (endpoint singularities, Navot expansions)
* `LOG1`, `LOGALL`, `LOGEVEN` terms `x^p log x` (logarithmic singularities)
* `EXP`, `EXPP` `exp(-k a/x)` and `x^j exp(-a/x)` (geometrically convergent sequences), `a` on a grid

The best fractional-order candidates are refined by a zoom search over `p0` (with an Occam penalty).
The final estimate is the Bayes decision for the log-error loss over the posterior candidate pool:
`argmin_z sum_k w_k * 0.5*log((z - L_k)^2 + kappa*v_k)`, with tempered weights `w_k ∝ exp(logpost_k / tau)`.

## Configuration (`CONFIG` in `solve.py`)

`w_int=5` (log-prior boost for integer leading orders), zoom refinement with Occam penalty 4,
`tau=2`, `kappa=10`, exponential families at prior weight -2. These were chosen with synthetic families
(quadrature with endpoint singularities, ODE steppers, finite differences, series, asymptotic expansions) and
confirmed on public test submissions: the log-loss decision rule, the integer prior and the Euler-Maclaurin
(`ZETA`/`EM`) ladders were the changes that helped; extra two-exponent ladders, nuggets and synthetic-tuned
family weights did not.

## Robustness (`solve.py`)

A first-order Richardson estimate is written immediately, then replaced by the model estimate if it is finite
and not absurdly far from the data. A 40 s alarm and exception handling fall back to an older single-file
estimator (`gpl.py`) and then to the Richardson value; the program always writes a finite number and exits 0.
