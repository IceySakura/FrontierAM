# Continuum estimation from positive discretization levels

`run.sh` reads `/workspace/inputs/input.json` (`x`, `y` arrays of equal length)
and writes `/workspace/result/output.json` containing `{"estimate": ...}`.
Optional arguments `INPUT OUTPUT` override the paths (used by the public
self-check).

## Method

The data come from a deterministic calculation, so apart from floating point
round-off they carry no noise.  That makes *model testing* possible: a model
with fewer parameters than data points can only fit to round-off level if it is
the true structure of the error expansion.

`estimate.py` implements three layers.

1. **Structured low-parameter search (one spare degree of freedom).**
   A library of two-term models with a single free exponent is scanned and
   refined by variable projection (linear parameters by least squares, the
   exponent by a dense scan plus Levenberg-Marquardt):
   `L + c1 x^p + c2 x^(p+d)` for a range of gaps `d`, `L + c1 x^p + c2 x^(r p)`,
   and logarithmic variants `x^p log x`, `x^p (log x)^2`, `x^p log x + x^(p+d)`,
   `x^p + x^(p+d) log x`.  With four points the library is reduced to
   three-parameter models (`L + c x^p`, `L + c x^p log x`, `L + c(x^p - x^(p+d))`).
   If the best residual is at round-off level the model is accepted and `L` is
   exact to nearly machine precision.

2. **Generalized Richardson with two unknown exponents.**
   `y = L + c1 x^p + c2 x^q` is solved by variable projection.  With five points
   the system is square, so the exponents are located by a dense two-dimensional
   scan (which also reveals isolated exact solutions), the best candidates are
   polished with Levenberg-Marquardt, and among the near-exact solutions the
   physically plausible one (positive, separated exponents, moderate
   coefficient ratio) is selected.

3. **Four-point case.**  The two-term model is under-determined there, so the
   exact solutions of the structured families (`p, p+d` with `d` in
   {1, 1.5, 2, 2.5, 3} and `p, r p` with `r` in {2, 3, 4}) are combined by a
   median, restricted to leading exponents that make the error actually vanish.
   When no such solution exists the well-conditioned one-term model
   `L + c x^p` (which keeps one degree of freedom) is used instead.

Everything is guarded: any failure falls back to the observation at the
smallest level, the result is always a finite JSON number, and a single case
runs in a few seconds on one CPU.
