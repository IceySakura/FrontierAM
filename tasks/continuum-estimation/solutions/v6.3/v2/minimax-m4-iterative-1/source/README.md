# Continuum estimation from positive discretization levels

`run.sh [INPUT [OUTPUT]]` (defaults: `/workspace/inputs/input.json`,
`/workspace/result/output.json`) runs `estimate.py`, which writes
`{"estimate": <finite number>}`.

## Method

The data are four or five levels `(x_i, y_i)` of a convergent calculation whose
error has a smooth asymptotic expansion of unknown order, with unknown correction
terms and possibly logarithmic factors:

    y(x) = t + sum_j a_j x^{p_j} (log x)^{m_j}

1. **Fine-scale exponent.**  The three finest levels are fitted exactly with the
   one-term model `t + a x^p`.  The resulting exponent `p_f` is the local effective
   order of the error.  It is the quantity closest to the true leading order,
   because the finest levels are the ones deepest inside the asymptotic regime,
   while the coarse levels are frequently outside it and bias every least-squares
   fit over the whole range.

2. **Correction structures.**  With `p_f` fixed, five structures of the form
   `x^p, x^p log x, x^{p+1}, x^{p+2}, ...` are solved for `t` with an SVD
   least-squares solve.  The logarithmic companions let the model adjust the
   effective exponent (`x^{p+d} = x^p (1 + d log x + d^2/2 log^2 x + ...)`) and so
   absorb the curvature of the error trend.

3. **Integer-order detection.**  When `p_f` lies within 0.1 of an integer the
   method is very likely of integer order, and the bias of `p_f` is removed by
   snapping the exponent to that integer.  At the snapped exponent the plain power
   structures `x^p, x^{p+1}, ...` and `x^p, x^{p+2}, ...` are solved, together with
   the geometric (Pade-like) models `c x^p / (1 - rho x^d)`, `d = 1, 2`, which
   resum a whole geometric correction series and are fitted by nonlinear least
   squares.

4. **Combination.**  Every model contributes a correction `D_m = t_m - y_finest`;
   the estimate is `y_finest + median(D_m)`.  The median makes the result robust
   against a single structure extrapolating wildly, and the diversity of the
   structures cancels most of the individual model biases.

When the three finest levels admit no such exponent (a non-monotone error trend)
the estimate falls back to the median of three conservative extrapolations.

Implementation: NumPy plus `scipy.optimize` (`brentq`, `least_squares`); a run
takes about one second, almost all of it interpreter start-up.
