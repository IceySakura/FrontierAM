# Continuum estimation

Estimates the limit t of y(x) as x -> 0 from 4-5 positive, possibly non-uniform levels.

## Model

The calculations behind the cases converge with smooth asymptotic expansions

    y(x) = t + sum_k c_k x^{p_k} (log x)^{l_k}

with unknown orders, unknown numbers of correction terms and possible logarithmic factors.
The data are deterministic, so the only "noise" is floating point rounding (unit roundoff U);
everything a fit leaves over is model error.

## Method

1. **Library.** A nested library of candidate structures is fitted by variable projection:
   the linear coefficients are solved in closed form (weighted least squares with column
   equilibration, weights 1/(U·(|y|+0.05·max|y|))) and every nonlinear exponent is found by a
   dense scan over [0.02, 16] followed by golden-section refinement.  The library contains

   * power ladders `p, p+1, p+2, ...`, `p, p+2, p+4, ...`, `p, p+3, p+6, ...`,
     `p, p+1/2, p+1, ...` with a free base exponent,
   * the same ladders with a logarithmic factor on one term (x^p log x next to x^p, etc.),
   * the same ladders with classical fixed bases 1/2, 1, 3/2, ..., 8,
   * two-term models with two free exponents,
   * polynomial extrapolation through the k finest levels.

2. **Error budget.** Inside a family the estimates form a ladder t_1, t_2, ...;
   `|t_{k+1} - t_k|` is a direct estimate of the truncation error of t_k (the top rung
   extrapolates the decay of the differences).  Adding the amplified rounding
   `U·sum_i |dt/dy_i|·|y_i|` gives every fit an honest risk.

3. **Consensus and blending.** The estimate is the inverse-variance centre of the fits that
   agree with the lowest-risk fit within a few risks.  That model estimate is blended, in
   inverse proportion to its risk, with the value at the finest level.  The raw finest value is
   a provably safe fallback for monotone convergent data (|y0 - t| <= |y1 - y0|), so cases that
   are already converged at the finest level are left essentially untouched, while genuinely
   expanding cases are extrapolated.

4. **Safety.** The estimate is never moved outside the data span, a `try/except` chain falls
   back to the finest value / median on any numerical failure, and the output is always a
   finite JSON number.

## Usage

    sh run.sh [INPUT [OUTPUT]]

Without arguments it reads `/workspace/inputs/input.json` and writes
`/workspace/result/output.json` containing exactly one field, `estimate`.
Requires Python 3 with NumPy (the bundled runtime); no network access, one thread.
A case takes about 1-3 seconds on one CPU.
