# Continuum estimation from positive discretization levels

Estimates the limiting value `t` of a deterministic calculation `y(x)` as the positive
discretization level `x` tends to zero, given four or five (possibly non-uniform, unsorted)
levels.

## Usage

```
sh /workspace/submission/run.sh            # reads /workspace/inputs/input.json
sh /workspace/submission/run.sh IN OUT     # development override
```

The script launches the bundled `python3` (NumPy only; SciPy is not required) and writes
`{"estimate": <finite number>}` to the output path, creating the directory if needed.

## Method

The observations come from deterministic numerics, so they carry no random noise — the only
error source is *model bias*.  The calculation is therefore an exhaustive structured
model search rather than a statistical fit.

1. **Sort** the levels ascending and form the model library

   ```
   y(x) = t + sum_{k=0}^{K-1} c_k x^(p + k q)          (arithmetic progression of exponents)
   y(x) = t + sum_{k=0}^{K-1} c_k x^(p + k q) log x    (one logarithmic factor)
   y(x) = t + c_1 x^p1 + c_2 x^p2                       (free exponents, variable projection)
   ```

   covering the expansions produced by composite quadrature (smooth `h^2, h^4, ...` and
   endpoint-singular `h^{a+1}, h^{a+2}, ...`), time steppers, finite differences, series and
   smooth asymptotics.

2. For every family the exponents are the only nonlinear parameters, so each candidate
   `(K, q, p)` is fitted by a **linear least squares** solve for `t` and the `c_k`
   (variable projection).  `p` is scanned on a fine grid (`0.02 … 14`) and `q` takes the
   values `1` and `2`, the two exponent spacings that dominate numerical practice; the
   leading exponent is deliberately left continuous.

3. Each candidate is scored by `log10(relative residual) + 0.5 * (#parameters)`.  Candidates
   that consume all degrees of freedom are kept only as a fallback when nothing else fits,
   because an exact interpolation carries no evidence about the extrapolation.

4. The best-scoring structure supplies the estimate; a small weighted blend of the top
   structures hedges against a wrong exponent spacing.  A final guard confines the limit to
   a generous multiple of the observed spread around the data, which prevents a pathological
   structure from reporting an absurd limit.

The estimator is deterministic, uses one thread, and completes a case in well under two
seconds including interpreter start-up.
