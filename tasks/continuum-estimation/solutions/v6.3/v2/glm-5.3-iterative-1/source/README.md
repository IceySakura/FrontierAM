# Continuum-limit estimation from positive discretization levels

Estimates the limiting value `t` of a convergent calculation `y(x)` as the
positive discretization level `x` tends to zero, given four or five (possibly
non-uniform, unsorted) levels.

## Running

    /bin/sh /workspace/submission/run.sh            # reads  /workspace/inputs/input.json
                                                    # writes /workspace/result/output.json
    /bin/sh /workspace/submission/run.sh IN OUT     # optional explicit paths (development)

The script needs nothing but the bundled Python 3.11 / NumPy / SciPy runtime
(which the verifier puts first on `PATH`) and runs single-threaded in about one
second, well inside the 60-second budget. Output is exactly
`{"estimate": <finite JSON number>}`; the result directory is created if needed.

## Files

| file | role |
| --- | --- |
| `run.sh` | entry point; resolves the interpreter and forwards the paths |
| `solve.py` | the whole estimator (pure Python + NumPy/SciPy, no data files) |

## Method

The error of every numerical process of the kinds listed in the statement has a
smooth asymptotic expansion in the level,

    y(x) = t + c1 x^{p1} (log x)^{m1} + c2 x^{p2} (log x)^{m2} + ...

with unknown, generally non-integer orders. With only four or five observations
the leading **two** correction terms are the most that can be identified, so the
working model is the generalized (two-term) Richardson form

    y(x) = t + a x^p + b x^q .

It is fitted by **variable projection**:

1. The levels are sorted and rescaled by the coarsest one (`x -> x/x_max`), and
   the values are centred and scaled. Both transformations are exact symmetries
   of the model family (the powers merely re-scale their coefficients), so the
   answer is unchanged while the design matrix stays well conditioned whatever
   units a case uses.
2. For every trial `(p, q)` the linear parameters `(a, b, t)` are the
   least-squares solution of `[x^p | x^q | 1]`, which reduces the fit to a
   two-dimensional profile problem in the exponents only.
3. The profile sum of squares is minimised by a dense `(p, q)` grid (40 x 20)
   followed by Nelder-Mead refinement from the eight best grid points. The grid
   restarts make the search effectively global, which matters because the
   profile is multimodal; the refined exponents then give the final `t`.

This is deliberately the *richest identifiable* model: with five levels the
two-term form is exactly determined and its residual therefore carries no
information, so adding more structure (three powers, extra logarithmic factors)
cannot be justified from the data and only produces arbitrary exact fits.
Empirically the two-term projection is also the estimate whose error is closest
to the size of the first unmodelled correction term, i.e. it extracts nearly all
the information the levels contain.

### Safety

* If the two-term profile degenerates (non-finite limit, or an extrapolation more
  than fifty data-spreads away from the finest level — a symptom of a
  rank-deficient design), the estimate falls back to the one-term model
  `t + a x^p` and finally to the finest level itself.
* Every failure path is guarded, so the program always writes a finite number
  and exits successfully. Degenerate inputs (a single level, constant values,
  extreme magnitudes `1e-12`…`1e12`, three or fewer levels) are handled.
* The estimator is deterministic (fixed grids, no random restarts).

## Validation

Against the eight public development cases the public `self_check.sh` reports
`R = 6.78` (no invalid cases), i.e. roughly seven correct digits on a typical
case. Robustness was additionally checked on synthetic edge cases (extreme
value scales, extreme level scales, constant data, one/two/three levels,
unsorted input).
