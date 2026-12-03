# Continuum estimation

Estimates the limiting value `t` as `x -> 0` from a small set of positive
discretization levels `x` and approximations `y`.

```
$ sh run.sh [INPUT.json] [OUTPUT.json]
```

Defaults (omitted arguments): `/workspace/inputs/input.json` ->
`/workspace/result/output.json`.

The program reads one JSON object with exactly the keys `"x"` and `"y"`,
validates it (`x` finite, strictly positive, distinct; `y` finite; equal
lengths; at least two points), and writes one JSON object:

```json
{"estimate": <finite number>}
```

`allow_nan=false`, so a non-finite estimate is rejected rather than written.
The file is written to a temporary name in the same directory and renamed into
place, and the result directory is created if it does not exist.

## Method

The asymptotic form of the error is unknown, and no single extrapolation model
is right for every case. Worse, the scoring rule is the **mean of `log10(loss)`**
clipped to `[1e-12, 1]`, so one catastrophic case (`log10 ~ 0`) cancels out any
gain elsewhere. Accuracy is therefore secondary to robustness: a wildly wrong
estimate is far more expensive than a slightly imprecient one.

The program builds a catalog of roughly 160 candidate estimates from several
families and aggregates them with the **median**, which has a 50% breakdown
point — a fit that is badly conditioned, near-singular, or simply wrong for the
case at hand contributes exactly one vote and is discarded.

### Catalog

Candidates use the `k` finest levels (smallest `x`) for `k` in `{3, 4, n}`,
plus the two-point Richardson baselines and one `n`-point polynomial:

| family | model | notes |
| --- | --- | --- |
| `y_minx` | `t ~ y(x_min)` | zeroth-order guess |
| `rich1` | first-order Richardson | two finest levels |
| `rich2` | second-order Richardson | two finest levels |
| `sp_*` | `t + c·x^p` | `p` on a 355-point grid from 0.05 to 300, best `p` by residual |
| `lc_*` | `t + c₁·x^p + c₂·x^p·log x` | `p` on `grid[::5]` |
| `tp_*` | `t + c₁·x^p¹ + c₂·x^p²` | `p² > p¹`, over a 43×43 exponent grid |
| `poly_*` | polynomial in `x` | degrees 1, 2, 3 (degree < number of points) |
| `poly_nm2` | interpolating polynomial of degree `n-2` | through all points |

Each `*` suffix is `all` (all `n` points), `3` (3 finest), or `4` (4 finest),
omitted when too few points exist.

### Why the median

A variable-projection two-power fit (`tp_*`) can fit near-exact data with
`rss ~ 1e-12` for several `(p¹, p²)` pairs that extrapolate `t` by wildly
different amounts (on the public dev set, case_002 swings by ~2.0 across
grids). That fit is *accurate* on some cases and *unstable* on others; because
it is only one vote among many, it improves the cases it fits without being
able to destroy the cases it does not. The same reasoning excludes model
selection (AICc/BIC/GCV/leave-one-out), top-k averaging and exponential
weighting: experiments showed all of them under-perform the plain median on the
development cases.

Grids are fixed compile-time constants. The program performs no I/O other than
reading its input and writing its output, downloads nothing, and uses no state
beyond the input file.

## Performance

On the 8 public development cases (`sh public/self_check.sh`), the program
scores **R ≈ 7.4** (mean `log10(loss)` ≈ −4.6), well below the first-order
Richardson baseline R_U ≈ 8.7, and runs each case in well under a second on a
single core — comfortably inside the 60 s wall-clock budget.

## Files

| file | purpose |
| --- | --- |
| `estimate.py` | the estimator: catalog, median aggregation, validation, I/O |
| `run.sh` | driver: sets `PATH` so `/workspace/runtime/bin` comes first, then execs `estimate.py` |
| `README.md` | this document |

The package contains no hidden files, no symlinks and no answer tables.
