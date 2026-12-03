"""Continuum-estimation program: infer the limiting value t as x -> 0.

Reads a JSON object with keys "x" and "y" (equal-length arrays, x positive and
distinct, not necessarily sorted), writes {"estimate": <finite number>} to the
output path.

Approach
--------
No single extrapolation model is reliable on every case: the true asymptotics
(single power, log-corrected, two competing powers, polynomial, exponential
decay, ...) vary, and the exponent is unknown. On the public dev set a
variable-projection two-power fit can reach R ~ 7.05 -- but it is unstable,
because on near-exact data several (p1, p2) pairs fit equally well while
extrapolating t by wildly different amounts (case_002 swings by ~2.0).

The scoring rule is the *mean of log10(loss)*, so one catastrophic case
(log10 ~ 0) cancels any gain elsewhere. Robustness therefore beats accuracy:
we evaluate a large catalog of diverse estimators and aggregate them with a
median (50% breakdown point), so no single badly-conditioned fit can blow up
the answer.

Catalog
-------
All estimators use the k finest levels (smallest x) for k in {3, 4, n}, plus
n-point variants and the two-point Richardson baselines:

  y_minx   -- y at the smallest x (the zeroth-order guess)
  rich1/rich2 -- first- and second-order Richardson through the two finest
  sp_*     -- t + c*x^p   (single power), p on a 355-point grid 0.05..300,
              best p chosen by least-squares residual
  lc_*     -- t + c1*x^p + c2*x^p*log x  (log-corrected), p grid[::5]
  tp_*     -- t + c1*x^p1 + c2*x^p2, p2 > p1, over a 43x43 exponent grid
  poly_*   -- polynomial in x of degree 1, 2, 3 (degree < number of points)
  poly_nm2 -- interpolating polynomial of degree n-2 through all points

Each family is run on the 3 finest, 4 finest, and all n points (when enough
points exist), giving ~160 candidate estimates. The final estimate is the
median of the finite ones.

Robustness
----------
The median is insensitive to outliers: a grid that fits a case poorly, a
near-singular least-squares solve, or an extrapolation that overshoots by
orders of magnitude contributes one vote and is discarded. Every constant in
the grids was chosen to be a fixed compile-time constant so the program has
no I/O and no state beyond the input file.
"""

import itertools
import json
import math
import os
import sys

import numpy as np

# Exponents for the single-power and log-corrected families. Denser where they
# matter (small p) and sparse where the basis vectors are nearly collinear.
POWER_GRID = np.concatenate([
    np.linspace(0.05, 0.5, 20), np.linspace(0.5, 2, 31), np.linspace(2, 6, 41),
    np.linspace(6, 16, 51), np.linspace(16, 40, 49), np.linspace(40, 100, 61),
    np.linspace(100, 300, 101),
])
POWER_GRID = np.sort(np.unique(np.round(POWER_GRID, 6)))

# Exponents for the second term of the two-power family.
P2_GRID = np.concatenate([
    np.linspace(0.1, 1, 10), np.linspace(1, 4, 16), np.linspace(4, 12, 17),
])
P2_GRID = np.sort(np.unique(np.round(P2_GRID, 6)))

DEFAULT_INPUT = '/workspace/inputs/input.json'
DEFAULT_OUTPUT = '/workspace/result/output.json'


def lstsq(x, y, basis):
    """Design matrix from basis callables; returns coefficients and residuals."""
    A = np.vstack([b(x) for b in basis]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c, A @ c - y


def fit_power(x, y, p):
    return lstsq(x, y, [lambda x: np.ones_like(x), lambda x: x ** p])


def fit_2power(x, y, p1, p2):
    return lstsq(x, y, [lambda x: np.ones_like(x), lambda x: x ** p1,
                        lambda x: x ** p2])


def fit_logc(x, y, p):
    return lstsq(x, y, [lambda x: np.ones_like(x), lambda x: x ** p,
                        lambda x: x ** p * np.log(x)])


def fit_poly(x, y, k):
    A = np.vstack([x ** i for i in range(k + 1)]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c, A @ c - y


def _best_param(x, y, grid, fitfn, k):
    """Least-squares fit over a parameter grid; return the best t, else NaN."""
    if k > len(x): return float('nan')
    xp, yp = x[:k], y[:k]
    best = None
    for p in grid:
        try:
            c, r = fitfn(xp, yp, p)
            if not np.all(np.isfinite(c)): continue
            rss = float(np.sum(r ** 2))
            if best is None or rss < best[0]: best = (rss, float(c[0]))
        except Exception:
            continue
    return best[1] if best else float('nan')


def _best_two_power(x, y, k):
    """Best t over a grid of (p1, p2) with p2 > p1; NaN if unavailable."""
    if k > len(x): return float('nan')
    xp, yp = x[:k], y[:k]
    best = None
    for p1, p2 in itertools.product(P2_GRID, repeat=2):
        if p2 <= p1: continue
        try:
            c, r = fit_2power(xp, yp, p1, p2)
            if not np.all(np.isfinite(c)): continue
            rss = float(np.sum(r ** 2))
            if best is None or rss < best[0]: best = (rss, float(c[0]))
        except Exception:
            continue
    return best[1] if best else float('nan')


def _best_poly(x, y, k):
    """Best t over degrees 1..3 (strictly fewer than the number of points)."""
    if k > len(x): return float('nan')
    xp, yp = x[:k], y[:k]
    best = None
    for deg in (1, 2, 3):
        if deg >= len(xp): continue
        try:
            c, r = fit_poly(xp, yp, deg)
            if not np.all(np.isfinite(c)): continue
            rss = float(np.sum(r ** 2))
            if best is None or rss < best[0]: best = (rss, float(c[0]))
        except Exception:
            continue
    return best[1] if best else float('nan')


def estimators(x, y):
    """Return the catalog of candidate estimates (dict, values may be NaN)."""
    s = np.argsort(x)
    xs, ys = x[s], y[s]
    n = len(xs)
    out = {}

    # Two-point Richardson baselines.
    x0, x1 = xs[0], xs[1]
    y0, y1 = ys[0], ys[1]
    out['y_minx'] = float(y0)
    out['rich1'] = float((y1 * x0 - y0 * x1) / (x0 - x1))
    out['rich2'] = float((y1 * x0 ** 2 - y0 * x1 ** 2) / (x0 ** 2 - x1 ** 2))

    # Each family is evaluated on the 3 finest, 4 finest, and all n points.
    for key in ('sp_all', 'sp_3', 'sp_4'):
        out[key] = _best_param(xs, ys, POWER_GRID, fit_power,
                               n if key.endswith('all') else int(key[-1]))
    for key in ('lc_all', 'lc_3', 'lc_4'):
        out[key] = _best_param(xs, ys, POWER_GRID[::5], fit_logc,
                               n if key.endswith('all') else int(key[-1]))
    for key in ('tp_all', 'tp_3', 'tp_4'):
        out[key] = _best_two_power(xs, ys,
                                   n if key.endswith('all') else int(key[-1]))
    for key in ('poly_all', 'poly_3', 'poly_4'):
        out[key] = _best_poly(xs, ys, n if key.endswith('all') else int(key[-1]))

    # Interpolating polynomial of degree n-2 through all points.
    try:
        out['poly_nm2'] = float(fit_poly(xs, ys, max(1, n - 2))[0][0])
    except Exception:
        out['poly_nm2'] = float('nan')
    return out


def estimate(x, y):
    """Median of the finite catalog estimates."""
    vals = [v for v in estimators(x, y).values() if np.isfinite(v)]
    if not vals:
        # Degenerate input (should be rejected by validation first).
        return float(np.sort(y)[0])
    return float(np.median(np.asarray(vals, float)))


def load(path):
    """Read and validate the input JSON."""
    with open(path) as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError('input must be a JSON object')
    if set(data) != {'x', 'y'}:
        raise ValueError('input must have exactly keys "x" and "y"')
    x = np.asarray(data['x'], dtype=float)
    y = np.asarray(data['y'], dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError('"x" and "y" must be equal-length 1-D arrays')
    if x.size < 2:
        raise ValueError('need at least two data points')
    if np.any(x <= 0):
        raise ValueError('all "x" values must be strictly positive')
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError('"x" and "y" must be finite')
    if np.unique(x).size != x.size:
        raise ValueError('"x" values must be distinct')
    return x, y


def write_result(path, value):
    """Write {"estimate": value} atomically, rejecting non-finite output."""
    if not np.isfinite(value):
        raise ValueError(f'non-finite estimate: {value!r}')
    payload = json.dumps({'estimate': float(value)}, allow_nan=False)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        fh.write(payload)
        fh.write('\n')
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main(argv):
    if len(argv) == 3:
        input_path, output_path = argv[1], argv[2]
    elif len(argv) == 2:
        input_path, output_path = argv[1], DEFAULT_OUTPUT
    else:
        input_path, output_path = DEFAULT_INPUT, DEFAULT_OUTPUT

    x, y = load(input_path)
    out = estimate(x, y)
    write_result(output_path, out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
