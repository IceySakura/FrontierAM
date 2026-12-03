#!/usr/bin/env python3
"""Estimate lim_{x->0+} y(x) from a handful of (x, y) observations.

The observations are believed to satisfy an asymptotic expansion

    y(x) = t + sum_k c_k * x**p_k        (possibly with logarithmic factors)

so the limit t is the constant term of that expansion.  The program fits a
family of such expansions by variable projection (the exponents are the only
non-linear parameters) and picks the model that reproduces the observations.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

# --------------------------------------------------------------------------
# basis helpers: every model is  t + sum_j c_j * basis_j(x)
# --------------------------------------------------------------------------

def _cols_pw(x, v):
    return [x ** v[0]]

def _cols_pwl(x, v):
    e = x ** v[0]
    return [e, e * np.log(x)]

def _cols_pwp(x, v):
    return [x ** v[0], x ** v[1]]

def _cols_pwp1(x, v):
    return [x ** v[0], x ** (v[0] + 1.0)]

def _cols_pw2p(x, v):
    return [x ** v[0], x ** (2.0 * v[0])]

def _cols_pw3(x, v):
    return [x ** v[0], x ** v[1], x ** v[2]]

def _cols_pwlp(x, v):
    e1 = x ** v[0]
    e2 = x ** v[1]
    return [e1, e2, e1 * np.log(x)]

def _cols_pwpl(x, v):
    e1 = x ** v[0]
    e2 = x ** v[1]
    return [e1, e2, e2 * np.log(x)]

def _cols_pwl2(x, v):
    e = x ** v[0]
    l = np.log(x)
    return [e, e * l, e * l * l]

# name, number of free (non-linear) parameters, basis builder
MODELS = [
    ('pwp',   2, _cols_pwp),
    ('pwlp',  2, _cols_pwlp),
    ('pwpl',  2, _cols_pwpl),
    ('pw3',   2, _cols_pw3),
    ('pwl',   1, _cols_pwl),
    ('pwp1',  1, _cols_pwp1),
    ('pw2p',  1, _cols_pw2p),
    ('pwl2',  1, _cols_pwl2),
    ('pw',    1, _cols_pw),
]

PMIN, PMAX = 0.02, 8.0


def _resid(cols, y):
    """least-squares residual of [1, cols] against y; returns (rss, coef)."""
    A = np.column_stack([np.ones_like(y)] + list(cols))
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    except np.linalg.LinAlgError:
        return float('inf'), None
    r = A @ coef - y
    return float(r @ r), coef


def _grid_pwp(x, y, pmax=PMAX, dp=0.01):
    """Vectorised exhaustive scan over two exponents; returns candidate starts.

    For each pair (p1, p2) the linear coefficients (t, c1, c2) are obtained in
    closed form (Cramer) and the residual is evaluated directly, which keeps the
    scan numerically stable and free of singular-matrix failures.
    """
    n = len(x)
    lx = np.log(x)
    grid = np.arange(PMIN, pmax, dp)
    yy = float(y @ y)
    sy = float(y.sum())
    out = []
    for p1 in grid:
        u = np.exp(p1 * lx)
        su = float(u.sum()); suu = float(u @ u); suy = float(u @ y)
        v = np.exp(np.outer(grid, lx)).T                      # (n, m)
        sv = v.sum(axis=0)
        svv = (v * v).sum(axis=0)
        suv = v.T @ u
        svy = y @ v
        det = (n * (suu * svv - suv * suv)
               - su * (su * svv - suv * sv)
               + sv * (su * suv - suu * sv))
        scale = np.maximum(np.abs(n * suu * svv), 1e-300)
        good = (np.abs(det) > 1e-13 * scale) & np.isfinite(det)
        with np.errstate(divide='ignore', invalid='ignore'):
            c1 = ((sy * (suu * svv - suv * suv)
                   - su * (suy * svv - suv * svy)
                   + sv * (suy * suv - suu * svy)) / det)
            c2 = ((n * (suu * svy - suy * suv)
                   - su * (su * svy - suy * sv)
                   + sy * (su * suv - suu * sv)) / det)
            c0 = (sy - su * c1 - sv * c2) / n
            r = (c0[:, None] + c1[:, None] * u[None, :]
                 + c2[:, None] * v.T - y[None, :])
            rss = (r * r).sum(axis=1)
        rss = np.where(good & np.isfinite(rss), rss, np.inf)
        j = int(np.argmin(rss))
        out.append((float(rss[j]), float(p1), float(grid[j])))
    out.sort()
    return out


def _fit_1d(builder, x, y, nstart=8):
    grid = np.linspace(PMIN, PMAX, 260)
    vals = []
    for p in grid:
        try:
            r, _ = _resid(builder(x, np.array([p])), y)
        except Exception:
            r = float('inf')
        vals.append(r)
    vals = np.array(vals)
    order = np.argsort(vals)[:nstart]
    best = None
    for i in order:
        lo = grid[max(0, i - 1)]
        hi = grid[min(len(grid) - 1, i + 1)]
        try:
            r = minimize_scalar(lambda p: _resid(builder(x, np.array([p])), y)[0],
                                bounds=(lo, hi), method='bounded', options={'xatol': 1e-15})
        except Exception:
            continue
        if best is None or r.fun < best.fun:
            best = r
    v = np.array([best.x])
    rss, coef = _resid(builder(x, v), y)
    return v, rss, coef


def _fit_2d(builder, x, y, nstart=10):
    starts = []
    for name, ndim, b in MODELS:
        if b is builder:
            starts = [(p1, p2) for _, p1, p2 in _grid_pwp(x, y)[:nstart]]
            break
    if not starts:
        starts = [(1.0, 2.0), (2.0, 3.0), (0.5, 1.5), (3.0, 5.0), (1.0, 4.0),
                  (4.0, 6.0), (0.3, 0.8), (1.5, 2.5), (2.0, 4.0), (0.8, 1.2)]
    best = None
    for a, b in starts:
        try:
            r = minimize(lambda v: _resid(builder(x, v), y)[0], np.array([a, b]),
                         method='Nelder-Mead',
                         options={'xatol': 1e-13, 'fatol': 1e-30,
                                  'maxiter': 8000, 'maxfev': 8000})
        except Exception:
            continue
        if best is None or r.fun < best.fun:
            best = r
    v = np.asarray(best.x, float)
    rss, coef = _resid(builder(x, v), y)
    return v, rss, coef


def fit_models(x, y):
    out = []
    for name, ndim, builder in MODELS:
        try:
            if ndim == 1:
                v, rss, coef = _fit_1d(builder, x, y)
            else:
                v, rss, coef = _fit_2d(builder, x, y)
        except Exception:
            continue
        if coef is None or not np.isfinite(rss):
            continue
        k = 1 + (len(builder(x, v)) if ndim >= 1 else 0)
        out.append(dict(name=name, v=v, rss=rss, coef=coef, k=k, t=float(coef[0]),
                        rms=math.sqrt(max(rss, 0.0) / len(x))))
    return out


def estimate(x, y):
    """Return the estimated limit."""
    n = len(x)
    scale = max(float(np.abs(y - y.mean()).max()), 1e-300)
    fits = fit_models(x, y)
    if not fits:
        return float(y.min())

    # noise floor: anything below this is "an exact fit"
    floor = (1e-12 * scale) ** 2 * n

    # --- candidate models that are over-determined (fewer parameters than
    #     observations) give genuine evidence; pick the best of those.
    over = [m for m in fits if m['k'] <= n - 1]
    exact = [m for m in fits if m['rss'] <= floor]
    det = [m for m in fits if m['k'] == n]
    under = [m for m in fits if m['k'] > n]

    pool = []
    if over:
        pool = over
    elif exact:
        pool = exact
    elif det:
        pool = det
    else:
        pool = fits

    best = min(pool, key=lambda m: m['rss'])
    return best['t']


def main(argv):
    if len(argv) > 2:
        in_path, out_path = argv[1], argv[2]
    else:
        in_path = os.environ.get('INPUT', '/workspace/inputs/input.json')
        out_path = os.environ.get('OUTPUT', '/workspace/result/output.json')
    try:
        with open(in_path) as fh:
            data = json.load(fh)
        x = np.asarray(data['x'], dtype=float)
        y = np.asarray(data['y'], dtype=float)
        est = estimate(x, y)
        if not np.isfinite(est):
            est = float(np.median(y))
    except Exception:
        try:
            est = float(np.median(np.asarray(data['y'], dtype=float)))
        except Exception:
            est = 0.0
    d = os.path.dirname(out_path)
    if d:
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass
    with open(out_path, 'w') as fh:
        json.dump({'estimate': float(est)}, fh)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
