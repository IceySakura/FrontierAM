#!/usr/bin/env python3
"""continuum-estimation v2 reference r3: four human extrapolation families (../SELECTION.md); CONFIG picks one.

  gre       GRE (Oates, Karvonen, Teckentrup, Strocchi & Niederer, Probabilistic Richardson extrapolation, JRSS-B 2024):
            y(x) = mu + x^r g(x), g a Gaussian process; the r2 implementation and its 48-point grid
  varpro    generalized Richardson extrapolation with unknown exponents (Sidi, Practical Extrapolation Methods, 2003),
            y = t + a1 x^p1 [+ a2 x^(p1 + delta)], fitted by variable projection (Golub & Pereyra 1973): the linear
            coefficients by least squares for each p1, p1 by a grid search refined with Brent's method
  rational  Bulirsch-Stoer rational extrapolation to h = 0 in h = x^gamma (Stoer & Bulirsch, Introduction to Numerical
            Analysis, 3.5), gamma 1, 2 or the order estimated from the three finest levels
  order     Richardson with the order estimated from the three finest levels, then two-level extrapolation
"""
import json
import math
import os
import sys

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

GRIDS = {
    'r': {'base': [.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3], 'fine': [0.25 * k for k in range(1, 17)]},
    's': {'all': [0, 1, 2, math.inf], 'no0': [1, 2, math.inf], 'smooth': [2, math.inf]},
    'ell': {'base': [.1, .2, .5, 1, 2, 5, 10, 15, 20, 100], 'log16': [float(v) for v in np.geomspace(0.05, 200, 16)]},
}
CONFIG = {'family': 'varpro', 'delta': 1, 'pmin': 0.2, 'points': 'all'}   # selected on the 136 public cases (../CALIBRATION.md)
if os.environ.get('R3_CONFIG'):
    CONFIG = json.loads(os.environ['R3_CONFIG'])


def kernel(D, s):
    if s == 0:
        return np.exp(-D)
    if s == 1:
        z = math.sqrt(3) * D
        return (1 + z) * np.exp(-z)
    if s == 2:
        z = math.sqrt(5) * D
        return (1 + z + z * z / 3) * np.exp(-z)
    return np.exp(-D * D)


def gre(x, y, config):
    x = np.asarray(x, float).reshape(-1, 1)
    y = np.asarray(y, float)
    xn = x / max(x)
    n = len(y)
    I = np.eye(n)
    models = []
    for r in GRIDS['r'][config['r']]:
        b = xn[:, 0] ** r
        A1 = 1 / b
        A2 = y * A1
        for s in GRIDS['s'][config['s']]:
            for ell in GRIDS['ell'][config['ell']]:
                D = np.abs(xn - xn.T) / ell
                K = kernel(D, s) + config['nugget'] * I
                sign, ld = np.linalg.slogdet(K)
                if sign <= 0:
                    continue
                try:
                    Ki = np.linalg.solve(K, I)
                except np.linalg.LinAlgError:
                    continue
                den = float(A1 @ Ki @ A1)
                cr = float(A1 @ Ki @ A2)
                if den <= 0:
                    continue
                A4 = cr / den
                A5 = max(np.finfo(float).eps, float((A2 @ Ki @ A2 - cr * cr / den) / n))
                nlql = n * math.log(A5) + 2 * float(np.log(b).sum()) + float(ld)
                models.append((nlql, A4, A5))
    if not models:
        raise RuntimeError('no GRE model')
    if config['select'] == 'ml':
        return float(min(models)[1])
    low = min(m[0] for m in models)
    weights = np.array([math.exp(-(m[0] - low) / 2) for m in models])
    return float(weights @ np.array([m[1] for m in models]) / weights.sum())


def sorted_levels(x, y, keep=None):
    order = np.argsort(x)
    x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]
    if keep:
        x, y = x[:keep], y[:keep]
    return x / x.max(), y


def varpro(x, y, config):
    xs, ys = sorted_levels(x, y, len(x) - 1 if config['points'] == 'finest' else None)
    delta = config.get('delta')

    def design(p):
        cols = [np.ones_like(xs), xs ** p] + ([xs ** (p + delta)] if delta else [])
        return np.stack(cols, axis=1)

    def residual(p):
        A = design(p)
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        return float(np.sum((A @ coef - ys) ** 2)), float(coef[0])

    grid = np.linspace(config['pmin'], 8.0, 157)
    values = [residual(p)[0] for p in grid]
    k = int(np.argmin(values))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    best = minimize_scalar(lambda p: residual(p)[0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-10})
    p = best.x if best.fun <= values[k] else grid[k]
    return residual(p)[1]


def estimated_order(xs, ys, low, high):
    """Order p with (y1 - y0) / (y2 - y1) = (x1^p - x0^p) / (x2^p - x1^p) on the three finest levels."""
    (x0, x1, x2), (y0, y1, y2) = xs[:3], ys[:3]
    if y2 == y1:
        return high
    target = (y1 - y0) / (y2 - y1)

    def f(p):
        return (x1 ** p - x0 ** p) / (x2 ** p - x1 ** p) - target

    grid = np.linspace(low, high, 400)
    vals = np.array([f(p) for p in grid])
    sign = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if not len(sign):
        return float(grid[int(np.argmin(np.abs(vals)))])
    a, b = grid[sign[0]], grid[sign[0] + 1]
    for _ in range(80):
        m = (a + b) / 2
        a, b = (m, b) if np.sign(f(m)) == np.sign(f(a)) else (a, m)
    return (a + b) / 2


def rational(x, y, config):
    xs, ys = sorted_levels(x, y, 4 if config['points'] == 'finest4' else None)
    gamma = config['gamma']
    if gamma == 'order':
        gamma = estimated_order(xs, ys, 0.2, 8.0)
    h = xs[::-1] ** gamma           # coarse to fine
    t = ys[::-1].copy()
    n = len(h)
    prev = np.zeros(n)              # T_{i,k-2}
    for k in range(1, n):
        new = t.copy()
        for i in range(k, n):
            diff = t[i] - t[i - 1]
            den_inner = t[i] - prev[i - 1] if k > 1 else t[i]
            ratio = h[i - k] / h[i]
            denom = ratio * (1 - diff / den_inner) - 1 if den_inner != 0 else ratio - 1
            new[i] = t[i] + diff / denom if denom != 0 else t[i]
        prev, t = t, new
    return float(t[-1])


def order_richardson(x, y, config):
    xs, ys = sorted_levels(x, y)
    p = estimated_order(xs, ys, *config['bounds'])
    x0, x1 = xs[0] ** p, xs[1] ** p
    return float(ys[0] + (ys[0] - ys[1]) * x0 / (x1 - x0))


FAMILIES = {'gre': gre, 'varpro': varpro, 'rational': rational, 'order': order_richardson}


def estimate(x, y, config=None):
    config = config or CONFIG
    return FAMILIES[config['family']](x, y, config)


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: reference.py INPUT OUTPUT')
    obj = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps({'estimate': estimate(obj['x'], obj['y'])}, allow_nan=False))


if __name__ == '__main__':
    main()
