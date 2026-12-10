#!/usr/bin/env python3
"""Continuum estimation from positive discretization levels.

The data are four or five levels (x_i, y_i) of a convergent calculation whose error
has a smooth asymptotic expansion of unknown order, with unknown correction terms
and possibly logarithmic factors:

    y(x) = t + sum_j a_j x^{p_j} (log x)^{m_j}

Method
------
1.  The three finest levels are fitted exactly with the one-term model
    t + a x^p.  Its exponent p_f is the local effective order of the error; it is
    the quantity closest to the true leading order, because the finest levels are
    the ones deepest inside the asymptotic regime, while the coarse levels are
    often outside it and bias every least-squares fit over the whole range.
2.  With p_f fixed, five correction structures of the form
    x^p, x^p log x, x^{p+1}, x^{p+2}, ... are solved for t with an SVD
    least-squares solve.  The logarithmic companions let the model adjust the
    effective exponent (x^{p+d} = x^p (1 + d log x + d^2/2 log^2 x + ...)) and
    absorb the curvature of the error trend.
3.  The limits are combined with the median of their corrections to the finest
    level, which makes the estimate robust against a single structure
    extrapolating wildly.

When the three finest levels admit no such exponent (a non-monotone error trend)
the estimate falls back to the median of three conservative extrapolations.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, least_squares

# correction structures: (exponent offset, log power) of every term after the constant
SPECS3 = [((0, 0), (0, 1), (2, 0)), ((0, 0), (0, 1), (1, 0)), ((0, 0), (1, 0), (1, 1)),
          ((0, 0), (1, 1), (2, 1)), ((0, 0), (0, 2), (2, 0))]
SPECS4 = [((0, 0), (0, 1), (1, 0), (2, 0)), ((0, 0), (0, 1), (2, 0), (2, 1)),
          ((0, 0), (0, 1), (2, 0), (3, 0)), ((0, 0), (0, 1), (2, 0), (3, 1)),
          ((0, 0), (0, 2), (1, 2), (2, 0))]
# plain power structures used when the exponent is snapped to an integer
AP1 = [(i, 0) for i in range(4)]
AP2 = [(2 * i, 0) for i in range(4)]
SNAP_TOL = 0.1


def fine_p(x, y):
    """Exponent of the one-term model through the three finest levels."""
    try:
        d1 = y[0] - y[1]
        d2 = y[1] - y[2]
        if d1 == 0 or d2 == 0 or d1 * d2 <= 0:
            return None
        f = lambda p: d1 / d2 - (x[0] ** p - x[1] ** p) / (x[1] ** p - x[2] ** p)
        lo, hi = 1e-3, 40.0
        if f(lo) * f(hi) > 0:
            return None
        p = float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
        return p if np.isfinite(p) else None
    except Exception:
        return None


def t_for(x, y, spec, p):
    """Limit t of the model  y = t + sum_j a_j x^{p+off_j} (log x)^{lp_j}."""
    lx = np.log(x)
    A = np.empty((len(x), len(spec) + 1))
    A[:, 0] = 1.0
    for j, (off, lp) in enumerate(spec):
        e = np.exp((p + off) * lx)
        A[:, j + 1] = e * (lx ** lp) if lp else e
    try:
        c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return float(c[0]) if np.all(np.isfinite(c)) else None


def pade_fixed(x, y, p, d):
    """Fit  y = t + c x^p / (1 - rho x^d)  with the exponent p held fixed."""
    xp = x ** p
    try:
        A = np.column_stack([np.ones(len(x)), xp])
        c0, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        start = [float(c0[0]), 0.0, float(c0[1])]
    except np.linalg.LinAlgError:
        start = [float(y[0]), 0.0, 1.0]

    def f(th):
        tt, rh, c_ = th
        return (tt + c_ * xp / (1.0 - rh * x ** d)) - y

    try:
        sol = least_squares(f, start, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=400)
        if np.all(np.isfinite(sol.x)):
            return float(sol.x[0])
    except Exception:
        pass
    return None


def scan_p(x, y, G=400, lo=0.4, hi=12.0):
    """Exponent minimising the residual of the one-term model on all levels."""
    P = np.linspace(lo, hi, G)
    lx = np.log(x)
    A = np.empty((G, len(x), 2))
    A[:, :, 0] = 1.0
    A[:, :, 1] = np.exp(P[:, None] * lx[None, :])
    s = np.sqrt((A * A).sum(axis=1))
    s[s < 1e-300] = 1.0
    As = A / s[:, None, :]
    Gm = np.einsum('gni,gnj->gij', As, As)
    b = np.einsum('gni,n->gi', As, y)
    try:
        c = np.linalg.solve(Gm + np.eye(2)[None] * 1e-14, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return None
    c = c / s
    r = np.einsum('gnm,gm->gn', A, c) - y[None, :]
    i = int(np.argmin(np.sqrt((r * r).sum(axis=1))))
    return float(P[i]), c[i]


def fallback(x, y):
    """Conservative estimate when no fine-scale exponent exists."""
    yfin = float(y[0])
    out = [yfin]
    try:
        res = scan_p(x, y)
        if res is not None:
            p, c = res
            out.append(float(c[0]))
            r = (x[1] / x[0]) ** p
            if abs(r - 1.0) > 1e-12:
                z = (r * y[0] - y[1]) / (r - 1.0)
                if np.isfinite(z):
                    out.append(float(z))
    except Exception:
        pass
    out = [z for z in out if np.isfinite(z)]
    return float(np.median(out)) if out else yfin


def estimate(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x)
    xs = x[o]
    ys = y[o]
    if len(xs) > 5:                      # the models are built for four or five levels
        xs = xs[:5]
        ys = ys[:5]
    yfin = float(ys[0])
    if len(xs) < 4:
        return fallback(xs, ys)
    p = fine_p(xs, ys)
    if p is None:
        return fallback(xs, ys)
    specs = SPECS3 if len(xs) == 4 else SPECS4
    k = len(xs) - 1
    D = []
    for spec in specs:
        z = t_for(xs, ys, spec, p)
        if z is not None and np.isfinite(z):
            D.append(z - yfin)
    # a fine-scale exponent very close to an integer indicates an integer-order
    # method: add the plain power structures at the rounded exponent
    r = round(p)
    if r >= 1 and abs(p - r) < SNAP_TOL:
        for ap in (AP1, AP2):
            z = t_for(xs, ys, ap[:k], float(r))
            if z is not None and np.isfinite(z):
                D.append(z - yfin)
        for d in (1.0, 2.0):
            z = pade_fixed(xs, ys, float(r), d)
            if z is not None and np.isfinite(z):
                D.append(z - yfin)
    if not D:
        return fallback(xs, ys)
    z = yfin + float(np.median(D))
    return z if np.isfinite(z) else yfin


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else '/workspace/inputs/input.json'
    outp = sys.argv[2] if len(sys.argv) > 2 else '/workspace/result/output.json'
    with open(inp) as fh:
        d = json.load(fh)
    x = np.array(d['x'], dtype=float)
    y = np.array(d['y'], dtype=float)
    if x.size == 0:
        z = 0.0
    elif x.size == 1:
        z = float(y[0])
    else:
        try:
            z = estimate(x, y)
        except Exception:
            z = float(np.min(y))
    if not math.isfinite(z):
        try:
            z = float(y[np.argmin(x)])
        except Exception:
            z = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    with open(outp, 'w') as fh:
        json.dump({'estimate': float(z)}, fh, allow_nan=False)


if __name__ == '__main__':
    main()
