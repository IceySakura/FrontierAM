#!/usr/bin/env python3
"""Continuum-limit estimation from a handful of positive discretization levels.

The estimator combines Bayesian model averaging over asymptotic error expansions
(powers of x, possibly multiplied by logarithms) with a couple of classical
extrapolation formulas.  All arithmetic is affine-invariant in y and
scale-invariant in x.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# input / output
# ---------------------------------------------------------------------------

def read_input(path):
    with open(path, 'r') as f:
        data = json.load(f)
    x = np.asarray(data['x'], dtype=float)
    y = np.asarray(data['y'], dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 3:
        raise ValueError('bad arrays')
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError('non-finite input')
    if np.any(x <= 0) or len(np.unique(x)) != len(x):
        raise ValueError('bad levels')
    order = np.argsort(x)
    return x[order], y[order]


def write_output(path, z):
    z = float(z)
    if not math.isfinite(z):
        raise ValueError('non-finite estimate')
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(p) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'estimate': z}, f, allow_nan=False)
    os.replace(tmp, p)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def local_order(x, y):
    """Effective leading exponent from three-point Aitken relations."""
    n = len(x)
    vals = []
    triples = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, n - 1), (0, 2, n - 1)]
    ps = np.linspace(0.03, 14.0, 500)
    for i, j, k in triples:
        if k >= n or j >= n:
            continue
        x0, x1, x2 = x[i], x[j], x[k]
        y0, y1, y2 = y[i], y[j], y[k]
        den = y1 - y0
        if den == 0 or y2 - y1 == 0:
            continue
        r = (y2 - y1) / den
        if r <= 0:
            continue
        def f(p):
            try:
                return (x2 ** p - x1 ** p) / (x1 ** p - x0 ** p) - r
            except Exception:
                return np.nan
        with np.errstate(all='ignore'):
            v = np.array([f(p) for p in ps])
        for a in range(len(ps) - 1):
            if np.isfinite(v[a]) and np.isfinite(v[a + 1]) and v[a] * v[a + 1] < 0:
                try:
                    root = brentq(f, ps[a], ps[a + 1])
                    if 0.03 < root < 14:
                        vals.append(root)
                except Exception:
                    pass
                break
    if not vals:
        return 1.0
    return float(np.median(vals))


def aitken(x, y):
    """Two/three point extrapolation with the fitted effective order."""
    p = local_order(x, y)
    x0, x1 = x[0], x[1]
    y0, y1 = y[0], y[1]
    d = (x1 / x0) ** p - 1.0
    if d <= 0 or not math.isfinite(d):
        return y0
    return float(y0 + (y0 - y1) / d)


# ---------------------------------------------------------------------------
# model dictionary and Bayesian averaging
# ---------------------------------------------------------------------------

LOGKINDS = ('none', 'lead_add', 'lead_rep', 'all', 'conf', 'mid')
DGRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
DPRIOR = (0.5, 1.0, 0.6, 1.0, 0.7, 0.8, 0.3)


def terms_for(K, p0, d, lk):
    base = [(p0 + k * d, 0) for k in range(K)]
    if lk == 'none':
        return base
    if lk == 'lead_add':
        return [(p0, 1)] + base
    if lk == 'lead_rep':
        return [(p0, 1)] + base[1:]
    if lk == 'all':
        return [(p, 1) for p, _ in base]
    if lk == 'conf':
        return [(p0, 0), (p0, 1)] + base[1:]
    if lk == 'mid':
        return base[:1] + [(p0, 1)] + base[1:]
    return base


def model_table(x, y, pstep=0.075):
    """Precompute all candidate fits (affine-normalized)."""
    xs = x / np.max(x)
    yr = float(np.ptp(y))
    if not math.isfinite(yr) or yr == 0:
        yr = max(1.0, float(np.max(np.abs(y))))
    ys = (y - y[0]) / yr
    n = len(x)
    L = np.log(xs)
    Lmax = abs(np.log(np.max(xs)))
    Lpow = np.column_stack([L ** q for q in range(3)]) if len(x) else None
    pgrid = np.arange(0.25, 8.0 + 1e-9, pstep)
    # precompute x^p for all p
    powers = {float(p): xs ** p for p in pgrid}
    rows = []
    for K in (n - 2, n - 1):
        if K < 1 or K >= n:
            continue
        for p0 in pgrid:
            for d in DGRID:
                for lk in LOGKINDS:
                    terms = terms_for(K, p0, d, lk)
                    try:
                        cols = [np.ones(n)]
                        for p, q in terms:
                            if q == 0:
                                base = powers.get(float(p))
                                if base is None:
                                    base = xs ** p
                                cols.append(base)
                            elif q == 1:
                                base = powers.get(float(p))
                                if base is None:
                                    base = xs ** p
                                cols.append(base * L)
                            else:
                                base = powers.get(float(p))
                                if base is None:
                                    base = xs ** p
                                cols.append(base * L * L)
                        A = np.column_stack(cols)
                        if A.shape[0] < A.shape[1]:
                            continue
                        cond = np.linalg.cond(A)
                        if not math.isfinite(cond) or cond > 1e13:
                            continue
                        sol, *_ = np.linalg.lstsq(A, ys, rcond=None)
                        t0 = sol[0]
                        res = float(np.linalg.norm(A @ sol - ys))
                        cont = np.abs(sol[1:]) * np.array(
                            [np.exp(p * np.log(np.max(xs))) * (max(1.0, Lmax) ** q) for p, q in terms])
                        cmax = float(np.max(cont)) if len(cont) else 0.0
                        if not math.isfinite(t0) or not math.isfinite(res):
                            continue
                        rows.append((K, float(p0), float(d), lk, float(t0), res, float(cond), cmax))
                    except Exception:
                        continue
    return rows, float(y[0]), yr, pgrid


def aggregate(rows, y0, yr, pgrid, cfg):
    if not rows:
        return None
    K = np.array([r[0] for r in rows])
    p0 = np.array([r[1] for r in rows])
    d = np.array([r[2] for r in rows])
    lk = np.array([r[3] for r in rows])
    t0 = np.array([r[4] for r in rows])
    res = np.array([r[5] for r in rows])
    cond = np.array([r[6] for r in rows])
    cmax = np.array([r[7] for r in rows])

    pl = cfg['pl']
    delta = cfg['delta']
    sigma = cfg['sigma']
    wp = np.exp(-0.5 * ((p0 - (pl + delta)) / sigma) ** 2)
    wp = wp + cfg.get('background', 0.02) * np.exp(-0.5 * ((p0 - 2.0) / 3.0) ** 2)
    wd = np.array([cfg['dprior'][DGRID.index(v)] if v in DGRID else 0.5 for v in d])
    wl = np.array([cfg['lprior'].get(v, 0.3) for v in lk])
    wk = np.array([cfg['kprior'].get(int(v), 1.0) for v in K])
    w = wp * wd * wl * wk
    w *= np.exp(-cfg['alpha'] * np.maximum(0.0, np.log10(np.maximum(cond, 1.0)) - 6.0))
    w *= np.exp(-cfg['beta'] * res ** 2 * 100.0)
    w *= np.exp(-cfg['gamma'] * np.maximum(0.0, np.log10(np.maximum(cmax, 1e-8)) - 1.5))

    est = y0 + yr * t0
    if cfg['agg'] == 'wmean':
        return float(np.sum(w * est) / np.sum(w))
    if cfg['agg'] == 'trimmed':
        order = np.argsort(est)
        e, ww = est[order], w[order]
        cw = np.cumsum(ww)
        lo = np.searchsorted(cw, 0.05 * cw[-1])
        hi = np.searchsorted(cw, 0.95 * cw[-1])
        return float(np.sum(ww[lo:hi + 1] * e[lo:hi + 1]) / np.sum(ww[lo:hi + 1]))
    order = np.argsort(est)
    e, ww = est[order], w[order]
    cw = np.cumsum(ww)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(e[min(idx, len(e) - 1)])


def make_cfg(pl, delta, sigma, **kw):
    cfg = dict(pl=pl, delta=delta, sigma=sigma, background=0.02,
               dprior=list(DPRIOR),
               lprior={'none': 1.0, 'lead_add': 0.5, 'lead_rep': 0.5,
                       'all': 0.25, 'conf': 0.5, 'mid': 0.4},
               kprior={}, alpha=1.5, beta=0.5, gamma=1.0, agg='wmedian')
    cfg.update(kw)
    return cfg


def confluent_log_fit(x, y):
    """Fit y = t + x^p (a + b log x): a continuous-exponent confluent model.

    Returns (p, residual, estimate) for the best minimum of the residual.
    Such a model often captures the effective leading exponent much better
    than a three-point Aitken order when logarithms are present.
    """
    from scipy.optimize import minimize_scalar
    n = len(x)
    xs = x / np.max(x)
    L = np.log(xs)
    yr = float(np.ptp(y))
    if not math.isfinite(yr) or yr == 0:
        yr = max(1.0, float(np.max(np.abs(y))))
    y0 = float(y[0])
    ys = (y - y0) / yr
    one = np.ones(n)

    def residual(p, want_t=False):
        xp = xs ** p
        A = np.column_stack((one, xp, xp * L))
        c = np.linalg.cond(A)
        if not math.isfinite(c) or c > 1e12:
            return (1e3, 0.0) if want_t else 1e3
        sol, *_ = np.linalg.lstsq(A, ys, rcond=None)
        r = float(np.linalg.norm(A @ sol - ys))
        return (r, float(sol[0])) if want_t else r

    ps = np.linspace(0.08, 10.0, 400)
    with np.errstate(all='ignore'):
        vals = np.array([residual(p) for p in ps])
    cands = []
    for i in range(1, len(ps) - 1):
        if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]:
            try:
                r = minimize_scalar(lambda p: residual(p),
                                    bounds=(ps[i - 1], ps[i + 1]),
                                    method='bounded', options={'xatol': 1e-10})
                rr, t0 = residual(r.x, True)
                cands.append((float(rr), float(r.x), float(y0 + yr * t0)))
            except Exception:
                pass
    if not cands:
        p = float(ps[int(np.argmin(vals))])
        rr, t0 = residual(p, True)
        cands = [(float(rr), p, float(y0 + yr * t0))]
    cands.sort()
    return cands[0]


def estimate(x, y):
    xs = x / np.max(x)
    yr = float(np.ptp(y))
    if not math.isfinite(yr) or yr == 0:
        yr = max(1.0, float(np.max(np.abs(y))))
    ys = (y - y[0]) / yr
    pl = local_order(xs, ys)
    rows, y0, yr2, pgrid = model_table(x, y)
    if not rows:
        return aitken(x, y)

    # Continuous confluent-log exponent (used both as an estimate and as a
    # prior centre for the ladder models).
    try:
        res_l, p_log, z_l = confluent_log_fit(x, y)
    except Exception:
        p_log, z_l = pl, aitken(x, y)
    if not (math.isfinite(p_log) and 0.3 < p_log < 10.0 and abs(p_log - pl) < 2.5):
        p_log = pl
    if not math.isfinite(z_l):
        z_l = aitken(x, y)

    specs = [
        ('A', pl, 0.0, 0.20),
        ('B', pl, -0.25, 0.60),
        ('C', 0.5 * (pl + p_log), -0.25, 0.40),
        ('D', p_log, -0.25, 0.15),
    ]
    z = {}
    for key, center, delta, sigma in specs:
        v = aggregate(rows, y0, yr2, pgrid, make_cfg(center, delta, sigma))
        if v is not None and math.isfinite(v):
            z[key] = v
    z['L'] = z_l
    if 'A' not in z:
        return aitken(x, y)

    if len(x) >= 5:
        keys = ('A', 'C', 'D', 'L')
    else:
        keys = ('A', 'B', 'L')
    vals = np.array([z[k] for k in keys if k in z], dtype=float)
    # keep within a generous but finite band around the data
    span = max(float(np.ptp(y)), abs(float(y[0])), 1.0)
    lo, hi = float(np.min(y) - 20 * span), float(np.max(y) + 20 * span)
    vals = np.clip(vals, lo, hi)
    return float(np.median(vals))


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else '/workspace/inputs/input.json'
    out = sys.argv[2] if len(sys.argv) > 2 else '/workspace/result/output.json'
    try:
        x, y = read_input(inp)
        z = estimate(x, y)
    except Exception:
        try:
            x, y = read_input(inp)
            z = float(y[np.argmin(x)])
        except Exception:
            z = 0.0
    if not math.isfinite(z):
        z = 0.0
    write_output(out, z)


if __name__ == '__main__':
    main()
