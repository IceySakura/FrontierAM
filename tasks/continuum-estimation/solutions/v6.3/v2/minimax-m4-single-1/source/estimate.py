#!/usr/bin/env python3
"""Continuum estimation from positive discretization levels.

Model:  y(x) = L + sum_k c_k * x^{p_k} (log x)^{m_k},  x -> 0.

Strategy
--------
The observations come from a deterministic calculation, so they carry no noise
beyond floating point round-off.  A model with fewer parameters than data
points can therefore be *tested*: if it is the true structure its residual is at
round-off level.  The estimator

  1. searches a library of low-parameter structured models (one degree of
     freedom left over) and accepts one whose residual is at round-off level
     -- in that case L is exact to nearly machine precision;
  2. otherwise fits a two-term generalized Richardson model with unknown
     exponents by variable projection (all parameters solved exactly, global
     search over the exponents), which is the work horse;
  3. for four points the two-term model is under-determined, so the exact
     solutions of the structured one-parameter families are combined by a
     median, with a one-term fallback when no physically valid solution exists.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares


# --------------------------------------------------------------------------
# linear algebra helpers
# --------------------------------------------------------------------------
def _lstsq(A, y):
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c


def _resid(A, y):
    c = _lstsq(A, y)
    return y - A @ c, c


def _solve_varpro(x, y, mk, th):
    """Fit y = L + sum c_j phi_j(x, th); return (max|res|, L, coefs)."""
    A = np.column_stack([np.ones_like(x), mk(x, th)])
    r, c = _resid(A, y)
    return float(np.max(np.abs(r))), float(c[0]), c


def _refine(x, y, mk, th0, max_nfev=200):
    def fun(th):
        A = np.column_stack([np.ones_like(x), mk(x, th)])
        r, _ = _resid(A, y)
        return r
    try:
        r = least_squares(fun, np.asarray(th0, float), method="lm", max_nfev=max_nfev)
        return r.x
    except Exception:
        return np.asarray(th0, float)


# --------------------------------------------------------------------------
# one-parameter families (used with one degree of freedom left)
# --------------------------------------------------------------------------
def _mk_off(d):
    return lambda x, th: np.column_stack([x ** th[0], x ** (th[0] + d)])


def _mk_rat(r):
    return lambda x, th: np.column_stack([x ** th[0], x ** (r * th[0])])


def _mk_log():
    return lambda x, th: np.column_stack([x ** th[0], x ** th[0] * np.log(x)])


def _mk_log2():
    return lambda x, th: np.column_stack([x ** th[0], x ** th[0] * np.log(x) ** 2])


def _mk_logoff(d):
    return lambda x, th: np.column_stack([x ** th[0] * np.log(x), x ** (th[0] + d)])


def _mk_offlog(d):
    return lambda x, th: np.column_stack([x ** th[0], x ** (th[0] + d) * np.log(x)])


def _mk_one():
    return lambda x, th: (x ** th[0]).reshape(-1, 1)


def _mk_onediff(d):
    return lambda x, th: (x ** th[0] - x ** (th[0] + d)).reshape(-1, 1)


def _scan1(x, y, mk, plo=0.02, phi=12.0, step=0.01):
    """Scan a single exponent; return the best (res, th) after refinement."""
    ps = np.arange(plo, phi, step)
    lx = np.log(x)
    best = []
    prev = None
    vals = np.empty(len(ps))
    for i, p in enumerate(ps):
        A = np.column_stack([np.ones_like(x), mk(x, np.array([p]))])
        r, _ = _resid(A, y)
        vals[i] = float(np.max(np.abs(r)))
    # local minima
    idx = [i for i in range(len(ps)) if (i == 0 or vals[i] <= vals[i - 1]) and
           (i == len(ps) - 1 or vals[i] <= vals[i + 1])]
    idx.sort(key=lambda i: vals[i])
    for i in idx[:6]:
        th = _refine(x, y, mk, [ps[i]], max_nfev=120)
        res, L, c = _solve_varpro(x, y, mk, th)
        best.append((res, L, float(th[0]), c))
    best.sort(key=lambda z: z[0])
    return best


def _library_1dof(x, y, n):
    """Structured models with one degree of freedom.  Returns (res, L, tag)."""
    cands = []
    if n >= 5:
        for d in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
            cands.append(("off%g" % d, _mk_off(d)))
        for r in (1.5, 2.0, 2.5, 3.0, 4.0):
            cands.append(("rat%g" % r, _mk_rat(r)))
        cands.append(("log", _mk_log()))
        cands.append(("log2", _mk_log2()))
        for d in (1.0, 2.0):
            cands.append(("logoff%g" % d, _mk_logoff(d)))
            cands.append(("offlog%g" % d, _mk_offlog(d)))
    else:  # n == 4 : models with three parameters
        cands.append(("one", _mk_one()))
        cands.append(("onediff1", _mk_onediff(1.0)))
        cands.append(("onediff2", _mk_onediff(2.0)))
        cands.append(("onelog", lambda x, th: (x ** th[0] * np.log(x)).reshape(-1, 1)))
    best = None
    for tag, mk in cands:
        for res, L, p, c in _scan1(x, y, mk):
            if best is None or res < best[0]:
                best = (res, L, tag)
    return best


# --------------------------------------------------------------------------
# two free exponents (generalized Richardson, exact fit when n == 5)
# --------------------------------------------------------------------------
def _two_free(x, y):
    n = len(x)
    lx = np.log(x)

    def mk(x_, th):
        return np.column_stack([x_ ** th[0], x_ ** th[1]])

    if n >= 5:
        # global scan over (p, q)
        ps = np.arange(0.05, 10.0, 0.05)
        sols = []
        for p in ps:
            xp = np.exp(lx * p)
            for q in ps:
                if q <= p + 0.04:
                    continue
                A = np.column_stack([np.ones(n), xp, np.exp(lx * q)])
                r, _ = _resid(A, y)
                sols.append((float(np.max(np.abs(r))), p, q))
        sols.sort()
        seen = []
        out = []
        for res, p, q in sols[:400]:
            if any(abs(p - s[0]) < 0.15 and abs(q - s[1]) < 0.15 for s in seen):
                continue
            seen.append((p, q))
            th = _refine(x, y, mk, [p, q], max_nfev=200)
            res2, L, c = _solve_varpro(x, y, mk, th)
            out.append((res2, L, th, c))
            if len(out) >= 12:
                break
        out.sort(key=lambda z: z[0])
        return out
    else:
        # under-determined: LM from a spread of starts
        out = []
        for p0 in (0.3, 0.6, 1.0, 1.5, 2.5, 4.0):
            for q0 in (1.5, 3.0, 5.0, 8.0):
                if q0 <= p0:
                    continue
                th = _refine(x, y, mk, [p0, q0], max_nfev=200)
                res2, L, c = _solve_varpro(x, y, mk, th)
                out.append((res2, L, th, c))
        out.sort(key=lambda z: z[0])
        return out


def _pick_two(out, scale):
    """Choose among near-exact two-term solutions."""
    if not out:
        return None
    floor = 1e-13 * scale
    exact = [o for o in out if o[0] <= floor]
    pool = exact if exact else out[:1]
    # prefer physically plausible: positive exponents, moderate coefficient ratio
    def score(o):
        res, L, th, c = o
        p, q = float(th[0]), float(th[1])
        if p > q:
            p, q = q, p
        pen = 0.0
        if p <= 0.02:
            pen += 10.0
        if q - p < 0.2:
            pen += 5.0
        ratio = abs(c[2]) / max(abs(c[1]), 1e-300)
        pen += 0.0 if ratio < 1e6 else 5.0
        return (pen, res)
    pool = sorted(pool, key=score)
    return pool[0]


# --------------------------------------------------------------------------
# four-point structured ensemble
# --------------------------------------------------------------------------
def _ensemble4(x, y):
    vals = []
    tol = 1e-10 * max(1.0, float(np.max(np.abs(y))))
    for d in (1.0, 1.5, 2.0, 2.5, 3.0):
        for res, L, p, c in _scan1(x, y, _mk_off(d), step=0.01):
            if 0.3 <= p < 9.0 and res <= tol:
                vals.append(L)
            break
    for r in (2.0, 3.0, 4.0):
        for res, L, p, c in _scan1(x, y, _mk_rat(r), step=0.01):
            if 0.3 <= p < 9.0 and res <= tol:
                vals.append(L)
            break
    return vals


# --------------------------------------------------------------------------
# main estimator
# --------------------------------------------------------------------------
def estimate(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x)
    x = x[o]
    y = y[o]
    n = len(x)
    if n == 0:
        return 0.0
    if n == 1:
        return float(y[0])
    if n == 2:
        # first order Richardson
        return float((x[1] * y[0] - x[0] * y[1]) / (x[1] - x[0]))
    scale = max(1.0, float(np.max(np.abs(y))))
    tol = 1e-14 * scale

    # 1) structured low-parameter model with a degree of freedom
    try:
        b = _library_1dof(x, y, n)
        if b is not None and b[0] <= tol:
            return float(b[1])
    except Exception:
        pass

    # 2) two free exponents
    try:
        out = _two_free(x, y)
        pick = _pick_two(out, scale)
        if n >= 5:
            if pick is not None:
                return float(pick[1])
        else:
            vals = _ensemble4(x, y)
            if len(vals) >= 2:
                return float(np.median(np.asarray(vals, float)))
            # no valid structured solution: one-term model (has a degree of
            # freedom, so it is far better conditioned than an exact two-term fit)
            L1 = None
            for res, L, p, c in _scan1(x, y, _mk_one(), step=0.01):
                L1 = L
                break
            if L1 is not None:
                return float(L1)
    except Exception:
        pass

    # 3) last resort: one-term model
    try:
        res1, L1, _ = _solve_varpro(x, y, _mk_one(), _refine(x, y, _mk_one(), [1.0]))
        return float(L1)
    except Exception:
        return float(y[0])


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json"
    outp = sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json"
    z = None
    y = None
    try:
        with open(inp, "r") as f:
            d = json.load(f)
        x = [float(v) for v in d["x"]]
        y = [float(v) for v in d["y"]]
        z = estimate(x, y)
    except Exception:
        z = None
    if z is None or not math.isfinite(z):
        try:
            z = float(y[int(np.argmin(x))])
        except Exception:
            z = 0.0
    try:
        os.makedirs(os.path.dirname(os.path.abspath(outp)), exist_ok=True)
    except Exception:
        pass
    with open(outp, "w") as f:
        json.dump({"estimate": float(z)}, f, allow_nan=False)


if __name__ == "__main__":
    main()
