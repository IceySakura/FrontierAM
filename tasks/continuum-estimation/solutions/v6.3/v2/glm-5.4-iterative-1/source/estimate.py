#!/usr/bin/env python3
"""Continuum estimation from positive discretization levels (x -> 0).

    y(x) = t + sum_k c_k x^{p_k} (log x)^{l_k}

Variable projection over a library of nested power-law ladders (free or classical fixed base
exponent, optional log factors) plus polynomial extrapolation through the finest levels.  Each
fit receives an error budget made of (i) the amplified floating point rounding of the data and
(ii) a truncation estimate from the next rung of its own ladder.  The estimate is a robust
centre of the low-risk fits, blended with the value at the finest level (a provably safe
fallback for monotone convergent data).
"""
import json
import math
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

U = 1.1e-16
GR = 0.6180339887498949

# ---- tunables
CFG = dict(
    ngrid=100,          # base-exponent scan resolution
    include_exact=True, # allow k = n-1 rungs (no residual dof)
    amp_max=2e3,
    noise_max=5e-13,
    sel_factor=4.0,     # fits within sel_factor*minrisk of the best estimate are pooled
    tol_abs=1e-15,
    trunc_w=1.0,
)


def design(xr, exps, logs):
    n = len(xr)
    cols = [np.ones(n)]
    for p, l in zip(exps, logs):
        c = xr ** p
        if l:
            c = c * np.log(xr) ** l
        cols.append(c)
    return np.column_stack(cols)


def solve(A, yw):
    s = np.sqrt(np.sum(A * A, axis=0))
    s[s <= 0] = 1.0
    B = A / s
    PB = np.linalg.pinv(B, rcond=1e-15)
    c = (PB @ yw) / s
    r = A @ c - yw
    return c, r, PB[0] / s[0]


def golden(f, lo, hi, iters=40):
    m1, m2 = hi - GR * (hi - lo), lo + GR * (hi - lo)
    f1, f2 = f(m1), f(m2)
    for _ in range(iters):
        if f1 < f2:
            hi, m2, f2 = m2, m1, f1
            m1 = hi - GR * (hi - lo)
            f1 = f(m1)
        else:
            lo, m1, f1 = m1, m2, f2
            m2 = lo + GR * (hi - lo)
            f2 = f(m2)
        if hi - lo < 1e-11:
            break
    return 0.5 * (lo + hi)


class Fit:
    __slots__ = ("fam", "k", "t", "rms", "dof", "amp", "noise", "trunc", "risk", "res")

    def __init__(self, fam, k, t, rms, dof, amp, noise, res):
        self.fam, self.k, self.t, self.rms = fam, k, t, rms
        self.dof, self.amp, self.noise, self.res = dof, amp, noise, res
        self.trunc = 0.0
        self.risk = 0.0


def fit_at(xr, yr, w, yw, exps, logs, fam, k, nfree=0):
    A = design(xr, exps, logs) * w[:, None]
    c, r, g = solve(A, yw)
    gy = g * w
    amp = float(np.sum(np.abs(gy)))
    noise = U * float(np.sum(np.abs(gy * yr)))
    res = float(r @ r)
    return Fit(fam, k, float(c[0]), math.sqrt(res / len(xr)), len(xr) - len(exps) - 1 - nfree,
               amp, noise, res)


def scan_base(xr, yr, w, yw, offs, logs, fam, k, pmin=0.02, pmax=16.0, ngrid=100):
    """Free base exponent: coarse scan, refine every local minimum, keep the best."""
    def rss(p):
        A = design(xr, [p + o for o in offs], logs) * w[:, None]
        c, r, g = solve(A, yw)
        return float(r @ r)

    ps = np.linspace(pmin, pmax, ngrid)
    vals = np.array([rss(p) for p in ps])
    cands = []
    for i in range(len(ps)):
        left = vals[i - 1] if i > 0 else np.inf
        right = vals[i + 1] if i + 1 < len(ps) else np.inf
        if vals[i] <= left and vals[i] <= right:
            lo, hi = ps[max(i - 1, 0)], ps[min(i + 1, len(ps) - 1)]
            p = golden(rss, lo, hi, iters=60)
            v = rss(p)
            if vals[i] < v:
                p, v = float(ps[i]), float(vals[i])
            cands.append((v, p))
    if not cands:
        i = int(np.argmin(vals))
        cands.append((float(vals[i]), float(ps[i])))
    cands.sort()
    p = cands[0][1]
    return fit_at(xr, yr, w, yw, [p + o for o in offs], logs, fam, k, nfree=1)


def scan_two(xr, yr, w, yw, fam, k, pmin=0.02, pmax=12.0, n1=24, n2=24):
    best = None
    for p in np.linspace(pmin, pmax, n1):
        for d in np.linspace(0.02, 6.0, n2):
            A = design(xr, [p, p + d], [0, 0]) * w[:, None]
            c, r, g = solve(A, yw)
            v = float(r @ r)
            if best is None or v < best[0]:
                best = (v, p, d)
    _, p0, d0 = best

    def rss2(z):
        A = design(xr, [z[0], z[0] + z[1]], [0, 0]) * w[:, None]
        c, r, g = solve(A, yw)
        return float(r @ r)

    for _ in range(2):
        p0 = golden(lambda q: rss2((q, d0)), max(pmin, p0 - 0.5), p0 + 0.5)
        d0 = golden(lambda q: rss2((p0, max(0.02, q))), max(0.02, d0 - 0.5), d0 + 0.5)
    return fit_at(xr, yr, w, yw, [p0, p0 + d0], [0, 0], fam, k, nfree=2)


def poly_extrap(xr, yr, w, k):
    xs = xr[:k]
    lam = np.ones(k)
    for i in range(k):
        for j in range(k):
            if i != j:
                lam[i] *= (0.0 - xs[j]) / (xs[i] - xs[j])
    t = float(np.sum(lam * yr[:k]))
    amp = float(np.sum(np.abs(lam)))
    noise = U * float(np.sum(np.abs(lam * yr[:k])))
    rss = 0.0
    for i in range(k, len(xr)):
        pr = 0.0
        for a in range(k):
            wa = 1.0
            for b in range(k):
                if a != b:
                    wa *= (xr[i] - xs[b]) / (xs[a] - xs[b])
            pr += wa * yr[a]
        rss += ((pr - yr[i]) * w[i]) ** 2
    return Fit("POLY", k, t, math.sqrt(rss / len(xr)) if rss > 0 else 0.0,
               len(xr) - k, amp, noise, rss)


def library(xr, yr, w, yw, cfg):
    n = len(xr)
    fits = []
    kcap = (n - 1) if cfg["include_exact"] else (n - 2)
    fams = [
        ("INT", (0.0, 1.0, 2.0, 3.0), (0, 0, 0, 0)),
        ("EVEN", (0.0, 2.0, 4.0, 6.0), (0, 0, 0, 0)),
        ("SKIP", (0.0, 3.0, 6.0, 9.0), (0, 0, 0, 0)),
        ("HALF", (0.0, 0.5, 1.0, 1.5), (0, 0, 0, 0)),
        ("LOGa", (0.0, 0.0, 1.0, 2.0), (1, 0, 0, 0)),
        ("LOGB", (0.0, 0.0, 1.0, 2.0), (0, 1, 0, 0)),
        ("LOGC", (0.0, 1.0, 2.0, 3.0), (0, 1, 0, 1)),
        ("LOGD", (0.0, 1.0, 1.0, 2.0), (1, 0, 1, 0)),
        ("INT2", (0.0, 1.0, 3.0, 4.0), (0, 0, 0, 0)),
    ]
    for fam, offs, logs in fams:
        for k in range(1, min(len(offs), kcap) + 1):
            fits.append(scan_base(xr, yr, w, yw, list(offs[:k]), list(logs[:k]), fam, k,
                                  ngrid=cfg["ngrid"]))
    if n >= 5:
        fits.append(scan_two(xr, yr, w, yw, "FREE2", 2))
    for p0 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
        for fam, offs in (("FINT", (0.0, 1.0, 2.0, 3.0)), ("FEVEN", (0.0, 2.0, 4.0, 6.0))):
            for k in range(1, min(len(offs), kcap) + 1):
                fits.append(fit_at(xr, yr, w, yw, [p0 + o for o in offs[:k]], [0] * k,
                                   f"{fam}{p0:g}", k))
        for k in (1, 2):
            if k <= kcap:
                fits.append(fit_at(xr, yr, w, yw, [p0, p0 + 1.0][:k], [1, 0][:k], f"FLOG{p0:g}", k))
    for k in range(2, n + (1 if cfg["include_exact"] else 0)):
        fits.append(poly_extrap(xr, yr, w, k))
    return fits


def estimate(x, y, debug=False, cfg=None):
    cfg = dict(CFG, **(cfg or {}))
    n = len(x)
    o = np.argsort(x)
    x, y = x[o], y[o]
    xmax = float(np.max(x))
    xr = x / xmax
    ys = float(np.max(np.abs(y)))
    if not (ys > 0.0) or not math.isfinite(ys):
        return float(y[0])
    yr = y / ys
    w = 1.0 / (U * (np.abs(yr) + 0.05))
    yw = yr * w

    fits = library(xr, yr, w, yw, cfg)

    by_fam = {}
    for f in fits:
        by_fam.setdefault(f.fam, []).append(f)
    for fam, fl in by_fam.items():
        fl.sort(key=lambda f: f.k)
        for i, f in enumerate(fl):
            if i + 1 < len(fl):
                f.trunc = abs(fl[i + 1].t - f.t)
            elif i >= 1:
                d1 = abs(f.t - fl[i - 1].t)
                d0 = abs(fl[i - 1].t - fl[i - 2].t) if i >= 2 else 0.0
                ratio = (d1 / d0) if d0 > 0 else 0.5
                f.trunc = d1 * min(max(ratio, 0.05), 0.9)
            else:
                f.trunc = abs(f.t - yr[0])
    for f in fits:
        f.risk = f.noise + cfg["trunc_w"] * f.trunc

    good = [f for f in fits if f.amp <= cfg["amp_max"] and f.noise <= cfg["noise_max"]]
    if not good:
        good = [f for f in fits if f.amp <= 1e5]
    if not good:
        return float(yr[0]) * ys
    good.sort(key=lambda f: f.risk)
    best = good[0]
    r_min = best.risk
    tol = max(cfg["sel_factor"] * r_min, 8.0 * best.noise, cfg["tol_abs"])
    close = [f for f in good if abs(f.t - best.t) <= tol]
    ts = np.array([f.t for f in close])
    ws = np.array([1.0 / max(f.risk, 1e-18) ** 2 for f in close])
    t_med = float(np.sum(ws * ts) / np.sum(ws))
    r_model = float(np.max(np.abs(ts - t_med))) + r_min

    y_fin = float(yr[0])
    r_fin = abs(float(yr[0]) - float(yr[1])) if n > 1 else 1.0
    r_fin = max(r_min * 0 + 4.0 * U, r_fin)
    d = np.diff(yr)
    if n > 2 and np.any(np.sign(d[1:]) * np.sign(d[:-1]) < 0):
        r_fin = max(r_fin, 0.25 * float(np.max(np.abs(yr - y_fin))))

    vm, vf = r_model ** 2, r_fin ** 2
    a = vf / (vm + vf)
    est = a * t_med + (1.0 - a) * y_fin

    span = 2.0 * float(np.max(np.abs(yr - y_fin))) + 1e-12
    if abs(est - y_fin) > span:
        est = y_fin + math.copysign(span, est - y_fin)

    if debug:
        print(f"  n={n} y_fin={y_fin!r} t_med={t_med!r} r_model={r_model:.2e} "
              f"r_fin={r_fin:.2e} a={a:.3f} est={est:.12f}", file=sys.stderr)
        for f in good[:14]:
            print(f"    {f.fam:9s} k={f.k} dof={f.dof} amp={f.amp:9.2e} noise={f.noise:.1e} "
                  f"trunc={f.trunc:.2e} risk={f.risk:.2e} t={f.t:.12f}", file=sys.stderr)
    return est * ys


def safe_estimate(x, y, cfg=None):
    try:
        z = float(estimate(x, y, cfg=cfg))
        if math.isfinite(z):
            return z
    except Exception:
        pass
    try:
        z = float(y[int(np.argmin(x))])
        if math.isfinite(z):
            return z
    except Exception:
        pass
    try:
        z = float(np.median(y))
        if math.isfinite(z):
            return z
    except Exception:
        pass
    return 0.0


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json"
    with open(in_path) as f:
        d = json.load(f)
    x = np.asarray(d["x"], dtype=float)
    y = np.asarray(d["y"], dtype=float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    est = float(estimate(x, y, debug=bool(os.environ.get("EST_DEBUG"))))
    if not math.isfinite(est):
        est = safe_estimate(x, y)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"estimate": est}, f)


main()
