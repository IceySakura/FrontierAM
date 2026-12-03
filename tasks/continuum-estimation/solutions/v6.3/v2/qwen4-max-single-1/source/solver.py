"""Continuum limit estimation from four or five positive discretization levels.

The estimator selects among small asymptotic correction models.  Four-level
inputs use weighted two-term power/log models; five-level inputs additionally
use structured three-term models and a continuous two-exponent Richardson fit.
"""

import json
import math
import os
import sys

import numpy as np


def fit_full(x, y, cols):
    A = np.column_stack([np.ones(len(x))] + cols)
    c, _, _, sv = np.linalg.lstsq(A, y, rcond=None)
    r = A @ c - y
    rss = float(r @ r)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return float(c[0]), rss, cond, c[1:], A


def loo_fixed(A, y):
    n = len(y)
    worst = 0.0
    idx = np.arange(n)
    for i in range(n):
        mask = idx != i
        ci = np.linalg.lstsq(A[mask], y[mask], rcond=None)[0]
        worst = max(worst, abs(float(A[i] @ ci) - y[i]))
    return worst


def candidates(x, y):
    n = len(x)
    u = x / x[-1]
    L = -np.log(u)
    yscale = max(float(np.max(np.abs(y - np.mean(y)))), 1e-15)
    out = []

    if n == 4:
        # Emphasize the finest levels, where the asymptotic expansion is most
        # accurate, while keeping all four observations in the fit.
        w = (x[0] / x) ** 3
        bases = []
        for p in np.arange(0.25, 6.001, 0.25):
            up = u ** p
            bases.append((p, 0, up))
            bases.append((p, 1, up * L))
        for i in range(len(bases)):
            p, a, va = bases[i]
            for j in range(i + 1, len(bases)):
                q, b, vb = bases[j]
                A = np.column_stack([np.ones(n), va, vb])
                Aw = A * w[:, None]
                c = np.linalg.lstsq(Aw, y * w, rcond=None)[0]
                r = A @ c - y
                rss = float((r * w) @ (r * w))
                sv = np.linalg.svd(Aw, compute_uv=False)
                cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
                t = float(c[0])
                if cond < 1e8 and math.isfinite(t):
                    out.append(dict(t=t, rss=rss, loo=0.0, cond=cond,
                                    kind="pair", p=p, q=q, a=a, b=b))
        return out, yscale

    offsets = [
        (0, 0.5, 1), (0, 0.5, 1.5), (0, 0.5, 2), (0, 1, 1.5),
        (0, 1, 2), (0, 1, 3), (0, 1.5, 3), (0, 2, 4),
        (0, 0.25, 0.5), (0, 0.25, 1), (0, 0.75, 1.5), (0, 0.5, 2.5),
    ]
    for p0 in np.arange(0.25, 8.001, 0.25):
        for off in offsets:
            ps = [p0 + o for o in off]
            t, rss, cond, _, A = fit_full(x, y, [u ** p for p in ps])
            if cond < 1e8 and math.isfinite(t):
                out.append(dict(t=t, rss=rss, loo=loo_fixed(A, y), cond=cond,
                                kind="pow3", ps=ps))
        cols = [u ** p0, u ** p0 * L, u ** p0 * L ** 2]
        t, rss, cond, _, A = fit_full(x, y, cols)
        if cond < 1e8 and math.isfinite(t):
            out.append(dict(t=t, rss=rss, loo=loo_fixed(A, y), cond=cond,
                            kind="log3", p=p0))

    # Continuous two-exponent generalized Richardson fit.  It is accepted only
    # when it is essentially interpolatory and its coefficients are not huge.
    try:
        from scipy.optimize import least_squares

        def resid(par):
            p, d = par
            q = p + d
            A = np.column_stack([np.ones(n), u ** p, u ** q])
            c = np.linalg.lstsq(A, y, rcond=None)[0]
            return A @ c - y

        best = None
        rng = np.random.default_rng(12345)
        starts = [(p, d) for p in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
                  for d in (0.5, 1.0, 2.0)]
        starts += [(0.1 + 7.9 * rng.random(), 0.05 + 6.0 * rng.random())
                   for _ in range(24)]
        for p0, d0 in starts:
            try:
                r = least_squares(resid, [p0, d0], bounds=([0.1, 0.05], [8.0, 8.0]),
                                  xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=180)
            except Exception:
                continue
            val = float(r.fun @ r.fun)
            if best is None or val < float(best.fun @ best.fun):
                best = r
        if best is not None:
            p, d = best.x
            q = p + d
            t, rss, cond, c, A = fit_full(x, y, [u ** p, u ** q])
            coef_scale = float(np.max(np.abs(c))) / yscale
            if (cond < 1e5 and math.isfinite(t)
                    and rss <= (1e-4 * yscale) ** 2 and coef_scale < 50.0):
                out.append(dict(t=t, rss=rss, loo=loo_fixed(A, y), cond=cond,
                                kind="pow2", p=p, q=q))
    except Exception:
        pass

    return out, yscale


def fallback(x, y):
    if len(x) == 1:
        return float(y[0])
    u = x / x[-1]
    best = None
    for p in (1.0, 2.0, 0.5, 3.0, 4.0, 1.5):
        t, rss, cond, _, _ = fit_full(x, y, [u ** p])
        if math.isfinite(t) and (best is None or rss < best[0]):
            best = (rss, t)
    return float(best[1]) if best else float(y[0])


def estimate(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 3:
        return fallback(x, y)

    cands, _ = candidates(x, y)
    if not cands:
        return fallback(x, y)
    pool = [z for z in cands if z["cond"] < 1e5]
    if not pool:
        pool = cands

    if len(x) == 4:
        best = min(pool, key=lambda z: z["rss"] * max(1.0, z["cond"] / 1e4) ** 0.25)
    else:
        best = min(pool, key=lambda z: z["loo"])
        # A nearly coalescent two-exponent fit is a logarithmic correction in
        # disguise; prefer the explicitly logarithmic model at the same order.
        if best["kind"] == "pow2" and best["q"] - best["p"] < 0.1:
            logs = [z for z in pool if z["kind"] == "log3"]
            if logs:
                near = min(logs, key=lambda z: abs(z["p"] - best["p"]))
                if abs(near["p"] - best["p"]) <= 0.25:
                    best = near

    t = float(best["t"])
    return t if math.isfinite(t) else fallback(x, y)


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json"
    with open(inp, "r") as f:
        data = json.load(f)
    z = estimate(data["x"], data["y"])
    if not math.isfinite(z):
        z = fallback(np.sort(np.asarray(data["x"], float)),
                     np.asarray(data["y"], float)[np.argsort(data["x"])])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"estimate": z}, f, allow_nan=False)


if __name__ == "__main__":
    main()
