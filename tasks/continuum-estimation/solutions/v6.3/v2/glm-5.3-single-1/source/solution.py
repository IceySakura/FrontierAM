#!/usr/bin/env python3
"""Continuum estimation: extrapolate y(x) -> y(0) from a handful of positive levels.

Model:  y(x) = t + sum_{k=0}^{K-1} c_k * x^(p + k*q)   (optionally with log(x) factors)

The levels come from deterministic numerical calculations, so the observations carry no
random noise: the only error source is model bias.  We therefore enumerate a library of
candidate exponent structures (number of terms K, spacing q, leading exponent p), fit the
linear parameters (t and the c_k) by least squares for every p on a fine grid, and pick /
blend the structures by residual with a mild complexity penalty.
"""
import json
import math
import os
import sys

import numpy as np


# ----------------------------------------------------------------------------- linear fitting
def linfit(x, y, exps, logs=None):
    """Least squares fit of  y = t + sum_k c_k b_k(x).  Returns (t, coeffs, residual)."""
    cols = [np.ones_like(x)]
    for i, p in enumerate(exps):
        b = np.exp(p * _lx)
        if logs and logs[i]:
            b = b * _lx
        cols.append(b)
    A = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c[0], c[1:], A @ c - y


_lx = None  # log of the (sorted) levels, set once per case


def scan_family(x, y, K, q, pgrid, weight=None):
    """Best (p, t, rss) for the family  t + c_0 x^p + ... + c_{K-1} x^{p+(K-1)q}."""
    sc = _scale
    if weight is None:
        weight = np.ones_like(x)
    best = None
    for p in pgrid:
        exps = [p + k * q for k in range(K)] if q else [p]
        t, c, r = linfit(x, y, exps)
        s = math.sqrt(float(np.sum(weight * (r / sc) ** 2)) / float(np.sum(weight)))
        if best is None or s < best[0]:
            best = (s, p, float(t))
    return best


# ----------------------------------------------------------------------------- main estimator
FAMILIES = ((1, 0.0), (2, 1.0), (2, 2.0), (3, 1.0), (3, 2.0), (4, 1.0), (4, 2.0))
LOG_FAMILIES = ((1, 0.0), (2, 1.0), (2, 2.0))


def candidates(x, y):
    """Fit every admissible structure; return dicts with the implied limit and its score."""
    n = len(x)
    out = []
    pgrid = np.arange(0.02, 14.001, 0.02)
    for K, q in FAMILIES:
        m = K + 1
        if m > n:
            continue
        s, p, t = scan_family(x, y, K, q, pgrid)
        out.append(dict(t=t, rss=s, m=m, desc="K%d q%.0f p%.2f" % (K, q, p)))
    # structures with one logarithmic factor:  x^p (a + b log x) etc.
    for K, q in LOG_FAMILIES:
        m = K + 2
        if m > n:
            continue
        best = None
        for p in pgrid:
            exps = [p + k * q for k in range(K)] if q else [p]
            t, c, r = linfit(x, y, exps, [True] * K)
            s = math.sqrt(float(np.mean((r / _scale) ** 2)))
            if best is None or s < best[0]:
                best = (s, p, float(t))
        if best is not None:
            out.append(dict(t=best[2], rss=best[0], m=m, desc="K%d q%.0f p%.2f log" % (K, q, best[1])))
    # free-exponent two term model (generalized Richardson / variable projection)
    if n >= 4:
        best = None
        for p1 in np.arange(0.1, 10.01, 0.1):
            for p2 in np.arange(p1 + 0.4, 12.01, 0.1):
                t, c, r = linfit(x, y, [p1, p2])
                s = math.sqrt(float(np.mean((r / _scale) ** 2)))
                if best is None or s < best[0]:
                    best = (s, float(t))
        out.append(dict(t=best[1], rss=best[0], m=3, desc="free2"))
    return out


def estimate(x, y):
    global _lx, _scale
    n = len(x)
    _lx = np.log(x)
    _scale = float(np.abs(y).max()) or 1.0

    cands = candidates(x, y)
    if not cands:
        return float(np.mean(y))

    # prefer structures that still leave a degree of freedom; keep exact fits as fallback
    with_dof = [c for c in cands if c["m"] < n]
    pool = with_dof if with_dof else cands

    for c in pool:
        c["score"] = math.log10(max(c["rss"], 1e-14)) + PENALTY * c["m"]
    pool.sort(key=lambda c: c["score"])

    top = pool[:TOPK]
    if len(top) == 1:
        z = top[0]["t"]
    else:
        smin = top[0]["score"]
        w = np.array([math.exp(-(c["score"] - smin) / TAU) for c in top])
        z = float(np.sum(w * np.array([c["t"] for c in top])) / np.sum(w))

    # guard against a wildly extrapolated limit: keep it within a generous multiple of the
    # observed spread around the data (asymptotic limits cannot be arbitrarily far).
    spread = float(y.max() - y.min())
    mid = float(np.mean(y))
    lim = GUARD * max(spread, abs(mid) * 1e-12, 1e-300)
    if not math.isfinite(z):
        z = mid
    z = max(min(z, mid + lim), mid - lim)
    return z


PENALTY = float(os.environ.get("CE_PENALTY", "0.5"))
TOPK = int(os.environ.get("CE_TOPK", "4"))
TAU = float(os.environ.get("CE_TAU", "0.5"))
GUARD = float(os.environ.get("CE_GUARD", "25"))


def main():
    inp_path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json"
    with open(inp_path, "r") as fh:
        data = json.load(fh)
    x = np.asarray(data["x"], dtype=float)
    y = np.asarray(data["y"], dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]

    n = len(x)
    if n == 0:
        z = 0.0
    elif n == 1:
        z = float(y[0])
    elif n == 2:
        # linear extrapolation through the two finest levels in log-log space
        d = (y[0] - y[1]) / math.log(x[0] / x[1])
        z = float(y[0] - d * math.log(x[0]))
    else:
        z = estimate(x, y)
    if not math.isfinite(z):
        z = float(np.mean(y))

    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump({"estimate": float(z)}, fh, allow_nan=False)


if __name__ == "__main__":
    main()
