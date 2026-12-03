#!/usr/bin/env python3
"""Continuum estimation from positive discretization levels.

Reads {"x": [...], "y": [...]} and writes {"estimate": t} where t approximates lim_{x->0} y(x).

Method
------
The observations are modelled with truncated asymptotic expansions of the discretization error

    y(x) = t + sum_k c_k x^{p_k} (log x)^{m_k},      0 < m_k <= 1,  0 < p_1 < p_2 < ...

which covers composite quadrature (integer and half-integer ladders, and the
x^{1+a}/x^2 ladders produced by endpoint singularities), time stepping of order p,
centred finite differences (even ladders), partial sums of convergent series and
smooth asymptotic expansions in general.

A dictionary of such models is fitted by variable projection: for every point of a
grid over the few nonlinear parameters (the exponents) the linear parameters (t and
the c_k) are eliminated by a batched least-squares solve, so the whole dictionary is
evaluated with a handful of vectorised operations.

Candidates are then restricted to *asymptotically plausible* ones: increasing,
well separated exponents whose fitted contributions decrease term by term at a
reference level (the defining property of an asymptotic expansion), with a positive
leading amplitude.  Among the best candidate of every model family the final choice
minimises  log(RSS) + LAMBDA * (#effective parameters), which resolves the exact-fit
ties that inevitably occur with only four or five observations in favour of the
parsimonious expansion, and finally a local refinement polishes the winning exponents.

No network, no state between runs, one thread, well under the time limit.
"""
import json
import math
import os
import sys
import time

import numpy as np

START = time.time()
DEADLINE = START + 40.0

DEFAULT_INPUT = '/workspace/inputs/input.json'
DEFAULT_OUTPUT = '/workspace/result/output.json'

# ---------------------------------------------------------------------------
# grids over the nonlinear (exponent) parameters
# ---------------------------------------------------------------------------
P1 = np.concatenate([np.arange(0.15, 8.0, 0.05), np.arange(8.05, 12.01, 0.2)])
P2 = np.concatenate([np.arange(0.15, 8.0, 0.1), np.arange(8.1, 12.01, 0.4)])
DD = np.array([0.25, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0])

FLOOR = 1e-26          # residual floor: (1e-13)^2 on data normalised to O(1)
LAMBDA = 0.3           # complexity penalty per effective parameter


# ---------------------------------------------------------------------------
# batched variable projection
# ---------------------------------------------------------------------------
def _batch_lstsq(A, v):
    """A: (P,n,m) design matrices, v: (n,) data -> coef (P,m), rss (P,)."""
    AtA = A.transpose(0, 2, 1) @ A
    Atv = np.einsum('pin,i->pn', A, v)[..., None]
    d = np.diagonal(AtA, axis1=1, axis2=2).mean(axis=1)
    m = A.shape[2]
    AtA = AtA + (1e-11 * np.maximum(d, 1e-300))[:, None, None] * np.eye(m)[None, :, :]
    try:
        coef = np.linalg.solve(AtA, Atv)[..., 0]
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(AtA, Atv[..., 0], rcond=None)[0]
    resid = v[None, :] - np.einsum('pnj,pj->pn', A, coef)
    return coef, np.sum(resid ** 2, axis=1)


def _design(u, lu, powers, logs):
    """powers (P,K), logs (P,K) or None -> A (P,n,K+1) whose first column is 1."""
    P, K = powers.shape
    A = np.empty((P, u.size, K + 1))
    A[:, :, 0] = 1.0
    for k in range(K):
        c = u ** powers[:, k:k + 1]
        if logs is not None and logs[:, k].any():
            c = c * (lu[None, :] ** logs[:, k:k + 1])
        A[:, :, k + 1] = c
    return A


def grid_fit(u, lu, v, powers, logs=None):
    coef, rss = _batch_lstsq(_design(u, lu, powers, logs), v)
    return np.maximum(rss, FLOOR), coef


def point_fit(u, lu, v, pw, lg=None):
    """single exponent vector -> (rss, coef)"""
    A = np.empty((u.size, len(pw) + 1))
    A[:, 0] = 1.0
    for k, p in enumerate(pw):
        c = u ** p
        if lg is not None and lg[k]:
            c = c * lu ** lg[k]
        A[:, k + 1] = c
    try:
        beta, *_ = np.linalg.lstsq(A, v, rcond=None)
    except np.linalg.LinAlgError:
        return np.inf, None
    r = v - A @ beta
    return float(r @ r), beta


def admissible(powers, coef, uref, logs=None, sep=0.2, pmin=0.15, pmax=12.0, dec=1.0):
    """Mask of candidates that behave like a genuine asymptotic expansion."""
    P, K = powers.shape
    ok = np.isfinite(coef).all(axis=1)
    ok &= powers[:, 0] >= pmin
    ok &= powers[:, -1] <= pmax
    a = np.abs(coef[:, 1:]) * (uref ** powers)
    if logs is not None:
        a = a * np.abs(math.log(uref)) ** logs
    ok &= a[:, 0] > 0
    ok &= np.abs(coef[:, 0]) < 1e8
    if K > 1:
        d = np.diff(powers, axis=1)
        if logs is None:
            ok &= (d >= sep).all(axis=1)
        else:
            same = np.abs(d) < 1e-9
            lgd = np.diff(logs, axis=1)
            ok &= np.where(same, lgd < -0.5, True).all(axis=1)
            ok &= np.where(same, True, d >= sep).all(axis=1)
        ok &= (a[:, 1:] <= dec * a[:, :-1] + 1e-300).all(axis=1)
    return ok


# ---------------------------------------------------------------------------
# model dictionary: each entry -> (powers (P,K), logs (P,K) or None, n_nonlinear, uid)
# ---------------------------------------------------------------------------
def dictionary(u, lu, v, n):
    uref = float(np.exp(np.mean(np.log(u))))
    cands = []
    ctr = [0]

    def add(pw, lg, nonlin):
        ctr[0] += 1
        if pw.shape[1] + 1 + nonlin > n:      # structurally unidentifiable
            return
        rss, coef = grid_fit(u, lu, v, pw, lg)
        ok = admissible(pw, coef, uref, logs=lg)
        if not ok.any():
            return
        cands.append(dict(uid=ctr[0], rss=rss, t=coef[:, 0], pw=pw, lg=lg,
                          k=pw.shape[1] + 1 + nonlin, ok=ok))

    one = np.ones(len(P1))
    zero = np.zeros(len(P1))
    K = np.arange(1, min(n, 5))
    # integer / even polynomial ladders (fixed exponents)
    add(np.arange(1, min(n, 5))[None, :].astype(float), None, 0)
    add((2 * np.arange(1, min(n, 5)))[None, :].astype(float), None, 0)
    # half-integer ladder
    add((0.5 * np.arange(1, 2 * min(n, 5)))[None, :].astype(float), None, 0)
    # arithmetic ladder p, p+d, ... with d from a curated set
    for d in DD:
        add(P1[:, None] + d * np.arange(2)[None, :], None, 1)
        if n >= 5:
            add(P1[:, None] + d * np.arange(3)[None, :], None, 1)
    # geometric ladder p, 2p, (3p)
    add(P1[:, None] * np.arange(1, 3)[None, :], None, 1)
    if n >= 5:
        add(P1[:, None] * np.arange(1, 4)[None, :], None, 1)
    # two free exponents
    if n >= 5:
        Pp, Qq = np.meshgrid(P1, P2, indexing='ij')
        sel = Qq > Pp + 0.2
        add(np.column_stack([Pp[sel], Qq[sel]]), None, 2)
    # logarithmic corrections
    add(np.column_stack([P1, P1]), np.column_stack([one, zero]), 1)
    if n >= 5:
        add(np.column_stack([P1, P1, P1 + 1.0]),
            np.column_stack([one, zero, zero]), 1)
        add(np.column_stack([P1, P1 + 1.0, P1 + 1.0]),
            np.column_stack([zero, one, zero]), 1)
    return cands, uref


def refine(u, lu, v, pw, lg, rss0):
    """Coordinate-wise golden-section polish of the exponents (cheap, guarded)."""
    if lg is not None:
        return pw, rss0
    best = np.array(pw, float)
    br = rss0
    step = 0.06
    for _ in range(6):
        improved = False
        for k in range(len(best)):
            for sgn in (-1.0, 1.0):
                trial = best.copy()
                trial[k] += sgn * step
                if k > 0 and trial[k] <= trial[k - 1] + 0.15:
                    continue
                if k + 1 < len(trial) and trial[k] >= trial[k + 1] - 0.15:
                    continue
                if trial[k] < 0.1 or trial[k] > 14:
                    continue
                r, _ = point_fit(u, lu, v, trial, None)
                if r < br * (1 - 1e-12):
                    br, best, improved = r, trial, True
        step *= 0.4
        if not improved and step < 1e-3:
            break
    return best, br


def estimate(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    order = np.argsort(x)
    x, y = x[order], y[order]
    if n == 0:
        return 0.0
    if n == 1:
        return float(y[0])

    # normalise: u = x/xmax in (0,1], v = (y - median)/spread
    s = float(x[-1])
    u = x / s
    lu = np.log(u)
    y0 = float(np.median(y))
    ys = float(np.max(np.abs(y - y0)))
    if not np.isfinite(ys) or ys <= 0:
        ys = 1.0
    v = (y - y0) / ys

    def denorm(t):
        return y0 + ys * float(t)

    # plain polynomial extrapolation: always available fallback
    fallback = denorm(point_fit(u, lu, v, np.arange(1, n).astype(float))[1][0]) \
        if n >= 2 else float(y[0])

    cands, uref = dictionary(u, lu, v, n)
    if not cands:
        return fallback

    # best admissible candidate of every family, then log(RSS) + LAMBDA*k
    best = None
    for c in cands:
        sel = c['ok']
        r = np.where(sel, c['rss'], np.inf)
        j = int(np.argmin(r))
        if not np.isfinite(r[j]) or not np.isfinite(c['t'][j]):
            continue
        score = math.log(r[j]) + LAMBDA * c['k']
        if best is None or score < best[0]:
            best = (score, r[j], c['t'][j], c['pw'][j], c['lg'], c, j)
    if best is None:
        return fallback

    score, rss, t, pw, lg, c, j = best
    try:
        if time.time() < DEADLINE and lg is None:
            pw2, rss2 = refine(u, lu, v, pw, lg, rss)
            if np.isfinite(rss2) and rss2 <= rss * (1 + 1e-9):
                r3, beta = point_fit(u, lu, v, pw2, None)
                if beta is not None and np.isfinite(beta[0]):
                    t = beta[0]
    except Exception:
        pass
    est = denorm(t)
    if not np.isfinite(est):
        return fallback
    return est


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT
    try:
        with open(inp) as fh:
            data = json.load(fh)
        x = np.asarray(data['x'], float)
        y = np.asarray(data['y'], float)
        m = np.isfinite(x) & np.isfinite(y) & (x > 0)
        x, y = x[m], y[m]
        # drop duplicated levels (keep the first)
        keep = np.ones(x.size, bool)
        for i in range(x.size):
            if keep[i] and np.any(np.abs(x[i + 1:] - x[i]) <= 0.0):
                keep[i + 1:][np.abs(x[i + 1:] - x[i]) <= 0.0] = False
        x, y = x[keep], y[keep]
        est = estimate(x, y)
    except Exception:
        est = float('nan')
    if not np.isfinite(est):
        try:
            est = float(np.asarray(data['y'], float)[0])
        except Exception:
            est = 0.0
    if not np.isfinite(est):
        est = 0.0
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump({'estimate': float(est)}, fh, allow_nan=False)
        fh.write('\n')
    os.replace(tmp, out)


if __name__ == '__main__':
    main()
