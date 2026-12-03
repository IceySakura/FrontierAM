"""Continuum-limit extrapolation from a few positive discretization levels.

The estimator fits short asymptotic expansions in a normalized level variable.
It anchors the leading order with a three-point power fit, searches nearby power
ladders and a logarithmic correction, and selects a model by coefficient decay
and subset stability.  A separate polynomial/rational fallback is used when the
finest three points do not look like a single power.
"""

import math

import numpy as np
from scipy.optimize import minimize_scalar


def _fit_columns(u, y, columns):
    """Least-squares fit with column scaling; return the constant term."""
    cols = [np.ones(len(u), dtype=float)]
    cols.extend(np.asarray(c, dtype=float) for c in columns)
    A = np.column_stack(cols)
    norms = np.linalg.norm(A, axis=0)
    norms[norms == 0.0] = 1.0
    As = A / norms
    coef, _, _, _ = np.linalg.lstsq(As, y, rcond=None)
    return float(coef[0] / norms[0]), coef / norms


def _power_three(u, y):
    """Fit y = c + a*u**p to the three finest normalized points."""
    u3 = u[:3]
    y3 = y[:3]

    def obj(p):
        c, coef = _fit_columns(u3, y3, [u3 ** p])
        resid = c + coef[1] * u3 ** p - y3
        return float(np.linalg.norm(resid))

    grid = np.arange(0.05, 8.001, 0.05)
    vals = [obj(p) for p in grid]
    i = int(np.argmin(vals))
    lo = max(0.01, grid[i] - 0.10)
    hi = grid[i] + 0.10
    res = minimize_scalar(obj, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-12})
    return float(res.x), float(res.fun)


def _candidate_score(u, y, terms, subterms, p, integer_bonus):
    c, coef = _fit_columns(u, y, terms)
    mid = len(u) // 2
    vals = np.array([t[mid] for t in terms], dtype=float)
    scaled = coef[1:] * vals
    lead = max(abs(scaled[0]), 1e-300)
    last = abs(scaled[-1]) / lead
    higher = float(np.linalg.norm(scaled[1:]) / lead)

    e1, _ = _fit_columns(u[:-1], y[:-1], [t[:-1] for t in subterms])
    e2, _ = _fit_columns(u[1:], y[1:], [t[1:] for t in subterms])
    stab = max(abs(c - e1), abs(c - e2), abs(e1 - e2))

    score = (math.log(last + 1e-10)
             + 0.3 * math.log(higher + 1e-10)
             + 0.3 * math.log(stab + 1e-10))
    if abs(p - round(p)) < 1e-9:
        score -= integer_bonus
    return score, c


def estimate(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    n = len(x)
    if n == 0:
        return 0.0
    if n == 1:
        return float(y[0])

    scale = float(np.ptp(y))
    if not math.isfinite(scale) or scale <= 1e-300:
        return float(y[0])

    u = x / x[-1]
    y0 = float(y[0])
    yn = (y - y0) / scale
    L = np.log(u)

    p3, r3 = _power_three(u, yn)

    if r3 > 1e-6 or n < 4:
        ys = y / scale
        powers = [float(j) for j in range(1, n)]
        ep, _ = _fit_columns(u, ys, [u ** p for p in powers])
        cols = [np.ones(n)] + [-ys * u ** k for k in range(1, n)]
        A = np.column_stack(cols)
        cr, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
        er = float(cr[0])
        if n < 4:
            return float(scale * (ep + er) / 2.0)
        cvp = []
        cvr = []
        for i in range(n):
            mask = np.arange(n) != i
            xx = x[mask]
            yy = y[mask]
            uu = xx / xx[-1]
            ss = float(np.ptp(yy))
            if ss <= 1e-300:
                continue
            yss = yy / ss
            nn = n - 1
            cp, _ = _fit_columns(uu, yss, [uu ** float(j) for j in range(1, nn)])
            cols = [np.ones(nn)] + [-yss * uu ** k for k in range(1, nn)]
            Ar = np.column_stack(cols)
            crr, _, _, _ = np.linalg.lstsq(Ar, yss, rcond=None)
            cvp.append(abs(ss * cp - y[i]))
            cvr.append(abs(ss * float(crr[0]) - y[i]))
        if cvp and cvr and np.mean(np.square(cvr)) < np.mean(np.square(cvp)):
            return float(scale * er)
        return float(scale * ep)

    anchor = p3
    ps = {anchor}
    q = float(round(anchor))
    if abs(q - anchor) < 0.10 and q >= 1.0:
        ps.add(q)
    for p in np.arange(max(0.2, anchor - 0.5), anchor + 0.5001, 0.025):
        ps.add(round(float(p), 4))

    best_score = math.inf
    best_est = y0
    integer_bonus = 5.0
    step2_penalty = 4.0

    for p in sorted(ps):
        seen_steps = set()
        for d, step_penalty in ((0.5, 0.0), (1.0, 0.0), (2.0, step2_penalty), (p, 10.0)):
            key = round(float(d), 10)
            if key in seen_steps:
                continue
            seen_steps.add(key)
            powers = [p + j * d for j in range(n - 1)]
            terms = [u ** q for q in powers]
            subterms = [u ** q for q in powers[:n - 2]]
            score, c = _candidate_score(u, yn, terms, subterms, p, integer_bonus)
            score += step_penalty
            if score < best_score:
                best_score = score
                best_est = y0 + scale * c

            if n == 4:
                terms = [u ** p, u ** (p + d), u ** (p + d) * L]
                subterms = [u ** p, u ** (p + d)]
            else:
                terms = [u ** p, u ** (p + d), u ** (p + 2 * d),
                         u ** (p + 2 * d) * L]
                subterms = [u ** p, u ** (p + d), u ** (p + 2 * d)]
            score, c = _candidate_score(u, yn, terms, subterms, p, integer_bonus)
            score += step_penalty
            if abs(d - 0.5) < 1e-9:
                score += 3.0
            if score < best_score:
                best_score = score
                best_est = y0 + scale * c

            if n == 4:
                terms = [u ** p, u ** p * L, u ** (p + d)]
                subterms = [u ** p, u ** p * L]
            else:
                terms = [u ** p, u ** p * L, u ** (p + d), u ** (p + 2 * d)]
                subterms = [u ** p, u ** p * L, u ** (p + d)]
            score, c = _candidate_score(u, yn, terms, subterms, p, integer_bonus)
            score += step_penalty
            score += 10.0
            if abs(d - 0.5) < 1e-9:
                score += 3.0
            if score < best_score:
                best_score = score
                best_est = y0 + scale * c

    if not math.isfinite(best_est):
        return float(y0)
    return float(best_est)
