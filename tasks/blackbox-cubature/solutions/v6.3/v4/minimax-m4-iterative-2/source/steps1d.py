"""Robust 1D step detection: quadratic extrapolation from both sides of every interval."""
import numpy as np


def _extrap(s3, y3, xq):
    """Value at xq of the quadratic through (s3, y3)."""
    s0, s1, s2 = s3
    l0 = (xq - s1) * (xq - s2) / ((s0 - s1) * (s0 - s2))
    l1 = (xq - s0) * (xq - s2) / ((s1 - s0) * (s1 - s2))
    l2 = (xq - s0) * (xq - s1) / ((s2 - s0) * (s2 - s1))
    return l0 * y3[0] + l1 * y3[1] + l2 * y3[2]


def step_scan(s, y):
    """Estimated jump across every interval of a profile (NaN where three nodes are not available on a side)."""
    n = len(s)
    j = np.full(n - 1, np.nan)
    for i in range(2, n - 4):
        xq = 0.5 * (s[i] + s[i + 1])
        left = _extrap(s[i - 2:i + 1], y[i - 2:i + 1], xq)
        right = _extrap(s[i + 1:i + 4], y[i + 1:i + 4], xq)
        j[i] = right - left
    return j


def detect_steps(s, y, rel=8.0, top=3, min_sep=2):
    """Return candidate steps: list of dicts (k = interval midpoint, amp = jump estimate, lo, hi, score)."""
    j = step_scan(s, y)
    ok = np.isfinite(j)
    if not ok.any():
        return []
    med = float(np.median(np.abs(j[ok])))
    out = []
    order = np.argsort(-np.abs(np.where(ok, j, 0.0)))
    for i in order:
        if not ok[i] or len(out) >= top:
            break
        if abs(j[i]) < rel * med + 1e-12:
            break
        if any(abs(i - o['i']) < min_sep for o in out):
            continue
        out.append(dict(i=int(i), k=0.5 * (s[i] + s[i + 1]), amp=float(j[i]), lo=float(s[i]), hi=float(s[i + 1]),
                        score=float(abs(j[i]) / (med + 1e-300))))
    return out
