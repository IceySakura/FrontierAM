"""Ridge singularities: exact cube integrals of step / ramp features, grouping of axis crossings into hyperplanes,
and verification."""
from fractions import Fraction
from itertools import combinations
import math

import numpy as np


def _ie(a, v, power):
    """sum_T (-1)^|T| (v - a_T)_+^power  over subsets T of a (exact rationals)."""
    tot = Fraction(0)
    n = len(a)
    for r in range(n + 1):
        sgn = -1 if r % 2 else 1
        for T in combinations(range(n), r):
            x = v - sum((a[i] for i in T), Fraction(0))
            if x > 0:
                tot += sgn * x ** power
    return tot


def ridge_integrals(w, c):
    """Return (int H(w.x - c), int (w.x - c)_+) over [0,1]^d, exactly up to float rounding of the result."""
    idx = [i for i in range(len(w)) if w[i] != 0.0]
    if not idx:
        z = -c
        return (1.0 if z > 0 else 0.0), max(z, 0.0)
    a = [Fraction(abs(float(w[i]))) for i in idx]
    shift = sum((Fraction(float(w[i])) for i in idx if w[i] < 0), Fraction(0))
    cc = Fraction(float(c))
    n = len(a)
    prod = Fraction(1)
    for x in a:
        prod *= x
    v = cc - shift
    cdf = _ie(a, v, n) / (math.factorial(n) * prod)
    lower = _ie(a, v, n + 1) / (math.factorial(n + 1) * prod)  # E[(v - V)_+]
    step = 1 - cdf
    ramp = (shift + sum(a, Fraction(0)) / 2 - cc) + lower
    return float(step), float(ramp)


def group_crossings(b, crossings, rtol=2e-3):
    """crossings: list of (axis, kind, t, amp). Steps: invariant amp*sign(t-b_i); kinks: |amp|*|t-b_i|.
    Returns list of groups (lists of crossings) with distinct axes, size>=2, and leftover singles."""
    items = []
    for cr in crossings:
        i, kind, t, amp = cr
        if abs(t - b[i]) < 1e-9:
            continue
        inv = amp * math.copysign(1.0, t - b[i]) if kind == 'step' else abs(amp) * abs(t - b[i])
        items.append((kind, inv, cr))
    used = [False] * len(items)
    groups, singles = [], []
    order = sorted(range(len(items)), key=lambda j: -abs(items[j][1]))
    for j in order:
        if used[j]:
            continue
        kind, inv, cr = items[j]
        grp = [cr]
        axes = {cr[0]}
        used[j] = True
        for k in order:
            if used[k] or items[k][0] != kind:
                continue
            if items[k][2][0] in axes:
                continue
            tol = rtol * abs(inv) + 1e-9 if kind == 'step' else 0.2 * abs(inv) + 1e-9
            if abs(items[k][1] - inv) <= tol:
                grp.append(items[k][2])
                axes.add(items[k][2][0])
                used[k] = True
        (groups if len(grp) >= 2 else singles).append(grp)
    return groups, [g[0] for g in singles]


def plane_from_group(b, grp, d):
    """w_i = 1/(t_i - b_i) on the group's axes, 0 elsewhere; normalised so |w| = 1; returns (w, c)."""
    w = np.zeros(d)
    for i, kind, t, amp in grp:
        w[i] = 1.0 / (t - b[i])
    c = 1.0 + float(w @ b)
    nrm = float(np.linalg.norm(w))
    return w / nrm, c / nrm
