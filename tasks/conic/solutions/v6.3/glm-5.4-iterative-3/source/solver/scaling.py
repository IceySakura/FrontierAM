"""Cone-aware equilibration of the conic form

    min 1/2 x'Px + q'x   s.t.  Ax + s = b,  s in K.

The transformation is

    A' = D A E,   b' = D b,   q' = gamma * E q,   P' = gamma * E P E,

with D diagonal (one positive factor per SOC / exponential / PSD block, free
for zero / nonnegative rows) and E diagonal positive.  Then

    x = E x',   s = D^{-1} s',   z = D z' / gamma,

which maps solutions of the scaled problem back to the original one.

D and E come from a Ruiz-type fixed-point iteration; gamma is chosen so that
the dual variables have magnitude O(1) (gamma = 1 / ||E q||_inf when the
objective is nonzero).
"""
import numpy as np


def row_groups(blocks, m):
    group = np.empty(m, dtype=np.int64)
    g = 0
    for b in blocks:
        if b.kind in ("soc", "exponential", "psd"):
            group[b.start:b.start + b.width] = g
            g += 1
        else:
            group[b.start:b.start + b.width] = g + np.arange(b.width)
            g += b.width
    return group, g


def ruiz(A, P, blocks, m, n, iters=8):
    d = np.ones(m)
    e = np.ones(n)
    group, ngroup = row_groups(blocks, m)
    data, indices = A[0], A[1]
    indptr = A[2]
    col_of = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr.astype(np.int64)))
    pcol = None
    if P is not None and len(P) and P[0].size:
        pcol = np.repeat(np.arange(n, dtype=np.int64), np.diff(P[2].astype(np.int64)))
    for _ in range(iters):
        vals = np.abs(data) * d[indices] * e[col_of]
        rowmax = np.zeros(m)
        np.maximum.at(rowmax, indices, vals)
        gmax = np.zeros(ngroup)
        np.maximum.at(gmax, group, rowmax)
        f = np.ones(ngroup)
        nz = gmax > 0
        f[nz] = 1.0 / np.sqrt(gmax[nz])
        d *= f[group]
        d = np.clip(d, 1e-12, 1e12)
        vals = np.abs(data) * d[indices] * e[col_of]
        colmax = np.zeros(n)
        np.maximum.at(colmax, col_of, vals)
        if pcol is not None:
            pvals = np.abs(P[0]) * e[P[1]] * e[pcol]
            pmaxv = np.zeros(n)
            np.maximum.at(pmaxv, pcol, pvals)
            np.maximum(colmax, pmaxv, out=colmax)
        f = np.ones(n)
        nz = colmax > 0
        f[nz] = 1.0 / np.sqrt(colmax[nz])
        e *= f
        e = np.clip(e, 1e-12, 1e12)
    return d, e


class Scaler:
    def __init__(self, d, e, gamma):
        self.d = d
        self.e = e
        self.gamma = gamma

    def unscale(self, x, s, z):
        return x * self.e, s / self.d, z * self.d / self.gamma


def build(prob, blocks, use_gamma=True):
    """Return (A', b', q', P', Scaler)."""
    m, n = prob.m, prob.n
    d, e = ruiz(prob.A, prob.P, blocks, m, n)
    col_of = np.repeat(np.arange(n, dtype=np.int64), np.diff(prob.A[2].astype(np.int64)))
    Ad = prob.A[0] * d[prob.A[1]] * e[col_of]
    bd = prob.b * d
    qd = prob.q * e
    if prob.P[0].size:
        pcol = np.repeat(np.arange(n, dtype=np.int64), np.diff(prob.P[2].astype(np.int64)))
        Pd = prob.P[0] * e[prob.P[1]] * e[pcol]
    else:
        Pd = prob.P[0]
    gamma = 1.0
    if use_gamma:
        qn = float(np.max(np.abs(qd))) if qd.size else 0.0
        if Pd.size:
            qn = max(qn, float(np.max(np.abs(Pd))) * max(1.0, float(np.max(np.abs(e)))))
        if qn > 0:
            gamma = 1.0 / qn
    return (Ad, prob.A[1], prob.A[2]), bd, gamma * qd, (gamma * Pd, prob.P[1], prob.P[2]), \
        Scaler(d, e, gamma)
