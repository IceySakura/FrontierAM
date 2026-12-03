"""Adaptive readout on learned coarse spaces and completion of the residual."""
from __future__ import annotations

import numpy as np


def lift(bases, depth):
    f = bases[-1]
    for a in reversed(bases[depth-1:-1]):
        m, _, r = a.shape
        f = (f @ a.reshape(2*m, r, r)).reshape(m, -1, r)
    m,b,r = f.shape
    rmat = np.zeros((m,b,m,r))
    i = np.arange(m)
    rmat[i,:,i,:] = f
    return rmat.reshape(m*b,m*r)


def funnel_solve(io, rng, deadline, pilot):
    from solve import probe, sketch_tree, TreeDesign, dense, dense_compress
    from refine import refine

    n, k, l, q = io.N, io.k, io.L, io.budget
    r = max(k, min(2*k, int(1.65*k)))
    rank = 4*r
    x, f = pilot
    d = max((q-2*rank)//2-x.shape[1], 0)
    if d:
        extra = probe(rng, n, d, 4*k)
        x, f = np.column_stack((x, extra)), np.column_stack((f, io.matvec(extra)))
    t = probe(rng, n, io.remaining()-2*rank, 4*k)
    g = io.rmatvec(t)
    u, v, _ = sketch_tree(x, f, t, g, l, r, False)
    left, right = lift(u, 2), lift(v, 2)
    yf = io.matvec(right)
    yr = io.rmatvec(left)

    # Recover the entries seen by either coarse projector exactly,
    # then use the original products to fit the remaining residual.
    af = yf @ right.T
    a = af + left @ (yr.T - left.T @ af)
    df, dg = f - a@x, g - a.T@t
    r2 = min(2*k, max(k, (min(x.shape[1], t.shape[1])-2)//3))
    u, v, c = sketch_tree(x, df, t, dg, l, r2, False)
    c = TreeDesign(u, v, x, t, False).fit(df, dg, c, 45, 0.0, deadline)
    d = dense(u, v, c)
    d -= (d @ right) @ right.T
    d -= left @ (left.T @ d)
    a += d
    u, v, c = dense_compress(a, l, k, False)
    wt = np.sqrt(n)*0.65
    x, f = np.column_stack((x, wt*right)), np.column_stack((f, wt*yf))
    t, g = np.column_stack((t, wt*left)), np.column_stack((g, wt*yr))
    c = TreeDesign(u, v, x, t, False).fit(f, g, c, 45, 0.0, deadline)
    return refine(u, v, c, x, f, t, g, False, 65, 0.1, deadline)
