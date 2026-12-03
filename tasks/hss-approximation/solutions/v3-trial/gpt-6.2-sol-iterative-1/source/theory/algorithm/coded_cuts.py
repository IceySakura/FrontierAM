"""One-round coded cut sketches and independent leaf-wise least squares."""
from __future__ import annotations

import os

import numpy as np

from hss_client import HSSOracleClient


def tr(a):
    return a.swapaxes(-1, -2)


def schedule(k, depth, budget):
    fit = 2*k*(depth+2)+2
    widths = [128*k]*(2*depth)
    if budget >= sum(widths)+fit:
        return widths, fit
    if budget >= 4*k*depth + 2*k:
        # Leave each code room for k latent and k nullified directions.
        fit = min(fit, budget-4*k*depth)
    else:
        fit = min(budget, max(2*k, budget//3))
    base, rest = divmod(budget-fit, 2*depth)
    widths = [base+(i < rest) for i in range(2*depth)]
    fit += widths.count(1)
    widths = [w if w >= 2 else 0 for w in widths]
    return widths, fit


def cut_probe(io, rng, width, level, transpose):
    block_count = 1 << level
    size = io.N // block_count
    if not width:
        return np.zeros((block_count, size, 0))
    p = width//2
    g = rng.standard_normal((block_count, size, p))
    code = rng.standard_normal((block_count, p, width))
    x = (g @ code).reshape(io.N, width)
    query = io.rmatvec if transpose else io.matvec
    y = query(x).reshape(x.shape[0]//size, size, width)
    null = tr(np.linalg.svd(code, full_matrices=True)[2])[:, :, p:]
    return y @ null


def orth_basis(columns, k):
    m, b, t = columns.shape
    if not t:
        return np.broadcast_to(np.eye(b, k), (m, b, k)).copy()
    return np.linalg.svd(columns, full_matrices=(t < k))[0][:, :, :k].copy()


def build(sketches, k):
    transfers, lifting = [None]*len(sketches), [None]*len(sketches)
    children = None
    for i in reversed(range(len(sketches))):
        panel = sketches[i]
        m, b, t = panel.shape
        if children is None:
            u = orth_basis(panel, k)
            children = u
        else:
            # Children represent T_I as two separate diagonal blocks.
            smaller = tr(children) @ panel.reshape(2*m, b//2, t)
            u = orth_basis(smaller.reshape(m, 2*k, t), k)
            children = (children @ u.reshape(2*m, k, k)).reshape(m, b, k)
        transfers[i], lifting[i] = u, children
    return transfers, lifting


def fit(x, y, row_lift, col_lift, k):
    n, width = x.shape
    depth = len(row_lift)
    if not width:
        return (np.zeros((2*k,2*k)), [np.zeros((1 << i,2*k,2*k))
                                     for i in range(1, depth+1)])
    feature = [tr(v) @ x.reshape(v.shape[0], v.shape[1], width) for v in col_lift]
    diag = np.empty((1 << depth, 2*k, 2*k))
    sibling_coeff = np.empty((depth, n, k))
    for leaf in range(1 << depth):
        first = 2*k*leaf
        sl = slice(first, first+2*k)
        frames = [x[sl]]
        for i, f in enumerate(feature, start=1):
            sibling = (leaf >> (depth-i)) ^ 1
            frames.append(f[sibling])
        design = np.concatenate(frames, axis=0)
        coefficients = y[sl] @ np.linalg.pinv(design, rcond=1e-11)
        diag[leaf] = coefficients[:, :2*k]
        sibling_coeff[:, sl, :] = coefficients[:, 2*k:].reshape(2*k, depth, k).transpose(1,0,2)
    d = []
    for i, u in enumerate(row_lift):
        couplings = tr(u) @ sibling_coeff[i].reshape(u.shape[0], u.shape[1], k)
        blocks = np.zeros((u.shape[0]//2, 2*k, 2*k))
        blocks[:, :k, k:], blocks[:, k:, :k] = couplings[::2], couplings[1::2]
        d.append(blocks)
    return d[0][0], d[1:]+[diag]


def main():
    io = HSSOracleClient()
    depth, k = io.L, io.k
    seed = os.environ.get("HSS_THEORY_SEED")
    rng = np.random.default_rng(None if seed is None else int(seed))
    widths, terminal = schedule(k, depth, io.budget)
    sketches = [[], []]
    for i in range(depth):
        for h in (0, 1):
            sketches[h].append(cut_probe(io, rng, widths[2*i+h], i+1, bool(h)))
    x = rng.standard_normal((io.N, terminal))
    y = io.matvec(x)
    u, ul = build(sketches[0], k)
    v, vl = build(sketches[1], k)
    d0, d = fit(x, y, ul, vl, k)
    io.submit(d0, u, v, d)


if __name__ == "__main__":
    main()
