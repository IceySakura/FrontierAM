"""Exact or approximate minimization over unions of interaction-profile groups."""

import numpy as np

from sketch import cut


def ward_partitions(o, X, levels):
    from scipy.cluster.hierarchy import cut_tree, linkage
    levels = [k for k in levels if 2 <= k <= o.n]
    if not levels:
        return []
    Z = linkage(X, method="ward")
    labels = cut_tree(Z, n_clusters=levels).T
    parts = []
    for k, lab in zip(levels, labels):
        groups = [0] * k
        for i, j in enumerate(lab):
            groups[j] |= o.bits[i]
        parts.append([p for p in groups if p])
    return parts


def additive_value(x, w):
    return float(np.sum(w[x]))


def symmetric_partition(o, groups, mod, allowance):
    """Coarse partition proposals; complemented values are never accepted unverified."""
    k = len(groups)
    if k < 2 or allowance < 12:
        return
    Q = np.array([additive_value(o.as_bool(g), mod) for g in groups])
    orig = o.best
    c0 = o.used
    if (1 << (k-1)) + 3 <= allowance and k <= 9:
        C = [0]
        AQ = [0.0]
        for g, a in zip(groups[:-1], Q[:-1]):
            C += [s | g for s in C]
            AQ += [b + a for b in AQ]
        V = o.eval(C)
        W = V - 2 * np.array(AQ) + float(Q.sum())
        inds = np.argsort(W, kind="stable")[:3]
        o.eval([o.full ^ C[i] for i in inds])
    elif k*(k+1)//2 + 5 <= allowance:
        degree = o.eval(groups) - Q
        ii, jj = np.tril_indices(k, -1)
        G = o.eval([groups[i] | groups[j] for i, j in zip(ii, jj)]) - Q[ii] - Q[jj]
        W = np.zeros((k, k))
        W[ii, jj] = np.maximum(0., (degree[ii] + degree[jj] - G) * .5)
        W += W.T
        raw = W.copy()
        d0 = max(1e-14, np.quantile(degree, .80))
        for _ in range(23):
            r = np.sqrt(np.maximum(0., degree)/np.maximum(1e-12*d0, W.sum(axis=1)))
            W *= r[:, None]*r[None, :]
        poses = []
        for v, a in [(W, Q), (raw, Q), (W, 1.23*Q), (W, .83*Q), (W, 1.75*Q)]:
            poses.append(sum(g for g, b in zip(groups, cut(v, a)) if b))
        o.eval(poses)
    group_moves = []
    for s in {orig, o.best}:
        for g in groups:
            group_moves += [s | g, s & ~g]
    o.eval(group_moves, limit=min(o.left, allowance - (o.used - c0)))
