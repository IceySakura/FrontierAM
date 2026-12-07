"""Deliberate best-of across three coarse-space constructions."""
import json
import sys

import numpy as np
import scipy.sparse as sp

from cycle import Cycle, load

ETA = (1.60, 1.40)


def indicator(labels, nc):
    return sp.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), nc))


def offdiag(A):
    B = A.copy()
    B.setdiag(0.)
    B.eliminate_zeros()
    B.data = abs(B.data)
    B.sort_indices()
    return B


def aggregate(A, cap, stars):
    label = np.arange(A.shape[0])
    G = A
    while G.shape[0] > cap:
        B = offdiag(G)
        n = len(B.indptr)-1
        group = np.full(n, -1, dtype=int)
        nc = 0
        for i in range(n):
            if group[i] >= 0:
                continue
            group[i] = nc
            sl = slice(B.indptr[i], B.indptr[i+1])
            nb, val = B.indices[sl], B.data[sl]
            free = group[nb] < 0
            if np.any(free):
                if stars:
                    group[nb[free]] = nc               # disjoint graph star
                else:
                    group[nb[free][np.argmax(val[free])]] = nc  # heavy-edge pair
            nc += 1
        if nc == n:
            raise ValueError('disconnected coarse graph did not contract')
        label = group[label]
        T = indicator(group, nc)
        G = (T.T @ G @ T).tocsr()
    return indicator(label, G.shape[0]), label


def rs_step(A):
    """Strong-dependence C/F splitting and direct, row-normalized interpolation."""
    B = offdiag(A)
    rows = np.repeat(np.arange(A.shape[0]), np.diff(B.indptr))
    threshold = 0.25 * B.max(axis=1).toarray().ravel()
    B.data *= B.data >= threshold[rows]
    B.eliminate_zeros()
    deps = B.T.tocsr()
    cf = np.zeros(A.shape[0], dtype=int)
    for i in np.argsort(-np.diff(deps.indptr), kind='stable'):
        if cf[i]:
            continue
        cf[i] = 1
        nb = deps.indices[deps.indptr[i]:deps.indptr[i+1]]
        cf[nb[cf[nb] == 0]] = -1
    C = np.flatnonzero(cf == 1)
    W = B[:, C].tocsr()
    W = W.multiply((cf != 1)[:, None]) + sp.csr_matrix(
        (np.ones(len(C)), (C, np.arange(len(C)))), shape=W.shape)
    return (sp.diags(1. / np.asarray(W.sum(axis=1)).ravel()) @ W).tocsr()


def rs_prolongator(A, cap):
    P = sp.eye(A.shape[0], format='csr')
    G = A
    while G.shape[0] > cap:
        T = rs_step(G)
        if T.shape[1] >= G.shape[0]:
            raise ValueError('C/F splitting did not coarsen')
        P = (P @ T).tocsr()
        # Limit the *composite* direct interpolation to two entries per row.
        P.sort_indices()
        for i in np.flatnonzero(np.diff(P.indptr) > 2):
            w = P.data[P.indptr[i]:P.indptr[i+1]]
            w[np.argsort(-w, kind='stable')[2:]] = 0
        P.eliminate_zeros()
        P = (sp.diags(1. / np.asarray(P.sum(axis=1)).ravel()) @ P).tocsr()
        G = (P.T @ A @ P).tocsr()
    # A C-point row of a composite interpolator stays a unit row under pruning.
    unit = np.flatnonzero(np.diff(P.indptr) == 1)
    ptr = P.indptr[unit]
    covered = int(len(np.unique(P.indices[ptr[P.data[ptr] == 1.]])))
    if covered != P.shape[1]:
        raise ValueError('C/F injection invariant failed')
    return P, covered


def pair_space(A, target):
    pair, _ = aggregate(A, target, stars=False)
    return pair, None


def sa_space(A, target):
    T, _ = aggregate(A, target, stars=True)
    d = 1. / A.diagonal()
    bound = max(d*np.asarray(abs(A).sum(axis=1)).ravel())
    return T - (0.95/bound) * (sp.diags(d) @ (A @ T)), None


def main(inp, out):
    A, cap, budget = load(inp)
    trace, best = {}, None
    for name, builder in [('pair', pair_space), ('RS', rs_prolongator), ('SA', sa_space)]:
        h = Cycle(A, cap, budget, builder)
        est = h.ritz(ETA)
        trace[name] = dict(ritz=est, shrink=h.shrink, work=h.work,
                           first_nc=h.levels[0][1].shape[1], first_nnz=h.levels[0][1].nnz)
        if name == 'RS':
            trace[name]['injected_columns'] = [lv[5] for lv in h.levels]
        if best is None or est < best[0]:
            best = (est, name, h)
    _, name, h = best
    h.save(out, ETA)
    print(json.dumps(dict(selected=name, candidates=trace)))


if __name__ == '__main__':
    main(*sys.argv[1:])
