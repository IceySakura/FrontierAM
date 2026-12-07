"""One smoothed-aggregation V-cycle: 6 fine x 4 coarse dampings per input."""
import json
import sys

import numpy as np
import scipy.sparse as sp
from cycle import Cycle, load

FINE = (1.0, 1.15, 1.30, 1.45, 1.60, 1.80)
COARSE = (0.95, 1.20, 1.50, 1.80)


def prolongator(A, target):
    """Contract heavy-edge pairs until reaching target, then smooth the indicators."""
    n = A.shape[0]
    label = np.arange(n)
    B = A
    while B.shape[0] > target:
        # Absolute symmetric strength; tie-breaking is by upper-triangle CSR order.
        upper = sp.triu(B, k=1, format='coo')
        order = np.argsort(-abs(upper.data), kind='stable')
        group = np.full(B.shape[0], -1, dtype=int)
        nc = 0
        for i, j in zip(upper.row[order], upper.col[order]):
            if group[i] < 0 and group[j] < 0:
                group[i] = group[j] = nc
                nc += 1
        single = np.flatnonzero(group < 0)
        group[single] = nc + np.arange(len(single))
        nc += len(single)
        if nc == B.shape[0]:
            raise ValueError('graph did not contract')
        label = group[label]
        T = sp.csr_matrix((np.ones(len(group)), (np.arange(len(group)), group)), shape=(len(group), nc))
        B = (T.T @ B @ T).tocsr()
    T = sp.csr_matrix((np.ones(n), (np.arange(n), label)), shape=(n, B.shape[0]))
    d = 1. / A.diagonal()
    bound = max(d*np.asarray(abs(A).sum(axis=1)).ravel())
    return T - (0.95/bound) * (sp.diags(d) @ (A @ T)), None


def main(inp, out):
    A, cap, budget = load(inp)
    h = Cycle(A, cap, budget, prolongator)
    best, trace = None, []
    for fine in FINE:
        for coarse in COARSE:
            eta = (fine, coarse)
            est = h.ritz(eta)
            trace.append(dict(fine=fine, coarse=coarse, ritz=est))
            if best is None or est < best[0]:
                best = (est, len(trace)-1, eta)
    _, idx, eta = best
    h.save(out, eta)
    print(json.dumps(dict(selected=idx, candidates=trace, shrink=h.shrink)))


if __name__ == '__main__':
    main(*sys.argv[1:])
