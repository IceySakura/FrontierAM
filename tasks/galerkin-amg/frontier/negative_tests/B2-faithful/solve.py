"""BFV16 Algorithm 2, one Richardson prolongator sweep, Algorithm 1 V-cycle."""
import json
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

OMEGA = 4 / 3  # BFV16 定理 5.8 明定的取值
DECAY = max(4 / (27 * OMEGA), (1 - OMEGA) ** 2)


def csr(M):
    M = M.tocsr()
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    return M


def partition(A):
    """Disjoint closed graph balls; attach remaining nodes to touching aggregates."""
    n = A.shape[0]
    labels = np.full(n, -1, dtype=np.int32)
    count = 0
    for i in range(n):
        nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if np.all(labels[nb] < 0):
            labels[nb] = count
            count += 1
    # Synchronous attachment keeps the graph distances local. Use the strongest
    # edge in the original matrix, breaking ties in canonical column order.
    while np.any(labels < 0):
        old = labels.copy()
        for i in np.flatnonzero(old < 0):
            sl = slice(A.indptr[i], A.indptr[i + 1])
            nb, val = A.indices[sl], np.abs(A.data[sl])
            ok = old[nb] >= 0
            if np.any(ok):
                labels[i] = old[nb[ok][np.argmax(val[ok])]]
    return labels


def hierarchy(A, cap):
    b = np.ones(A.shape[0])
    bound = np.inf
    levels, Ps, trace = [], [], []
    work = 0
    while A.shape[0] > cap:
        group = partition(A)
        nc = int(group.max()) + 1
        if nc >= len(b):
            raise ValueError('aggregation did not coarsen')
        # Algorithm 2: T.T T = I and T b_next = b, also on the deeper grids.
        b_next = np.sqrt(np.bincount(group, weights=b*b, minlength=nc))
        T = sp.csr_matrix((b / b_next[group], (np.arange(len(b)), group)), shape=(len(b), nc))
        rowabs = np.asarray(abs(A).sum(axis=1)).ravel()
        lam = min(bound, float(max(rowabs)))
        P = csr(T - (OMEGA / lam) * (A @ T))  # (3.1), (3.3), no dropping
        G = csr(P.T) @ A @ P
        Ac = csr((G + G.T) * 0.5)
        # SPD certificate for the computed hierarchy, not a change to P.
        lu = splu(Ac.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
                  options={'SymmetricMode': True})
        if not (np.array_equal(lu.perm_r, lu.perm_c) and np.all(lu.U.diagonal() > 0)):
            raise ValueError('Galerkin SPD certificate failed')
        omega_j = 0.9 / float(max(rowabs / A.diagonal()))
        levels.append(dict(smoother='jacobi', omega=omega_j, nu=1, gamma=1, poly=[1.]))
        Ps.append(P)
        work += 3 * A.nnz + 2 * P.nnz
        trace.append(dict(n=len(b), nc=nc, lambda_upper=lam, jacobi=omega_j))
        bound = DECAY * lam  # (3.4) with the actual Richardson polynomial
        A, b = Ac, b_next
    return levels, Ps, trace, work + len(b)**2


def main(inp, out):
    with np.load(inp, allow_pickle=False) as z:
        A = csr(sp.csr_matrix((z['A_data'], z['A_indices'], z['A_indptr']), shape=tuple(z['A_shape'])))
        cap, budget = int(z['n_coarse_max']), float(z['gamma_max'])
    levels, Ps, trace, work = hierarchy(A, cap)
    if work > budget * A.nnz:
        raise ValueError('V-cycle over budget')
    arrays = {'num_levels': np.int64(len(Ps)), 'meta_json': np.array(json.dumps({'levels': levels}))}
    for i, P in enumerate(Ps):
        for key in ('data', 'indices', 'indptr', 'shape'):
            arrays[f'P_{i}_{key}'] = np.asarray(getattr(P, key))
    np.savez(out, **arrays)
    print(json.dumps(dict(omega=OMEGA, work=work, levels=trace)))


if __name__ == '__main__':
    main(*sys.argv[1:])
