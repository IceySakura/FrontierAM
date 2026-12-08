"""Two-step damped prolongator smoothing with truncation and a pivot-dominance constraint.

Not BFV16 Algorithm 2. That writes the smoothed prolongator as one Richardson step with a
fixed damping, P = (I - omega A_l / lambda_l) T. The operator below is a different one: two
steps with separate dampings, then a row truncation to the largest entries with rescaling,
then a constraint that keeps the aggregate owner dominant in its row, every row carrying unit
absolute mass. Each of those changes
what P is, not what parameter P is built with, so (3.4)'s decay constant does not survive and
the guarantee here is proved from scratch and is weak.
"""
import json
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

OMEGA1, OMEGA2 = 0.9, 0.45
KEEP = 3           # entries retained per row after the second step
PIVOT = 0.55       # the owner's share of the row's absolute mass, when the row has any other entry


def csr(M):
    M = M.tocsr()
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    return M


def partition(A):
    """Same aggregation as B2: disjoint closed graph balls, then synchronous attachment."""
    n = A.shape[0]
    labels = np.full(n, -1, dtype=np.int32)
    count = 0
    for i in range(n):
        nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if np.all(labels[nb] < 0):
            labels[nb] = count
            count += 1
    while np.any(labels < 0):
        old = labels.copy()
        for i in np.flatnonzero(old < 0):
            sl = slice(A.indptr[i], A.indptr[i + 1])
            nb, val = A.indices[sl], np.abs(A.data[sl])
            ok = old[nb] >= 0
            if np.any(ok):
                labels[i] = old[nb[ok][np.argmax(val[ok])]]
    return labels


def truncate_and_pin(P, group):
    """Keep the KEEP largest entries per row, rescale, then force the owner's share to PIVOT."""
    P = P.tolil(copy=True)
    rows, data = P.rows, P.data
    for i in range(P.shape[0]):
        cols, vals = np.asarray(rows[i], dtype=np.int64), np.asarray(data[i], dtype=float)
        if cols.size == 0:
            rows[i], data[i] = [group[i]], [1.0]
            continue
        if cols.size > KEEP:
            keep = np.argsort(-np.abs(vals))[:KEEP]
            cols, vals = cols[keep], vals[keep]
        own = group[i]
        if own not in cols:                      # the owner must be present to be pinned
            cols, vals = np.append(cols, own), np.append(vals, 0.0)
        mass = float(np.abs(vals).sum())
        if mass > 0:
            vals = vals / mass
        j = int(np.flatnonzero(cols == own)[0])
        rest = float(np.abs(np.delete(vals, j)).sum())
        if rest > 0:                             # scale the off-owner part down to 1 - PIVOT
            vals = vals * ((1.0 - PIVOT) / rest)
            vals[j] = PIVOT * (1.0 if vals[j] >= 0 else -1.0) if vals[j] != 0 else PIVOT
        else:                                    # nothing left but the owner: the unit vector
            sign = 1.0 if vals[j] >= 0 else -1.0
            vals = np.zeros_like(vals)
            vals[j] = sign
        order = np.argsort(cols)
        rows[i], data[i] = cols[order].tolist(), vals[order].tolist()
    return csr(P)


def hierarchy(A, cap):
    n0 = A.shape[0]
    levels, Ps, trace = [], [], []
    work = 0
    while A.shape[0] > cap:
        group = partition(A)
        nc = int(group.max()) + 1
        if nc >= A.shape[0]:
            raise ValueError('aggregation did not coarsen')
        T = sp.csr_matrix((np.ones(A.shape[0]), (np.arange(A.shape[0]), group)),
                          shape=(A.shape[0], nc))
        rowabs = np.asarray(abs(A).sum(axis=1)).ravel()
        lam = float(max(rowabs))
        S1 = csr(T - (OMEGA1 / lam) * (A @ T))          # step one
        S2 = csr(S1 - (OMEGA2 / lam) * (A @ S1))        # step two, separate damping
        P = truncate_and_pin(S2, group)                 # truncation plus the pivot constraint
        G = csr(P.T) @ A @ P
        Ac = csr((G + G.T) * 0.5)
        lu = splu(Ac.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
                  options={'SymmetricMode': True})
        if not (np.array_equal(lu.perm_r, lu.perm_c) and np.all(lu.U.diagonal() > 0)):
            raise ValueError('Galerkin SPD certificate failed')
        omega_j = 0.9 / float(max(rowabs / A.diagonal()))
        levels.append(dict(smoother='jacobi', omega=omega_j, nu=1, gamma=1, poly=[1.]))
        Ps.append(P)
        work += 3 * A.nnz + 2 * P.nnz
        trace.append(dict(n=A.shape[0], nc=nc, lambda_upper=lam, jacobi=omega_j,
                          p_nnz_per_row=round(P.nnz / A.shape[0], 3)))
        A = Ac
    return levels, Ps, trace, work + A.shape[0] ** 2, n0


def main(inp, out):
    with np.load(inp, allow_pickle=False) as z:
        A = csr(sp.csr_matrix((z['A_data'], z['A_indices'], z['A_indptr']), shape=tuple(z['A_shape'])))
        cap, budget = int(z['n_coarse_max']), float(z['gamma_max'])
    levels, Ps, trace, work, n0 = hierarchy(A, cap)
    if work > budget * A.nnz:
        raise ValueError('V-cycle over budget')
    arrays = {'num_levels': np.int64(len(Ps)), 'meta_json': np.array(json.dumps({'levels': levels}))}
    for i, P in enumerate(Ps):
        for key in ('data', 'indices', 'indptr', 'shape'):
            arrays[f'P_{i}_{key}'] = np.asarray(getattr(P, key))
    np.savez(out, **arrays)
    print(json.dumps(dict(omega1=OMEGA1, omega2=OMEGA2, keep=KEEP, pivot=PIVOT,
                          work=work, levels=trace)))


if __name__ == '__main__':
    main(*sys.argv[1:])
