#!/usr/bin/env python3
"""Weak human AMG reference (Weak_UA_L1Jac) for galerkin-amg v1.

Plain unsmoothed double-pairwise aggregation (Notay 2010 plain edge-weight metric, theta = 0.25)
with V(1,1) cycle (gamma = 1) and L1-Jacobi smoother (nu = 1). Completely self-contained.

Usage: python3 solve.py input.npz output.npz
"""
from __future__ import annotations

import json
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp


def _canonicalize_csr(A: sp.spmatrix) -> sp.csr_matrix:
    M = sp.csr_matrix(A, dtype=np.float64, copy=True)
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    M.indptr = np.ascontiguousarray(M.indptr, dtype=np.int32)
    M.indices = np.ascontiguousarray(M.indices, dtype=np.int32)
    M.data = np.ascontiguousarray(M.data, dtype=np.float64)
    return M


def _row_max_neg_offdiag(A: sp.csr_matrix) -> np.ndarray:
    A_off = A.copy()
    A_off.setdiag(0.0)
    A_off.data = np.maximum(-A_off.data, 0.0)
    return np.asarray(A_off.max(axis=1).toarray()).ravel()


def _pairwise_pass(A: sp.csr_matrix, theta: float = 0.25) -> sp.csr_matrix:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    max_off = _row_max_neg_offdiag(A)

    strong_deg = np.zeros(n, dtype=np.int32)
    for u in range(n):
        thr = theta * max_off[u]
        cnt = 0
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if v != u and (-data[k]) >= thr:
                cnt += 1
        strong_deg[u] = cnt

    order = np.argsort(strong_deg, kind='mergesort')
    agg = -np.ones(n, dtype=np.int32)
    n_c = 0
    for u in order:
        if agg[u] >= 0:
            continue
        thr_u = theta * max_off[u]
        best_v = -1
        best_w = -1.0
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u or agg[v] >= 0:
                continue
            w = -float(data[k])
            if w <= 0.0 or (w < thr_u and w < theta * max_off[v]):
                continue
            if w > best_w:
                best_w = w
                best_v = v
        agg[u] = n_c
        if best_v >= 0:
            agg[best_v] = n_c
        n_c += 1

    if n_c >= n:
        agg = (np.arange(n, dtype=np.int32) // 2)
        n_c = int(agg.max()) + 1

    return sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), agg)), shape=(n, n_c))


def _double_pairwise(A: sp.csr_matrix, n_coarse_max: int, theta: float = 0.25) -> sp.csr_matrix:
    P1 = _pairwise_pass(A, theta=theta)
    if P1.shape[1] <= n_coarse_max:
        return P1
    A1 = (P1.T @ A @ P1).tocsr()
    P2 = _pairwise_pass(A1, theta=theta)
    return (P1 @ P2).tocsr()


def _work_ratio(A_list: list[sp.csr_matrix], P_list: list[sp.csr_matrix]) -> float:
    L = len(P_list)
    w = float(A_list[L].shape[0] ** 2)
    for lv in range(L - 1, -1, -1):
        w = 3.0 * float(A_list[lv].nnz) + 2.0 * float(P_list[lv].nnz) + w
    return w / float(A_list[0].nnz)


def build_hierarchy(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float) -> tuple[list[sp.csr_matrix], list[dict]]:
    A = _canonicalize_csr(A0)
    A_list = [A]
    P_list: list[sp.csr_matrix] = []
    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25)
        A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        P_list.append(_canonicalize_csr(P))
        A_list.append(A_next)
        A = A_next

    if _work_ratio(A_list, P_list) > gamma_max - 1e-9:
        A = _canonicalize_csr(A0)
        A_list = [A]
        P_list = []
        lv = 0
        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25)
            if lv == 0 and P.shape[1] > n_coarse_max:
                A_tmp = (P.T @ A @ P).tocsr()
                P_extra = _pairwise_pass(A_tmp, theta=0.25)
                P = (P @ P_extra).tocsr()
            A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            P_list.append(_canonicalize_csr(P))
            A_list.append(A_next)
            A = A_next
            lv += 1

    meta_levels = [{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 1} for _ in P_list]
    return P_list, meta_levels


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f'Usage: {sys.argv[0]} input.npz output.npz')
    in_path, out_path = sys.argv[1], sys.argv[2]

    with np.load(in_path, allow_pickle=False) as z:
        shape = tuple(int(v) for v in np.asarray(z['A_shape'], dtype=np.int64).ravel())
        A = sp.csr_matrix(
            (
                np.asarray(z['A_data'], dtype=np.float64),
                np.asarray(z['A_indices'], dtype=np.int32),
                np.asarray(z['A_indptr'], dtype=np.int32),
            ),
            shape=shape,
        )
        n_coarse_max = int(np.asarray(z['n_coarse_max']).item())
        gamma_max = float(np.asarray(z['gamma_max']).item())

    P_list, meta_levels = build_hierarchy(A, n_coarse_max, gamma_max)

    arrays: dict[str, object] = {
        'num_levels': np.int64(len(P_list)),
        'meta_json': np.array(json.dumps({'levels': meta_levels}, separators=(',', ':'))),
    }
    for lv, P in enumerate(P_list):
        arrays[f'P_{lv}_data'] = P.data
        arrays[f'P_{lv}_indices'] = P.indices
        arrays[f'P_{lv}_indptr'] = P.indptr
        arrays[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)

    np.savez(out_path, **arrays)


if __name__ == '__main__':
    main()
