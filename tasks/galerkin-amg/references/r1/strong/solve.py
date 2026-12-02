#!/usr/bin/env python3
"""Strong human AMG reference (r1/strong — LAMG_cal2std_w115_t10) for galerkin-amg v1.

Winning pre-registered public-only configuration from references/r1/SELECTION.md (all published human
literature):
  - Algebraic smooth test vectors via 3-sweep SSOR relaxation on A x = 0 (K = 4; Brandt et al.,
    SISC 2011; Livne & Brandt, SISC 2012)
  - Cosine-squared test-vector affinity aggregation with SOC veto (tau_soc = 0.10, max_agg = 4;
    Livne & Brandt 2012; Livne LAMG+ 2026)
  - Regime-aware caliber-2 contrast-safe L1-Jacobi harmonic prolongator smoothing (omega_P = 0.75,
    caliber-1 on level 0 in lean budget, caliber-2 otherwise, with operator-complexity safeguard)
  - Reverse Cuthill-McKee (RCM) ordered SSOR smoother (omega = 1.15; Cuthill & McKee 1969)
  - Work-capped gamma-cycle & smoother sweep upgrade (Notay, SISC 2010/2012)

Completely self-contained pure Python + NumPy + SciPy implementation.
Usage: python3 solve.py input.npz output.npz
"""
from __future__ import annotations

import json
import math
import os
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla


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


def _pairwise_pass(A: sp.csr_matrix, theta: float = 0.25, quality_metric: bool = True) -> sp.csr_matrix:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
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
        best_score = -1.0
        du = diag[u]
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u or agg[v] >= 0:
                continue
            w = -float(data[k])
            if w <= 0.0 or (w < thr_u and w < theta * max_off[v]):
                continue
            sc = (w / math.sqrt(du * diag[v])) if quality_metric else w
            if sc > best_score:
                best_score = sc
                best_v = v
        agg[u] = n_c
        if best_v >= 0:
            agg[best_v] = n_c
        n_c += 1

    if n_c >= n:
        agg = (np.arange(n, dtype=np.int32) // 2)
        n_c = int(agg.max()) + 1

    return sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), agg)), shape=(n, n_c))


def _double_pairwise(A: sp.csr_matrix, n_coarse_max: int, theta: float = 0.25, quality_metric: bool = True) -> sp.csr_matrix:
    P1 = _pairwise_pass(A, theta=theta, quality_metric=quality_metric)
    if P1.shape[1] <= n_coarse_max:
        return P1
    A1 = (P1.T @ A @ P1).tocsr()
    P2 = _pairwise_pass(A1, theta=theta, quality_metric=quality_metric)
    return (P1 @ P2).tocsr()


def _safe_truncate_prolongator(P: sp.csr_matrix, own_col: np.ndarray, max_per_row: int) -> sp.csr_matrix:
    P = P.tocsr()
    n, nc = P.shape
    rows, cols, vals = [], [], []
    indptr, indices, data = P.indptr, P.indices, P.data
    for u in range(n):
        s, e = indptr[u], indptr[u + 1]
        c_row = indices[s:e]
        d_row = data[s:e]
        if len(c_row) <= max_per_row:
            rows.extend([u] * len(c_row))
            cols.extend(c_row.tolist())
            vals.extend(d_row.tolist())
            continue
        orig_sum = float(np.sum(d_row))
        must = int(own_col[u])
        order = np.argsort(-np.abs(d_row))
        picked_c: list[int] = []
        picked_d: list[float] = []
        has_must = False
        for idx in order:
            c = int(c_row[idx])
            if c == must:
                has_must = True
            if len(picked_c) < max_per_row:
                picked_c.append(c)
                picked_d.append(float(d_row[idx]))
            elif not has_must and c == must:
                picked_c[-1] = c
                picked_d[-1] = float(d_row[idx])
                has_must = True
                break
        d_arr = np.array(picked_d, dtype=np.float64)
        new_sum = float(np.sum(d_arr))
        if abs(new_sum) > 1e-14 and abs(orig_sum) > 1e-14:
            d_arr *= orig_sum / new_sum
        rows.extend([u] * len(picked_c))
        cols.extend(picked_c)
        vals.extend(d_arr.tolist())
    out = sp.csr_matrix((vals, (rows, cols)), shape=(n, nc), dtype=np.float64)
    out.eliminate_zeros()
    return out


def _l1_jacobi_smooth_P(
    A: sp.csr_matrix, P0: sp.csr_matrix, own_col: np.ndarray, max_row: int = 2, omega: float = 0.75
) -> sp.csr_matrix:
    l1 = np.asarray(np.abs(A).sum(axis=1)).ravel()
    inv_d = sp.diags(omega / np.maximum(l1, 1e-30), format='csr')
    P = (P0 - inv_d @ (A @ P0)).tocsr()
    return _safe_truncate_prolongator(P, own_col, max_per_row=max_row)


def _relaxed_test_vectors(A: sp.csr_matrix, K: int = 4, nu: int = 3, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    X = rng.standard_normal((n, K))
    L = sp.tril(A, format='csr')
    U = L.T.tocsr()
    for _ in range(nu):
        X = X + spla.spsolve_triangular(L, -(A @ X), lower=True)
        X = X + spla.spsolve_triangular(U, -(A @ X), lower=False)
    X /= np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-15)
    return X


def _affinity_agg_P(
    A: sp.csr_matrix, X: np.ndarray, tau_soc: float = 0.10, max_row: int = 2, max_agg_size: int = 4, omega_p: float = 0.75
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    x_norm_sq = np.sum(X * X, axis=1) + 1e-30
    max_off = _row_max_neg_offdiag(A)

    deg = np.diff(indptr) - 1
    order = np.argsort(deg, kind='mergesort')
    agg = -np.ones(n, dtype=np.int32)
    agg_size: list[int] = []
    n_c = 0

    for u in order:
        if agg[u] >= 0:
            continue
        thr_u = tau_soc * max_off[u]
        best_v, best_aff = -1, -1.0
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u:
                continue
            w = -float(data[k])
            if w < thr_u and w < tau_soc * max_off[v]:
                continue
            if agg[v] >= 0 and agg_size[agg[v]] >= max_agg_size:
                continue
            dot = float(np.dot(X[u], X[v]))
            aff = (dot * dot) / (x_norm_sq[u] * x_norm_sq[v])
            if aff > best_aff:
                best_aff = aff
                best_v = v
        if best_v >= 0 and best_aff > 0.25:
            if agg[best_v] >= 0:
                a_id = int(agg[best_v])
                agg[u] = a_id
                agg_size[a_id] += 1
            else:
                agg[u] = n_c
                agg[best_v] = n_c
                agg_size.append(2)
                n_c += 1
        else:
            agg[u] = n_c
            agg_size.append(1)
            n_c += 1

    if n_c > int(0.60 * n):
        for u in order:
            a_u = int(agg[u])
            if agg_size[a_u] > 1:
                continue
            best_a, best_w = -1, -1.0
            for k in range(indptr[u], indptr[u + 1]):
                v = int(indices[k])
                if v != u and agg[v] != a_u and agg_size[agg[v]] < max_agg_size and (-data[k]) > best_w:
                    best_w = -float(data[k])
                    best_a = int(agg[v])
            if best_a >= 0:
                agg[u] = best_a
                agg_size[a_u] -= 1
                agg_size[best_a] += 1

    uniq, inv = np.unique(agg, return_inverse=True)
    n_c = len(uniq)
    if n_c >= n:
        inv = np.arange(n, dtype=np.int32) // 2
        n_c = int(inv.max()) + 1

    P0 = sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), inv.astype(np.int32))), shape=(n, n_c))
    if max_row <= 1:
        return P0, P0
    P = _l1_jacobi_smooth_P(A, P0, inv, max_row=max_row, omega=omega_p)
    return P, P0


def _work_ratio(A_list: list[sp.csr_matrix], P_list: list[sp.csr_matrix], nus: list[int], gammas: list[int]) -> float:
    L = len(P_list)
    w = float(A_list[L].shape[0] ** 2)
    for lv in range(L - 1, -1, -1):
        w = (2.0 * float(nus[lv]) + 1.0) * float(A_list[lv].nnz) + 2.0 * float(P_list[lv].nnz) + float(gammas[lv]) * w
    return w / float(A_list[0].nnz)


def _schedule_gamma_then_sweep(
    A_list: list[sp.csr_matrix], P_list: list[sp.csr_matrix], gamma_max: float
) -> tuple[list[int], list[int]]:
    L = len(P_list)
    gammas = [1] * L
    nus = [1] * L
    for lv in range(L - 2, 0, -1):
        gammas[lv] = 2
        if _work_ratio(A_list, P_list, nus, gammas) > gamma_max - 1e-9:
            gammas[lv] = 1
    if L >= 2:
        gammas[0] = 2
        if _work_ratio(A_list, P_list, nus, gammas) > gamma_max - 1e-9:
            gammas[0] = 1
    for lv in range(L - 1, -1, -1):
        nus[lv] = 2
        if _work_ratio(A_list, P_list, nus, gammas) > gamma_max - 1e-9:
            nus[lv] = 1
    return nus, gammas


def _notay_fallback(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float, omega: float = 1.15):
    A = _canonicalize_csr(A0)
    A_list = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
        A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        perms.append(csgraph.reverse_cuthill_mckee(A, symmetric_mode=True).astype(np.int32))
        P_list.append(_canonicalize_csr(P))
        A_list.append(A_next)
        A = A_next
    nus, gammas = _schedule_gamma_then_sweep(A_list, P_list, gamma_max)
    if _work_ratio(A_list, P_list, nus, gammas) > gamma_max - 1e-9:
        # Ultra-lean triple-pairwise V(1,1) L1-Jacobi safety fallback
        A = _canonicalize_csr(A0)
        P_list = []
        perms = []
        lv = 0
        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=False)
            if lv == 0 and P.shape[1] > n_coarse_max:
                P = (P @ _pairwise_pass((P.T @ A @ P).tocsr(), theta=0.25, quality_metric=False)).tocsr()
            A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            P_list.append(_canonicalize_csr(P))
            perms.append(None)
            A = A_next
            lv += 1
        metas = [{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 1} for _ in P_list]
        return P_list, metas, perms
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': float(omega), 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


def build_strong_hierarchy(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float):
    """Frozen winning configuration LAMG_cal2std_w115_t10."""
    omega_ssor = 1.15
    tau_soc = 0.10
    omega_p = 0.75
    max_agg = 4
    K = 4

    A = _canonicalize_csr(A0)
    A_list = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    lv = 0
    is_lean = gamma_max <= 9.0
    op_cap = 1.90 if is_lean else 3.40

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        X = _relaxed_test_vectors(A, K=K, nu=3, seed=17 + lv)
        mr = 2 if ((not is_lean) or lv >= 1) else 1
        P, P0 = _affinity_agg_P(A, X, tau_soc=tau_soc, max_row=mr, max_agg_size=max_agg, omega_p=omega_p)
        A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))

        if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap:
            P = P0
            A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))

        if A_next.shape[0] > int(0.72 * A.shape[0]) and A_next.shape[0] > n_coarse_max:
            P2 = _pairwise_pass(A_next, theta=0.20, quality_metric=True)
            P = (P @ P2).tocsr()
            A_next = _canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))

        perms.append(csgraph.reverse_cuthill_mckee(A, symmetric_mode=True).astype(np.int32))
        P_list.append(_canonicalize_csr(P))
        A_list.append(A_next)
        A = A_next
        lv += 1

    if _work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9:
        return _notay_fallback(A0, n_coarse_max, gamma_max, omega=omega_ssor)

    nus, gammas = _schedule_gamma_then_sweep(A_list, P_list, gamma_max)
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': omega_ssor, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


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

    P_list, metas, perms = build_strong_hierarchy(A, n_coarse_max, gamma_max)

    arrays: dict[str, object] = {
        'num_levels': np.int64(len(P_list)),
        'meta_json': np.array(json.dumps({'levels': metas}, separators=(',', ':'))),
    }
    for lv, P in enumerate(P_list):
        arrays[f'P_{lv}_data'] = P.data
        arrays[f'P_{lv}_indices'] = P.indices
        arrays[f'P_{lv}_indptr'] = P.indptr
        arrays[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)
        if perms[lv] is not None:
            arrays[f'perm_{lv}'] = np.ascontiguousarray(perms[lv], dtype=np.int32)

    np.savez(out_path, **arrays)


if __name__ == '__main__':
    main()
