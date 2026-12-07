#!/usr/bin/env python3
"""Strong human AMG reference (r2/strong — #47 Port20_New_acc) for galerkin-amg v2.

Winning pre-registered public-only configuration across all 48 candidates in
tasks/galerkin-amg/references/r2/SELECTION.md (all published human AMG literature):
  20-member portfolio evaluated per instance via strict Galerkin validation + full
  A-reorthogonalized Lanczos (max_iters=80, tol=1e-3, seed=12345, mathematically equivalent
  dense triangular inverses on coarse levels n_l <= 128 and precomputed CSC unit-triangular
  SuperLU gstrs solves on fine levels, 14.0s cumulative cutoff):
    1.  RS1_exti_EM_cf_w100  — Ruge-Stuben RS1 (theta=0.25) + ext+i + EM (m=5), w_fine_then_sweeps
    2.  RS1_exti_EM_cf_sw    — Same hierarchy as #1 (reused), sweeps_fine_then_w
    3.  RS1_t35_exti_EM_cf   — RS1 (theta=0.35) + ext+i + EM (m=5) + [C,F] strong-RCM SSOR
    4.  PMIS_t25_exti_EM_cf  — PMIS on S U S^T (theta=0.25) + ext+i + EM (m=5), p_max 3/6
    5.  PMIS_t50_exti_EM_cf  — PMIS (theta=0.50) + ext+i + EM (m=5), p_max 4/6
    6.  Agg2_RS_exti_EM_cf   — Level-0 two-stage aggressive RS1 + coarse RS1 + ext+i + EM
    7.  Elim4_RS_exti_EM     — Level-0 exact Schur elimination (d_max=4, rho=1.05) + RS1 + ext+i + EM
    8.  Elim6_PMIS_exti_EM   — Level-0 exact Schur elimination (d_max=6, rho=1.55) + PMIS + ext+i + EM
    9.  SA_EM_t08_ssor115    — Filtered-matrix SA-AMG (theta=0.08, max_agg=6) + EM + SSOR (1.15)
    10. LAMG_EM_K6_ssor115   — Enhanced LAMG (K=6, nu_tv=5, tau_soc=0.08, max_agg=4) + EM + SSOR (1.15)
    11. BAMG_LSI_RS1_cf      — Bootstrap AMG (K=8, nu_tv=6) + RS1 + constrained weighted LSI
    12. CR_gs_exti_EM_sw     — Compatible Relaxation (strong-RCM GS, theta_CR=0.55, nu_CR=4) + ext+i + EM, sw
    13. RS1_exti_cf_w100     — Classical RS1 (theta=0.25) + ext+i (no EM) + [C,F] strong-RCM SSOR
    14. PMIS_t25_exti_cf     — PMIS (theta=0.25) + ext+i (no EM), p_max 3/5
    15. Elim4_PMIS_exti_EM   — Level-0 exact Schur elimination (d_max=4, rho=1.05) + PMIS + ext+i + EM
    16. CR_gs_exti_EM_cf     — Same hierarchy as #12 (reused), w_fine_then_sweeps
    17. RootNode_EM_cf       — Root-Node AMG (theta=0.08, max_agg=6) + identity on roots + EM (m=5) + [C,F] SSOR
    18. RS1_exti_EM10_wide   — Wide RS1 (theta=0.25) + ext+i (tau=0.06) + EM (m=10), p_max 5/8
    19. AMGe_local_energy    — Element-free AMGe (PMIS theta=0.25, local SPSD pseudoinverse, p_max 4/6)
    20. SA_twopass_EM        — Two-pass filtered damped-Jacobi SA-AMG (theta=0.08, max_agg=6) + EM (m=5), max_row 4/7

Completely self-contained pure Python + NumPy + SciPy implementation.
Usage: python3 solve.py input.npz output.npz
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla


# ============================================================================
# 1. CSR Utilities & Exact Cycle Work Model
# ============================================================================


def canonicalize_csr(A: sp.spmatrix) -> sp.csr_matrix:
    M = sp.csr_matrix(A, dtype=np.float64, copy=True)
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    M.indptr = np.ascontiguousarray(M.indptr, dtype=np.int32)
    M.indices = np.ascontiguousarray(M.indices, dtype=np.int32)
    M.data = np.ascontiguousarray(M.data, dtype=np.float64)
    return M


def symmetrize_galerkin(P: sp.csr_matrix, A: sp.csr_matrix) -> sp.csr_matrix:
    PT = P.T.tocsr()
    Ac = (PT @ A @ P).tocsr()
    Ac = 0.5 * (Ac + Ac.T)
    return canonicalize_csr(Ac)


def work_ratio(
    A_list: list[sp.csr_matrix],
    P_list: list[sp.csr_matrix],
    nus: list[int],
    gammas: list[int],
) -> float:
    L = len(P_list)
    w = float(A_list[L].shape[0] ** 2)
    for lv in range(L - 1, -1, -1):
        w = (
            (2.0 * float(nus[lv]) + 1.0) * float(A_list[lv].nnz)
            + 2.0 * float(P_list[lv].nnz)
            + float(gammas[lv]) * w
        )
    return w / float(A_list[0].nnz)


def _check_spd_coarse(A_L: sp.csr_matrix) -> bool:
    try:
        np.linalg.cholesky(A_L.toarray())
        return True
    except np.linalg.LinAlgError:
        return False


# ============================================================================
# 2. Spectral Estimate, Ordering (strong_rcm / cf_strong_rcm) & SOC Graphs
# ============================================================================


def estimate_rho_dinv_a(A: sp.csr_matrix, n_steps: int = 20, seed: int = 7777) -> float:
    n = A.shape[0]
    diag = A.diagonal()
    pos = diag > 1e-30
    inv_sqrt = np.zeros(n, dtype=np.float64)
    inv_sqrt[pos] = 1.0 / np.sqrt(diag[pos])
    rng = np.random.default_rng(seed + n)
    x = rng.standard_normal(n)
    x[~pos] = 0.0
    nrm = float(np.linalg.norm(x))
    if nrm <= 1e-30:
        return 2.0
    x /= nrm
    lam = 1.0
    for _ in range(n_steps):
        y = inv_sqrt * (A @ (inv_sqrt * x))
        ny = float(np.linalg.norm(y))
        if ny <= 1e-30 or not math.isfinite(ny):
            break
        lam = float(np.dot(x, y))
        x = y / ny
    y = inv_sqrt * (A @ (inv_sqrt * x))
    lam = max(lam, float(np.dot(x, y)))
    if not math.isfinite(lam) or lam <= 1e-12:
        return 2.0
    return lam


def _neg_offdiag_coo(A: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = A.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(A.indptr))
    cols = A.indices
    w = -A.data
    mask = (rows != cols) & (w > 0.0)
    r = rows[mask]
    c = cols[mask]
    wm = w[mask]
    max_neg = np.zeros(n, dtype=np.float64)
    if len(r) > 0:
        np.maximum.at(max_neg, r, wm)
    return r, c, wm, max_neg


def strong_rcm(A: sp.csr_matrix, theta_ord: float = 0.20) -> np.ndarray:
    n = A.shape[0]
    if n <= 2:
        return np.arange(n, dtype=np.int32)
    r, c, w, max_neg = _neg_offdiag_coo(A)
    if len(r) == 0:
        return csgraph.reverse_cuthill_mckee(A, symmetric_mode=True).astype(np.int32)
    thr = theta_ord * np.minimum(max_neg[r], max_neg[c])
    keep = (w >= thr) & (w > 0.0)
    if not np.any(keep):
        return csgraph.reverse_cuthill_mckee(A, symmetric_mode=True).astype(np.int32)
    rk = r[keep]
    ck = c[keep]
    G = sp.csr_matrix((np.ones(len(rk), dtype=np.int8), (rk, ck)), shape=(n, n))
    return csgraph.reverse_cuthill_mckee(G, symmetric_mode=True).astype(np.int32)


def cf_strong_rcm(A: sp.csr_matrix, is_c: np.ndarray, theta_ord: float = 0.20) -> np.ndarray:
    rcm = strong_rcm(A, theta_ord=theta_ord)
    mask_c = is_c[rcm]
    return np.concatenate([rcm[mask_c], rcm[~mask_c]]).astype(np.int32, copy=False)


def classical_soc_graph(A: sp.csr_matrix, theta: float) -> sp.csr_matrix:
    n = A.shape[0]
    r, c, w, max_neg = _neg_offdiag_coo(A)
    if len(r) == 0:
        return sp.csr_matrix((n, n), dtype=np.int8)
    keep = (w >= theta * max_neg[r]) & (max_neg[r] > 0.0)
    rk = r[keep]
    ck = c[keep]
    S = sp.csr_matrix((np.ones(len(rk), dtype=np.int8), (rk, ck)), shape=(n, n))
    S.sort_indices()
    return S


def symmetric_sa_soc_graph(A: sp.csr_matrix, theta: float) -> sp.csr_matrix:
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-30)
    sqrt_d = np.sqrt(diag)
    r, c, w, _ = _neg_offdiag_coo(A)
    if len(r) == 0:
        return sp.csr_matrix((n, n), dtype=np.int8)
    keep = w >= (theta * sqrt_d[r] * sqrt_d[c])
    rk = r[keep]
    ck = c[keep]
    S = sp.csr_matrix((np.ones(len(rk), dtype=np.int8), (rk, ck)), shape=(n, n))
    S.sort_indices()
    return S


# ============================================================================
# 3. C/F Coarsening: RS1, PMIS, and Compatible Relaxation (CR-GS)
# ============================================================================


def coarsen_rs1(S: sp.csr_matrix) -> np.ndarray:
    """Classical Ruge-Stuben first-pass C/F coarsening using a dynamic bucket queue."""
    n = S.shape[0]
    ST = S.T.tocsr()
    S_indptr, S_indices = S.indptr, S.indices
    ST_indptr, ST_indices = ST.indptr, ST.indices

    lam = np.diff(ST_indptr).astype(np.int32)
    s_deg = np.diff(S_indptr).astype(np.int32)

    state = np.zeros(n, dtype=np.int8)
    max_lam = int(lam.max()) if n > 0 else 0
    buckets: list[set[int]] = [set() for _ in range(max_lam + 8)]

    for i in range(n):
        li = int(lam[i])
        if li == 0 and s_deg[i] == 0:
            state[i] = -1
        elif li > 0:
            buckets[li].add(i)

    cur_max = max_lam
    while cur_max > 0:
        b = buckets[cur_max]
        if not b:
            cur_max -= 1
            continue
        i = b.pop()
        if state[i] != 0:
            continue
        state[i] = 1

        newly_f: list[int] = []
        for idx in range(ST_indptr[i], ST_indptr[i + 1]):
            j = int(ST_indices[idx])
            if state[j] == 0:
                state[j] = -1
                lj = int(lam[j])
                if lj > 0:
                    buckets[lj].discard(j)
                newly_f.append(j)

        for j in newly_f:
            for idx in range(S_indptr[j], S_indptr[j + 1]):
                k = int(S_indices[idx])
                if state[k] == 0:
                    lk = int(lam[k])
                    if lk > 0:
                        buckets[lk].discard(k)
                    nlk = lk + 1
                    lam[k] = nlk
                    if nlk >= len(buckets):
                        buckets.extend(set() for _ in range(nlk - len(buckets) + 8))
                    buckets[nlk].add(k)
                    if nlk > cur_max:
                        cur_max = nlk

        for idx in range(S_indptr[i], S_indptr[i + 1]):
            j = int(S_indices[idx])
            if state[j] == 0:
                lj = int(lam[j])
                if lj > 0:
                    buckets[lj].discard(j)
                    nlj = lj - 1
                    lam[j] = nlj
                    if nlj > 0:
                        buckets[nlj].add(j)

    is_c = state == 1
    rem_u = np.flatnonzero(state == 0)
    if len(rem_u) > 0:
        has_c = (S @ is_c.astype(np.int8)) > 0
        for u in rem_u:
            if not has_c[u]:
                s0, s1 = S_indptr[u], S_indptr[u + 1]
                ok = False
                for idx in range(s0, s1):
                    if has_c[S_indices[idx]]:
                        ok = True
                        break
                if not ok:
                    is_c[u] = True
                    has_c[u] = True

    n_c = int(np.count_nonzero(is_c))
    if n_c == 0 or n_c >= n:
        is_c = np.zeros(n, dtype=bool)
        is_c[::2] = True
    return is_c


def coarsen_pmis(S: sp.csr_matrix, seed: int = 101) -> np.ndarray:
    """Parallel Modified Independent Set (PMIS) coarsening on G = S U S^T."""
    n = S.shape[0]
    ST = S.T.tocsr()
    st_deg = np.diff(ST.indptr).astype(np.float64)

    G = (S + ST).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    G.data[:] = 1
    G_coo = G.tocoo()
    g_rows = G_coo.row
    g_cols = G_coo.col
    g_deg = np.diff(G.indptr)

    rng = np.random.default_rng(seed + n)
    w = st_deg + rng.uniform(0.01, 0.99, size=n)

    state = np.zeros(n, dtype=np.int8)
    state[g_deg == 0] = -1

    while True:
        u_mask = state == 0
        if not np.any(u_mask):
            break
        w_active = np.where(u_mask, w, -1.0)
        max_nbr = np.full(n, -1.0, dtype=np.float64)
        if len(g_rows) > 0:
            np.maximum.at(max_nbr, g_rows, w_active[g_cols])
        new_c = u_mask & (w > max_nbr)
        if not np.any(new_c):
            idx = int(np.argmax(w_active))
            new_c[idx] = True
        state[new_c] = 1
        adj_c = (G @ new_c.astype(np.int8)) > 0
        state[u_mask & (~new_c) & adj_c] = -1

    is_c = state == 1
    n_c = int(np.count_nonzero(is_c))
    if n_c == 0 or n_c >= n:
        is_c = np.zeros(n, dtype=bool)
        is_c[::2] = True
    return is_c


def coarsen_cr_gs(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    theta_cr: float = 0.55,
    nu_cr: int = 4,
    rcm: np.ndarray | None = None,
    seed: int = 303,
) -> np.ndarray:
    """Multi-stage Compatible Relaxation C/F coarsening with strong-RCM GS F-relaxation."""
    n = A.shape[0]
    deg = np.diff(A.indptr) - 1
    med_deg = float(np.median(deg)) if n > 0 else 0.0
    is_c = (deg > 4.0 * med_deg) & (deg >= 16)

    G = (S + S.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    G.data[:] = 1
    G_coo = G.tocoo()
    g_rows = G_coo.row
    g_cols = G_coo.col
    g_deg = np.diff(G.indptr).astype(np.float64)

    if rcm is None:
        rcm = strong_rcm(A)

    rng = np.random.default_rng(seed + n)
    jitter = rng.uniform(0.01, 0.99, size=n)

    for _stage in range(8):
        n_c = int(np.count_nonzero(is_c))
        if n_c >= int(0.65 * n):
            break
        f_nodes = rcm[~is_c[rcm]]
        n_f = len(f_nodes)
        if n_f == 0:
            break

        A_ff = A[f_nodes, :][:, f_nodes].tocsr()
        L_ff = sp.tril(A_ff, format='csr')
        L_ff.sort_indices()
        e = np.ones(n_f, dtype=np.float64)
        e_prev = e
        for _ in range(nu_cr):
            e_prev = e
            e = e - spla.spsolve_triangular(L_ff, A_ff @ e, lower=True)

        norm_prev = float(np.linalg.norm(e_prev))
        norm_cur = float(np.linalg.norm(e))
        rho = norm_cur / max(norm_prev, 1e-30)

        if n_c > 0 and (norm_prev <= 1e-30 or rho <= theta_cr):
            break

        e_abs = np.abs(e)
        e_max = float(e_abs.max()) if n_f > 0 else 0.0
        if e_max <= 1e-30:
            if n_c > 0:
                break
            u_nodes = f_nodes
            e_u_norm = np.ones(n_f, dtype=np.float64)
        else:
            thr = (1.0 - theta_cr) * e_max
            slow_mask = e_abs >= thr
            if not np.any(slow_mask):
                break
            u_nodes = f_nodes[slow_mask]
            e_u_norm = e_abs[slow_mask] / e_max

        state = np.full(n, -1, dtype=np.int8)
        state[u_nodes] = 0
        w = np.full(n, -1.0, dtype=np.float64)
        w[u_nodes] = 10.0 * e_u_norm + g_deg[u_nodes] + jitter[u_nodes]

        added_any = False
        while True:
            u_mask = state == 0
            if not np.any(u_mask):
                break
            w_act = np.where(u_mask, w, -1.0)
            max_nbr = np.full(n, -1.0, dtype=np.float64)
            if len(g_rows) > 0:
                np.maximum.at(max_nbr, g_rows, w_act[g_cols])
            new_c = u_mask & (w > max_nbr)
            if not np.any(new_c):
                idx = int(np.argmax(w_act))
                new_c[idx] = True
            state[new_c] = 1
            is_c[new_c] = True
            added_any = True
            adj = (G @ new_c.astype(np.int8)) > 0
            state[u_mask & (~new_c) & adj] = -1

        if not added_any:
            break

    n_c = int(np.count_nonzero(is_c))
    if n_c == 0 or n_c >= n:
        is_c = np.zeros(n, dtype=bool)
        is_c[::2] = True
    return is_c


# ============================================================================
# 4. Extended+i Distance-2 Interpolation, Truncation & Chebyshev EM
# ============================================================================


def truncate_prolongator_cf(
    P: sp.csr_matrix,
    is_c: np.ndarray,
    tau_tr: float = 0.10,
    p_max: int = 5,
) -> sp.csr_matrix:
    P = P.tocsr()
    n, n_c = P.shape
    indptr, indices, data = P.indptr, P.indices, P.data

    out_indptr = np.zeros(n + 1, dtype=np.int32)
    out_cols: list[int] = []
    out_vals: list[float] = []

    for i in range(n):
        s, e = int(indptr[i]), int(indptr[i + 1])
        length = e - s
        if length == 0:
            out_indptr[i + 1] = len(out_cols)
            continue
        if is_c[i] or length == 1:
            for k in range(s, e):
                out_cols.append(int(indices[k]))
                out_vals.append(float(data[k]))
            out_indptr[i + 1] = len(out_cols)
            continue

        row_c = indices[s:e]
        row_v = data[s:e]
        orig_sum = float(np.sum(row_v))
        abs_v = np.abs(row_v)
        max_abs = float(abs_v.max())
        if max_abs <= 0.0:
            out_indptr[i + 1] = len(out_cols)
            continue

        if tau_tr > 0.0:
            keep = np.flatnonzero(abs_v >= tau_tr * max_abs)
            if len(keep) == 0:
                keep = np.array([int(np.argmax(abs_v))], dtype=np.int32)
        else:
            keep = np.arange(length, dtype=np.int32)

        if len(keep) > p_max:
            sub_order = np.argsort(-abs_v[keep])[:p_max]
            keep = keep[sub_order]

        kept_c = row_c[keep]
        kept_v = row_v[keep].astype(np.float64, copy=True)
        new_sum = float(np.sum(kept_v))
        if abs(new_sum) > 1e-14 and abs(orig_sum) > 1e-14:
            kept_v *= orig_sum / new_sum

        for c_id, val in zip(kept_c.tolist(), kept_v.tolist()):
            out_cols.append(c_id)
            out_vals.append(val)
        out_indptr[i + 1] = len(out_cols)

    out = sp.csr_matrix(
        (np.asarray(out_vals, dtype=np.float64), np.asarray(out_cols, dtype=np.int32), out_indptr),
        shape=(n, n_c),
    )
    return canonicalize_csr(out)


def build_exti_prolongator(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    is_c: np.ndarray,
    tau_tr: float = 0.10,
    p_max: int = 5,
) -> sp.csr_matrix:
    """Extended+i distance-2 interpolation (De Sterck, Falgout, Nolting & Yang, NLAA 2008)."""
    n = A.shape[0]
    c_nodes = np.flatnonzero(is_c)
    n_c = len(c_nodes)
    c_map = np.full(n, -1, dtype=np.int32)
    c_map[c_nodes] = np.arange(n_c, dtype=np.int32)

    diag = A.diagonal()
    A_indptr, A_indices, A_data = A.indptr, A.indices, A.data
    S_indptr, S_indices = S.indptr, S.indices

    rows_A = np.repeat(np.arange(n, dtype=np.int32), np.diff(A_indptr))
    cols_A = A_indices
    vals_A = A_data
    neg_c_mask = (rows_A != cols_A) & (vals_A < 0.0) & is_c[cols_A]
    AN_C = sp.csr_matrix(
        (vals_A[neg_c_mask], (rows_A[neg_c_mask], c_map[cols_A[neg_c_mask]])),
        shape=(n, n_c),
        dtype=np.float64,
    )
    AN_C.sort_indices()
    ANC_indptr, ANC_indices, ANC_data = AN_C.indptr, AN_C.indices, AN_C.data

    rows_S = np.repeat(np.arange(n, dtype=np.int32), np.diff(S_indptr))
    cols_S = S_indices
    sc_mask = is_c[cols_S]
    S_C = sp.csr_matrix(
        (np.ones(int(np.count_nonzero(sc_mask)), dtype=np.int8), (rows_S[sc_mask], c_map[cols_S[sc_mask]])),
        shape=(n, n_c),
    )
    S_C.sort_indices()
    SC_indptr, SC_indices = S_C.indptr, S_C.indices

    strong_stamp = np.zeros(n, dtype=np.int32)
    chat_stamp = np.zeros(n_c, dtype=np.int32)
    acc = np.zeros(n_c, dtype=np.float64)

    out_indptr = np.zeros(n + 1, dtype=np.int32)
    out_cols: list[int] = []
    out_vals: list[float] = []

    stamp_s = 0
    stamp_c = 0

    for i in range(n):
        if is_c[i]:
            out_cols.append(int(c_map[i]))
            out_vals.append(1.0)
            out_indptr[i + 1] = len(out_cols)
            continue

        stamp_s += 1
        s0, s1 = int(S_indptr[i]), int(S_indptr[i + 1])
        for idx in range(s0, s1):
            strong_stamp[S_indices[idx]] = stamp_s

        stamp_c += 1
        chat_list: list[int] = []
        sc0, sc1 = int(SC_indptr[i]), int(SC_indptr[i + 1])
        for idx in range(sc0, sc1):
            c_id = int(SC_indices[idx])
            if chat_stamp[c_id] != stamp_c:
                chat_stamp[c_id] = stamp_c
                acc[c_id] = 0.0
                chat_list.append(c_id)

        a_ii_tilde = float(diag[i])
        ds_nodes: list[int] = []
        ds_vals: list[float] = []
        a0, a1 = int(A_indptr[i]), int(A_indptr[i + 1])
        for idx in range(a0, a1):
            j = int(A_indices[idx])
            if j == i:
                continue
            val = float(A_data[idx])
            if strong_stamp[j] == stamp_s:
                if is_c[j]:
                    acc[c_map[j]] += val
                else:
                    ds_nodes.append(j)
                    ds_vals.append(val)
                    kc0, kc1 = int(SC_indptr[j]), int(SC_indptr[j + 1])
                    for kidx in range(kc0, kc1):
                        c_id = int(SC_indices[kidx])
                        if chat_stamp[c_id] != stamp_c:
                            chat_stamp[c_id] = stamp_c
                            acc[c_id] = 0.0
                            chat_list.append(c_id)
            else:
                a_ii_tilde += val

        if not chat_list:
            nc0, nc1 = int(ANC_indptr[i]), int(ANC_indptr[i + 1])
            if nc1 > nc0:
                sum_neg_c = 0.0
                fb_cols: list[int] = []
                fb_vals: list[float] = []
                for idx in range(nc0, nc1):
                    c_id = int(ANC_indices[idx])
                    v = float(ANC_data[idx])
                    fb_cols.append(c_id)
                    fb_vals.append(-v)
                    sum_neg_c += -v
                denom = float(np.sum(A_data[a0:a1])) + sum_neg_c
                if denom <= 1e-14 * float(diag[i]):
                    denom = max(float(diag[i]), sum_neg_c)
                if denom > 0.0:
                    inv_d = 1.0 / denom
                    w_arr = np.asarray(fb_vals, dtype=np.float64) * inv_d
                    c_arr = np.asarray(fb_cols, dtype=np.int32)
                    if len(c_arr) > p_max:
                        orig_sum = float(np.sum(w_arr))
                        top = np.argsort(-np.abs(w_arr))[:p_max]
                        c_arr = c_arr[top]
                        w_arr = w_arr[top]
                        ns = float(np.sum(w_arr))
                        if abs(ns) > 1e-14:
                            w_arr *= orig_sum / ns
                    for c_id, wv in zip(c_arr.tolist(), w_arr.tolist()):
                        out_cols.append(c_id)
                        out_vals.append(wv)
            out_indptr[i + 1] = len(out_cols)
            continue

        for k, a_ik in zip(ds_nodes, ds_vals):
            sigma_k = a_ik
            kc0, kc1 = int(ANC_indptr[k]), int(ANC_indptr[k + 1])
            for idx in range(kc0, kc1):
                c_id = int(ANC_indices[idx])
                if chat_stamp[c_id] == stamp_c:
                    sigma_k += float(ANC_data[idx])
            if sigma_k >= -1e-30:
                a_ii_tilde += a_ik
                continue
            fac = a_ik / sigma_k
            a_ii_tilde += fac * a_ik
            for idx in range(kc0, kc1):
                c_id = int(ANC_indices[idx])
                if chat_stamp[c_id] == stamp_c:
                    acc[c_id] += fac * float(ANC_data[idx])

        sum_neg_acc = 0.0
        for c_id in chat_list:
            sum_neg_acc -= acc[c_id]
        if a_ii_tilde <= 1e-12 * float(diag[i]):
            a_ii_tilde = max(float(diag[i]), abs(sum_neg_acc), 1e-30)

        inv_diag = -1.0 / a_ii_tilde
        if len(chat_list) == 1:
            c_id = chat_list[0]
            wv = acc[c_id] * inv_diag
            if wv != 0.0:
                out_cols.append(c_id)
                out_vals.append(wv)
        else:
            c_arr = np.asarray(chat_list, dtype=np.int32)
            w_arr = np.array([acc[c_id] * inv_diag for c_id in chat_list], dtype=np.float64)
            orig_sum = float(np.sum(w_arr))
            abs_w = np.abs(w_arr)
            max_abs = float(abs_w.max())
            if max_abs > 0.0:
                if tau_tr > 0.0:
                    keep = np.flatnonzero(abs_w >= tau_tr * max_abs)
                    if len(keep) == 0:
                        keep = np.array([int(np.argmax(abs_w))], dtype=np.int32)
                else:
                    keep = np.arange(len(c_arr), dtype=np.int32)
                if len(keep) > p_max:
                    sub = np.argsort(-abs_w[keep])[:p_max]
                    keep = keep[sub]
                c_arr = c_arr[keep]
                w_arr = w_arr[keep]
                new_sum = float(np.sum(w_arr))
                if abs(new_sum) > 1e-14 and abs(orig_sum) > 1e-14:
                    w_arr *= orig_sum / new_sum
                for c_id, wv in zip(c_arr.tolist(), w_arr.tolist()):
                    if wv != 0.0:
                        out_cols.append(c_id)
                        out_vals.append(wv)

        out_indptr[i + 1] = len(out_cols)

    P = sp.csr_matrix(
        (np.asarray(out_vals, dtype=np.float64), np.asarray(out_cols, dtype=np.int32), out_indptr),
        shape=(n, n_c),
    )
    return canonicalize_csr(P)


def energy_minimize_prolongator(
    A: sp.csr_matrix,
    P0: sp.csr_matrix,
    m_steps: int = 5,
    seed: int = 7777,
) -> sp.csr_matrix:
    """Chebyshev-accelerated constrained energy minimization of 0.5*tr(P^T A P) on fixed pattern N."""
    P = canonicalize_csr(P0)
    n, n_c = P.shape
    nnz = P.nnz
    if nnz == 0 or m_steps <= 0:
        return P

    indptr = P.indptr
    row_nnz = np.diff(indptr)
    if np.all(row_nnz <= 1):
        return P

    diag = A.diagonal()
    inv_diag = np.where(diag > 1e-30, 1.0 / diag, 0.0)

    rho = estimate_rho_dinv_a(A, n_steps=20, seed=seed)
    rho_hat = 1.05 * rho
    a_lo = 0.20 * rho_hat
    b_hi = 1.02 * rho_hat
    theta = (2.0 * np.arange(m_steps, dtype=np.float64) + 1.0) * math.pi / (2.0 * m_steps)
    roots = 0.5 * (a_lo + b_hi) + 0.5 * (b_hi - a_lo) * np.cos(theta)
    omegas = 1.0 / roots
    if m_steps == 5:
        omegas = omegas[[0, 4, 2, 1, 3]]
    elif m_steps == 10:
        omegas = omegas[[0, 9, 4, 5, 2, 7, 1, 8, 3, 6]]

    p_rows = np.repeat(np.arange(n, dtype=np.int32), row_nnz)
    p_cols = P.indices
    inv_row_nnz = np.where(row_nnz > 0, 1.0 / np.maximum(row_nnz, 1), 0.0)
    active_row_scale = np.where(row_nnz >= 2, inv_diag, 0.0)

    cur_data = P.data.copy()
    best_data = cur_data.copy()

    def _sample_ap(pdata: np.ndarray) -> np.ndarray:
        P_tmp = sp.csr_matrix((pdata, p_cols, indptr), shape=(n, n_c), copy=False)
        AP = (A @ P_tmp).tocsr()
        return np.asarray(AP[p_rows, p_cols], dtype=np.float64).ravel()

    g0 = _sample_ap(cur_data)
    e0 = float(np.dot(cur_data, g0))
    if not math.isfinite(e0) or e0 <= 0.0:
        return P

    g = g0
    for step_idx, omega in enumerate(omegas):
        row_sums = np.bincount(p_rows, weights=g, minlength=n)
        row_means = row_sums * inv_row_nnz
        g_tan = g - row_means[p_rows]
        cur_data = cur_data - (omega * active_row_scale[p_rows]) * g_tan
        if step_idx + 1 < m_steps:
            g = _sample_ap(cur_data)

    g_fin = _sample_ap(cur_data)
    e_fin = float(np.dot(cur_data, g_fin))
    if math.isfinite(e_fin) and np.all(np.isfinite(cur_data)) and e_fin <= e0 * (1.0 + 1e-10):
        best_data = cur_data

    P_out = sp.csr_matrix((best_data, p_cols.copy(), indptr.copy()), shape=(n, n_c))
    return canonicalize_csr(P_out)


# ============================================================================
# 5. Exact Independent Set Schur Elimination & Filtered-Matrix SA-AMG
# ============================================================================


def try_exact_elimination(
    A: sp.csr_matrix,
    d_max: int,
    rho_fill: float,
    gamma_max: float,
    n_coarse_max: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray] | None:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    deg = np.diff(indptr) - 1

    cand = np.flatnonzero(deg <= d_max)
    if len(cand) < int(0.15 * n):
        return None
    order = cand[np.argsort(deg[cand], kind='mergesort')]

    state = np.zeros(n, dtype=np.int8)
    f_count = 0
    for u_np in order:
        u = int(u_np)
        if state[u] != 0:
            continue
        state[u] = 1
        f_count += 1
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v != u and state[v] == 0:
                state[v] = 2

    if f_count < int(0.15 * n) or f_count >= n:
        return None

    is_f = state == 1
    is_c = ~is_f
    c_nodes = np.flatnonzero(is_c)
    n_c = len(c_nodes)
    if n_c < 1:
        return None

    c_map = np.full(n, -1, dtype=np.int32)
    c_map[c_nodes] = np.arange(n_c, dtype=np.int32)

    diag = A.diagonal()
    rows_A = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    cols_A = indices
    fc_mask = is_f[rows_A] & is_c[cols_A]
    r_fc = rows_A[fc_mask]
    c_fc = c_map[cols_A[fc_mask]]
    v_fc = -data[fc_mask] / diag[r_fc]

    r_all = np.concatenate([r_fc, c_nodes.astype(np.int32)])
    c_all = np.concatenate([c_fc, np.arange(n_c, dtype=np.int32)])
    v_all = np.concatenate([v_fc, np.ones(n_c, dtype=np.float64)])

    P0 = canonicalize_csr(sp.csr_matrix((v_all, (r_all, c_all)), shape=(n, n_c)))
    A1 = symmetrize_galerkin(P0, A)

    if not np.all(A1.diagonal() > 0.0):
        return None

    fill_ratio = float(A1.nnz) / float(A.nnz)
    if fill_ratio > rho_fill:
        return None

    if n_c <= n_coarse_max:
        est_work = 3.0 + 2.0 * float(P0.nnz) / float(A.nnz) + float(n_c * n_c) / float(A.nnz)
    else:
        est_work = 3.0 + 2.0 * float(P0.nnz) / float(A.nnz) + 5.0 * fill_ratio
    if est_work > gamma_max:
        return None

    return P0, A1, is_c


def safe_truncate_sa_prolongator(P: sp.csr_matrix, own_col: np.ndarray, max_per_row: int) -> sp.csr_matrix:
    P = P.tocsr()
    n, nc = P.shape
    indptr, indices, data = P.indptr, P.indices, P.data
    out_indptr = np.zeros(n + 1, dtype=np.int32)
    out_cols: list[int] = []
    out_vals: list[float] = []

    for u in range(n):
        s, e = int(indptr[u]), int(indptr[u + 1])
        length = e - s
        if length <= max_per_row:
            for k in range(s, e):
                out_cols.append(int(indices[k]))
                out_vals.append(float(data[k]))
            out_indptr[u + 1] = len(out_cols)
            continue
        c_row = indices[s:e]
        d_row = data[s:e]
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
        d_arr = np.asarray(picked_d, dtype=np.float64)
        new_sum = float(np.sum(d_arr))
        if abs(new_sum) > 1e-14 and abs(orig_sum) > 1e-14:
            d_arr *= orig_sum / new_sum
        for c_id, val in zip(picked_c, d_arr.tolist()):
            out_cols.append(c_id)
            out_vals.append(val)
        out_indptr[u + 1] = len(out_cols)

    out = sp.csr_matrix(
        (np.asarray(out_vals, dtype=np.float64), np.asarray(out_cols, dtype=np.int32), out_indptr),
        shape=(n, nc),
    )
    return canonicalize_csr(out)


def sa_mis_aggregate(A: sp.csr_matrix, S: sp.csr_matrix, max_agg: int = 6) -> tuple[sp.csr_matrix, np.ndarray]:
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-30)
    sqrt_d = np.sqrt(diag)

    deg_a = np.diff(A.indptr) - 1
    med_deg = float(np.median(deg_a)) if n > 0 else 0.0
    hub_thr = max(16.0, 4.0 * med_deg)
    is_hub = deg_a >= hub_thr

    A_S = A.multiply(S.tocsr()).tocsr()
    A_S.sort_indices()
    s_indptr, s_indices, s_data = A_S.indptr, A_S.indices, A_S.data
    s_deg = np.diff(s_indptr)

    order = np.argsort(s_deg, kind='mergesort')
    agg = -np.ones(n, dtype=np.int32)
    agg_size: list[int] = []
    agg_is_hub: list[bool] = []
    n_c = 0

    for u in np.flatnonzero(is_hub):
        agg[int(u)] = n_c
        agg_size.append(1)
        agg_is_hub.append(True)
        n_c += 1

    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        blocked = False
        cands: list[tuple[float, int]] = []
        su = float(sqrt_d[u])
        for k in range(s0, s1):
            v = int(s_indices[k])
            if v == u or is_hub[v]:
                continue
            if agg[v] >= 0:
                blocked = True
                break
            sc = (-float(s_data[k])) / (su * float(sqrt_d[v]))
            cands.append((sc, v))
        if blocked:
            continue
        a_id = n_c
        agg[u] = a_id
        sz = 1
        if len(cands) > max_agg - 1:
            cands.sort(key=lambda x: -x[0])
            cands = cands[: max_agg - 1]
        for _, v in cands:
            agg[v] = a_id
            sz += 1
        agg_size.append(sz)
        agg_is_hub.append(False)
        n_c += 1

    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        best_a = -1
        best_sc = -1.0
        su = float(sqrt_d[u])
        for k in range(s0, s1):
            v = int(s_indices[k])
            if v == u:
                continue
            av = int(agg[v])
            if av >= 0 and (not agg_is_hub[av]) and agg_size[av] < max_agg:
                sc = (-float(s_data[k])) / (su * float(sqrt_d[v]))
                if sc > best_sc:
                    best_sc = sc
                    best_a = av
        if best_a >= 0:
            agg[u] = best_a
            agg_size[best_a] += 1

    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        a_id = n_c
        agg[u] = a_id
        sz = 1
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        cands2: list[tuple[float, int]] = []
        su = float(sqrt_d[u])
        for k in range(s0, s1):
            v = int(s_indices[k])
            if v != u and agg[v] < 0:
                sc = (-float(s_data[k])) / (su * float(sqrt_d[v]))
                cands2.append((sc, v))
        if len(cands2) > max_agg - 1:
            cands2.sort(key=lambda x: -x[0])
            cands2 = cands2[: max_agg - 1]
        for _, v in cands2:
            agg[v] = a_id
            sz += 1
        agg_size.append(sz)
        agg_is_hub.append(False)
        n_c += 1

    if n_c > int(0.65 * n):
        A_indptr, A_indices, A_data = A.indptr, A.indices, A.data
        for u_np in order:
            u = int(u_np)
            au = int(agg[u])
            if agg_is_hub[au] or agg_size[au] > 1:
                continue
            best_a = -1
            best_sc = -1.0
            su = float(sqrt_d[u])
            for k in range(A_indptr[u], A_indptr[u + 1]):
                v = int(A_indices[k])
                if v == u:
                    continue
                av = int(agg[v])
                if av == au or agg_is_hub[av] or agg_size[av] >= max_agg:
                    continue
                w = -float(A_data[k])
                if w > 0.0:
                    sc = w / (su * float(sqrt_d[v]))
                    if sc > best_sc:
                        best_sc = sc
                        best_a = av
            if best_a >= 0:
                agg[u] = best_a
                agg_size[au] -= 1
                agg_size[best_a] += 1

    uniq, inv = np.unique(agg, return_inverse=True)
    n_c = len(uniq)
    if n_c >= n:
        inv = np.arange(n, dtype=np.int32) // 2
        n_c = int(inv.max()) + 1

    own_col = inv.astype(np.int32, copy=False)
    P0 = canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), own_col)), shape=(n, n_c))
    )
    return P0, own_col


def build_filtered_matrix(A: sp.csr_matrix, S: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    diag = A.diagonal()
    row_sum_A = np.asarray(A.sum(axis=1)).ravel()

    A_off = A.copy()
    A_off.setdiag(0.0)
    A_off.eliminate_zeros()
    AF_off = A_off.multiply(S).tocsr()
    AF_off.eliminate_zeros()

    sum_strong_off = np.asarray(AF_off.sum(axis=1)).ravel()
    d_F = row_sum_A - sum_strong_off

    s_nnz = np.diff(AF_off.indptr)
    active = (s_nnz > 0) & (d_F > 1e-12 * np.maximum(diag, 1e-30))
    d_F_safe = np.where(active, d_F, diag)
    inv_dF = np.where(active, 1.0 / d_F_safe, 0.0)

    if not np.all(active):
        mask_diag = sp.diags(active.astype(np.float64), format='csr')
        AF_off = (mask_diag @ AF_off).tocsr()

    A_F = (AF_off + sp.diags(d_F_safe, format='csr')).tocsr()
    A_F.sort_indices()
    return A_F, inv_dF


def filtered_jacobi_smooth_P(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    P0: sp.csr_matrix,
    own_col: np.ndarray,
    max_row: int,
    seed: int = 7777,
    passes: int = 1,
) -> sp.csr_matrix:
    if max_row <= 1:
        return P0
    A_F, inv_dF = build_filtered_matrix(A, S)
    rho_f = estimate_rho_dinv_a(A_F, n_steps=20, seed=seed)
    omega = 4.0 / (3.0 * max(rho_f, 1.0))
    D_om = sp.diags(omega * inv_dF, format='csr')
    P = P0
    for _ in range(max(int(passes), 1)):
        P = (P - D_om @ (A_F @ P)).tocsr()
    return safe_truncate_sa_prolongator(P, own_col, max_per_row=max_row)


# ============================================================================
# 6. Cycle Scheduling & Safety Fallback
# ============================================================================


def schedule_cycle(
    A_list: list[sp.csr_matrix],
    P_list: list[sp.csr_matrix],
    gamma_max: float,
    strategy: str = 'w_fine_then_sweeps',
    is_exact_elim: list[bool] | None = None,
    max_nu: int = 4,
) -> tuple[list[int], list[int]]:
    L = len(P_list)
    gammas = [1] * L
    nus = [1] * L
    if is_exact_elim is None:
        is_exact_elim = [False] * L

    def _fits() -> bool:
        return work_ratio(A_list, P_list, nus, gammas) <= gamma_max - 1e-9

    if strategy == 'sweeps_fine_then_w':
        for lv in range(L):
            if not is_exact_elim[lv]:
                nus[lv] = 2
                if not _fits():
                    nus[lv] = 1
                break
        for lv in range(1, L - 1):
            gammas[lv] = 2
            if not _fits():
                gammas[lv] = 1
        if L >= 2:
            gammas[0] = 2
            if not _fits():
                gammas[0] = 1
        for target_nu in range(2, max_nu + 1):
            for lv in range(L):
                if is_exact_elim[lv] or nus[lv] >= target_nu:
                    continue
                prev = nus[lv]
                nus[lv] = target_nu
                if not _fits():
                    nus[lv] = prev
    else:
        for lv in range(1, L - 1):
            gammas[lv] = 2
            if not _fits():
                gammas[lv] = 1
        if L >= 2:
            gammas[0] = 2
            if not _fits():
                gammas[0] = 1
        for target_nu in range(2, max_nu + 1):
            for lv in range(L):
                if is_exact_elim[lv]:
                    continue
                prev = nus[lv]
                nus[lv] = target_nu
                if not _fits():
                    nus[lv] = prev

    return nus, gammas


def _pairwise_pass(A: sp.csr_matrix, theta: float = 0.25, quality_metric: bool = True) -> sp.csr_matrix:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = np.maximum(A.diagonal(), 1e-30)
    _, _, _, max_off = _neg_offdiag_coo(A)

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
    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        thr_u = theta * max_off[u]
        best_v = -1
        best_score = -1.0
        du = float(diag[u])
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u or agg[v] >= 0:
                continue
            w = -float(data[k])
            if w <= 0.0 or (w < thr_u and w < theta * max_off[v]):
                continue
            sc = (w / math.sqrt(du * float(diag[v]))) if quality_metric else w
            if sc > best_score:
                best_score = sc
                best_v = v
        agg[u] = n_c
        if best_v >= 0:
            agg[best_v] = n_c
        n_c += 1

    if n_c >= n:
        agg = np.arange(n, dtype=np.int32) // 2
        n_c = int(agg.max()) + 1

    return canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), agg)), shape=(n, n_c))
    )


def _double_pairwise(A: sp.csr_matrix, n_coarse_max: int, theta: float = 0.25, quality_metric: bool = True) -> sp.csr_matrix:
    P1 = _pairwise_pass(A, theta=theta, quality_metric=quality_metric)
    if P1.shape[1] <= n_coarse_max:
        return P1
    A1 = symmetrize_galerkin(P1, A)
    P2 = _pairwise_pass(A1, theta=theta, quality_metric=quality_metric)
    return canonicalize_csr((P1 @ P2).tocsr())


def _safety_fallback(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    omega: float = 1.15,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    A = canonicalize_csr(A0)
    A_list = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
        A_next = symmetrize_galerkin(P, A)
        perms.append(strong_rcm(A))
        P_list.append(P)
        A_list.append(A_next)
        A = A_next

    if work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) <= gamma_max - 1e-9:
        nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy='w_fine_then_sweeps')
        metas = [
            {'smoother': 'ssor', 'nu': int(nu), 'omega': float(omega), 'gamma': int(g)}
            for nu, g in zip(nus, gammas)
        ]
        return P_list, metas, perms

    A = canonicalize_csr(A0)
    P_list = []
    perms = []
    lv = 0
    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=False)
        if lv == 0 and P.shape[1] > n_coarse_max:
            A_tmp = symmetrize_galerkin(P, A)
            P = canonicalize_csr((P @ _pairwise_pass(A_tmp, theta=0.25, quality_metric=False)).tocsr())
        A_next = symmetrize_galerkin(P, A)
        P_list.append(P)
        perms.append(None)
        A = A_next
        lv += 1
    metas = [{'smoother': 'l1_jacobi', 'nu': 1, 'gamma': 1} for _ in P_list]
    return P_list, metas, perms


# ============================================================================
# 7. Hierarchy Builders for the 8 Members of #35 Port8_Full
# ============================================================================


@dataclass
class CFConfig:
    coarsening: str
    theta: float = 0.25
    tau_tr: float = 0.10
    use_em: bool = True
    em_steps: int = 5
    p_max_lean: int = 3
    p_max_std: int = 5
    agg2_lv0: bool = False
    elim_dmax: int | None = None
    elim_rho_fill: float = 1.05
    omega_ssor: float = 1.00
    ordering: str = 'cf_strong_rcm'
    schedule: str = 'w_fine_then_sweeps'


def _cf_hierarchy_base(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: CFConfig,
    precomputed_elim: tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray] | None = None,
    elim_checked: bool = False,
) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix], list[np.ndarray | None], list[bool], bool]:
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = cfg.p_max_lean if is_lean else cfg.p_max_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    is_exact_elim: list[bool] = []
    work_so_far = 0.0
    lv = 0

    def _coarsen_step(Mat: sp.csr_matrix, lvl: int) -> tuple[sp.csr_matrix, np.ndarray]:
        S = classical_soc_graph(Mat, cfg.theta)
        if cfg.coarsening == 'rs1':
            is_c = coarsen_rs1(S)
        else:
            is_c = coarsen_pmis(S, seed=101 + 31 * lvl)
        return S, is_c

    def _build_agg2_lv0(Mat: sp.csr_matrix, p_max_cur: int) -> tuple[sp.csr_matrix, np.ndarray]:
        S1, is_c1 = _coarsen_step(Mat, 0)
        P1 = build_exti_prolongator(Mat, S1, is_c1, tau_tr=cfg.tau_tr, p_max=p_max_cur)
        if P1.shape[1] <= n_coarse_max:
            return P1, is_c1
        A_mid = symmetrize_galerkin(P1, Mat)
        if not np.all(A_mid.diagonal() > 0.0):
            return P1, is_c1
        S2, is_c2 = _coarsen_step(A_mid, 100)
        P2 = build_exti_prolongator(A_mid, S2, is_c2, tau_tr=cfg.tau_tr, p_max=p_max_cur)
        c1_nodes = np.flatnonzero(is_c1)
        is_c_comb = np.zeros(Mat.shape[0], dtype=bool)
        is_c_comb[c1_nodes[is_c2]] = True
        P_raw = canonicalize_csr((P1 @ P2).tocsr())
        P_tr = truncate_prolongator_cf(P_raw, is_c_comb, tau_tr=cfg.tau_tr, p_max=p_max_cur)
        return P_tr, is_c_comb

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        if lv == 0 and cfg.elim_dmax is not None:
            elim = precomputed_elim if elim_checked else try_exact_elimination(
                A,
                d_max=cfg.elim_dmax,
                rho_fill=cfg.elim_rho_fill,
                gamma_max=gamma_max,
                n_coarse_max=n_coarse_max,
            )
            if elim is not None:
                P_el, A_next, is_c_el = elim
                perms.append(cf_strong_rcm(A, is_c_el))
                P_list.append(P_el)
                A_list.append(A_next)
                is_exact_elim.append(True)
                work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_el.nnz)
                A = A_next
                lv += 1
                continue

        if lv == 0 and cfg.agg2_lv0:
            P_raw, is_c = _build_agg2_lv0(A, p_max_base)
            P_cand = (
                energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=7777)
                if (cfg.use_em and p_max_base >= 2)
                else P_raw
            )
        else:
            S_cur, is_c = _coarsen_step(A, lv)
            P_raw = build_exti_prolongator(A, S_cur, is_c, tau_tr=cfg.tau_tr, p_max=p_max_base)
            P_cand = (
                energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=7777 + 17 * lv)
                if (cfg.use_em and p_max_base >= 2)
                else P_raw
            )

        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for pm_try in [pm for pm in (7, 6, 5, 4, 3, 2, 1) if pm < p_max_base]:
                P_try = truncate_prolongator_cf(P_raw, is_c, tau_tr=cfg.tau_tr, p_max=pm_try)
                if cfg.use_em and pm_try >= 2:
                    P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=7777 + 17 * lv)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp
                is_c = None

        if is_c is not None and cfg.ordering == 'cf_strong_rcm':
            perms.append(cf_strong_rcm(A, is_c))
        else:
            perms.append(strong_rcm(A))

        P_list.append(P_cand)
        A_list.append(A_next)
        is_exact_elim.append(False)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    ok = (
        len(P_list) > 0
        and A_list[-1].shape[0] <= n_coarse_max
        and _check_spd_coarse(A_list[-1])
        and work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) <= gamma_max - 1e-9
    )
    return A_list, P_list, perms, is_exact_elim, ok


def build_sa_em_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    smooth_passes: int = 1,
    max_row_lean: int = 3,
    max_row_std: int = 5,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Filtered-matrix SA-AMG (theta=0.08, max_agg=6) + 1/2-pass Jacobi + EM (m=5) + SSOR 1.15."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = max_row_lean if is_lean else max_row_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = symmetric_sa_soc_graph(A, 0.08)
        P0, own_col = sa_mis_aggregate(A, S, max_agg=6)
        P_raw = filtered_jacobi_smooth_P(
            A, S, P0, own_col, max_row=mr_base, seed=7777 + 23 * lv, passes=smooth_passes
        )
        P_cand = energy_minimize_prolongator(A, P_raw, m_steps=5, seed=8888 + 23 * lv)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for mr_try in [mr for mr in (6, 5, 4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_try = safe_truncate_sa_prolongator(P_raw, own_col, max_per_row=mr_try)
                    P_try = energy_minimize_prolongator(A, P_try, m_steps=5, seed=8888 + 23 * lv)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp

        perms.append(strong_rcm(A))
        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=1.15)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy='w_fine_then_sweeps', max_nu=4)
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': 1.15, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


def _ssor_relaxed_test_vectors(
    A: sp.csr_matrix,
    perm: np.ndarray,
    K: int,
    nu: int,
    include_const: bool = False,
    seed: int = 17,
) -> np.ndarray:
    """Generate K smooth test vectors via nu sweeps of strong_rcm-ordered SSOR on A x = 0."""
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    if include_const and K >= 1:
        X0 = np.empty((n, K), dtype=np.float64)
        if K > 1:
            X0[:, : K - 1] = rng.standard_normal((n, K - 1))
        X0[:, K - 1] = 1.0
    else:
        X0 = rng.standard_normal((n, K))

    P_ord = sp.csr_matrix(
        (np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), perm)),
        shape=(n, n),
    )
    Ao = canonicalize_csr(P_ord @ A @ P_ord.T)
    L = sp.tril(Ao, format='csr')
    L.sort_indices()
    U = L.T.tocsr()
    U.sort_indices()

    Xo = X0[perm].copy()
    for _ in range(nu):
        Xo = Xo + spla.spsolve_triangular(L, -(Ao @ Xo), lower=True)
        Xo = Xo + spla.spsolve_triangular(U, -(Ao @ Xo), lower=False)

    X = np.empty_like(Xo)
    X[perm] = Xo
    nrms = np.linalg.norm(X, axis=0, keepdims=True)
    return X / np.maximum(nrms, 1e-15)


def lamg_affinity_aggregate(
    A: sp.csr_matrix,
    X: np.ndarray,
    tau_soc: float = 0.08,
    max_agg: int = 4,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Hub-protected cosine-squared test-vector affinity aggregation (Livne & Brandt 2012)."""
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    x_norm_sq = np.sum(X * X, axis=1) + 1e-30
    _, _, _, max_off = _neg_offdiag_coo(A)

    deg = np.diff(indptr) - 1
    med_deg = float(np.median(deg)) if n > 0 else 0.0
    is_hub = (deg > 4.0 * med_deg) & (deg >= 16)

    order = np.argsort(deg, kind='mergesort')
    agg = -np.ones(n, dtype=np.int32)
    agg_size: list[int] = []
    agg_is_hub: list[bool] = []
    n_c = 0

    for u in np.flatnonzero(is_hub):
        agg[int(u)] = n_c
        agg_size.append(1)
        agg_is_hub.append(True)
        n_c += 1

    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        thr_u = tau_soc * max_off[u]
        best_v = -1
        best_aff = -1.0
        xu = X[u]
        nu_sq = float(x_norm_sq[u])
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u or is_hub[v]:
                continue
            w = -float(data[k])
            if w <= 0.0 or (w < thr_u and w < tau_soc * max_off[v]):
                continue
            av = int(agg[v])
            if av >= 0 and (agg_is_hub[av] or agg_size[av] >= max_agg):
                continue
            dot = float(np.dot(xu, X[v]))
            aff = (dot * dot) / (nu_sq * float(x_norm_sq[v]))
            if aff > best_aff:
                best_aff = aff
                best_v = v
        if best_v >= 0 and best_aff > 0.25:
            av = int(agg[best_v])
            if av >= 0:
                agg[u] = av
                agg_size[av] += 1
            else:
                agg[u] = n_c
                agg[best_v] = n_c
                agg_size.append(2)
                agg_is_hub.append(False)
                n_c += 1
        else:
            agg[u] = n_c
            agg_size.append(1)
            agg_is_hub.append(False)
            n_c += 1

    if n_c > int(0.60 * n):
        for u_np in order:
            u = int(u_np)
            au = int(agg[u])
            if agg_is_hub[au] or agg_size[au] > 1:
                continue
            best_a = -1
            best_w = -1.0
            for k in range(indptr[u], indptr[u + 1]):
                v = int(indices[k])
                if v == u:
                    continue
                av = int(agg[v])
                if av != au and (not agg_is_hub[av]) and agg_size[av] < max_agg and (-float(data[k])) > best_w:
                    best_w = -float(data[k])
                    best_a = av
            if best_a >= 0:
                agg[u] = best_a
                agg_size[au] -= 1
                agg_size[best_a] += 1

    uniq, inv = np.unique(agg, return_inverse=True)
    n_c = len(uniq)
    if n_c >= n:
        inv = np.arange(n, dtype=np.int32) // 2
        n_c = int(inv.max()) + 1

    own_col = inv.astype(np.int32, copy=False)
    P0 = canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), own_col)), shape=(n, n_c))
    )
    return P0, own_col


def build_lamg_em_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """LAMG_EM_K6_ssor115: ordered SSOR test vectors (K=6, nu=5) + affinity agg + filtered pattern + EM."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = 3 if is_lean else 5

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        perm = strong_rcm(A)
        X = _ssor_relaxed_test_vectors(A, perm, K=6, nu=5, include_const=False, seed=17 + 13 * lv)
        P0, own_col = lamg_affinity_aggregate(A, X, tau_soc=0.08, max_agg=4)
        S_filt = symmetric_sa_soc_graph(A, 0.08)
        P_raw = filtered_jacobi_smooth_P(A, S_filt, P0, own_col, max_row=mr_base, seed=7777 + 29 * lv)
        P_cand = energy_minimize_prolongator(A, P_raw, m_steps=5, seed=8888 + 29 * lv)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for mr_try in [mr for mr in (4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_try = safe_truncate_sa_prolongator(P_raw, own_col, max_per_row=mr_try)
                    P_try = energy_minimize_prolongator(A, P_try, m_steps=5, seed=8888 + 29 * lv)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp

        perms.append(perm)
        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=1.15)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy='w_fine_then_sweeps', max_nu=4)
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': 1.15, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


def build_bamg_lsi_prolongator(
    A: sp.csr_matrix,
    P_pattern: sp.csr_matrix,
    is_c: np.ndarray,
    X: np.ndarray,
    ridge: float = 1e-10,
) -> sp.csr_matrix:
    """Constrained energy-weighted Least-Squares Interpolation (Brandt et al. SISC 2011)."""
    P = canonicalize_csr(P_pattern)
    n, n_c = P.shape
    c_nodes = np.flatnonzero(is_c)
    if len(c_nodes) != n_c:
        return P

    diag = np.maximum(A.diagonal(), 1e-30)
    AX = A @ X
    num = np.sum(X * AX, axis=0)
    den = np.sum((X * X) * diag[:, None], axis=0)
    mu = np.maximum(num / np.maximum(den, 1e-30), 1e-30)
    med_mu = float(np.median(mu))
    inv_mu = 1.0 / np.maximum(mu, 1e-3 * max(med_mu, 1e-12))
    omega = inv_mu / max(float(np.mean(inv_mu)), 1e-30)
    Xw = X * np.sqrt(omega)[None, :]

    indptr = P.indptr
    indices = P.indices
    data = P.data.copy()
    row_nnz = np.diff(indptr)

    max_q = int(row_nnz.max()) if n > 0 else 0
    for q in range(2, max_q + 1):
        f_rows = np.flatnonzero((~is_c) & (row_nnz == q))
        m_q = len(f_rows)
        if m_q == 0:
            continue
        starts = indptr[f_rows]
        offsets = starts[:, None] + np.arange(q, dtype=np.int32)[None, :]
        col_ids = indices[offsets]
        w_init = data[offsets]
        s_target = np.sum(w_init, axis=1)

        c_global = c_nodes[col_ids]
        VC = Xw[c_global]
        y = Xw[f_rows]

        G = np.einsum('mqk,mrk->mqr', VC, VC)
        b = np.einsum('mqk,mk->mq', VC, y)

        tr_G = np.einsum('mqq->m', G) / float(q)
        reg = ridge * np.maximum(tr_G, 1e-30)
        G[:, np.arange(q), np.arange(q)] += reg[:, None]

        rhs = np.empty((m_q, q, 2), dtype=np.float64)
        rhs[:, :, 0] = b
        rhs[:, :, 1] = 1.0

        try:
            sol = np.linalg.solve(G, rhs)
        except np.linalg.LinAlgError:
            G[:, np.arange(q), np.arange(q)] += 1e-6 * np.maximum(tr_G, 1.0)[:, None]
            sol = np.linalg.solve(G, rhs)

        xb = sol[:, :, 0]
        x1 = sol[:, :, 1]
        sum_b = np.sum(xb, axis=1)
        sum_1 = np.sum(x1, axis=1)

        valid_s1 = np.isfinite(sum_1) & (np.abs(sum_1) > 1e-20)
        safe_s1 = np.where(valid_s1, sum_1, 1.0)
        lam = (s_target - sum_b) / safe_s1
        w_lsi = xb + lam[:, None] * x1

        l1_w = np.sum(np.abs(w_lsi), axis=1)
        l1_cap = 2.5 * np.maximum(np.abs(s_target), 1.0)
        ok = valid_s1 & np.all(np.isfinite(w_lsi), axis=1) & (l1_w <= l1_cap)

        data[offsets] = np.where(ok[:, None], w_lsi, w_init)

    P_out = sp.csr_matrix((data, indices.copy(), indptr.copy()), shape=(n, n_c))
    return canonicalize_csr(P_out)


def build_bamg_rs1_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """BAMG_LSI_RS1_cf: K=8 energy-weighted smooth test vectors (nu=6) + RS1 + constrained LSI."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = 3 if is_lean else 5

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = classical_soc_graph(A, 0.25)
        is_c = coarsen_rs1(S)
        rcm = strong_rcm(A)
        X = _ssor_relaxed_test_vectors(A, rcm, K=8, nu=6, include_const=True, seed=42 + 19 * lv)

        P_pat = build_exti_prolongator(A, S, is_c, tau_tr=0.10, p_max=p_max_base)
        P_cand = build_bamg_lsi_prolongator(A, P_pat, is_c, X, ridge=1e-10)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for pm_try in [pm for pm in (4, 3, 2, 1) if pm < p_max_base]:
                P_sub = truncate_prolongator_cf(P_pat, is_c, tau_tr=0.10, p_max=pm_try)
                P_try = build_bamg_lsi_prolongator(A, P_sub, is_c, X, ridge=1e-10) if pm_try >= 2 else P_sub
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        used_cf = True
        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp
                used_cf = False

        if used_cf:
            mask_c = is_c[rcm]
            perms.append(np.concatenate([rcm[mask_c], rcm[~mask_c]]).astype(np.int32, copy=False))
        else:
            perms.append(rcm)

        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=1.00)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy='w_fine_then_sweeps', max_nu=4)
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': 1.00, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


def _cr_gs_hierarchy_base(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix], list[np.ndarray | None], bool]:
    """Schedule-independent base for CR_gs_exti_EM_{sw,cf} (strong-RCM GS, theta_CR=0.55, nu_CR=4)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = 3 if is_lean else 5

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        rcm = strong_rcm(A)
        S = classical_soc_graph(A, 0.25)
        is_c = coarsen_cr_gs(A, S, theta_cr=0.55, nu_cr=4, rcm=rcm, seed=303 + 29 * lv)
        P_raw = build_exti_prolongator(A, S, is_c, tau_tr=0.10, p_max=p_max_base)
        P_cand = energy_minimize_prolongator(A, P_raw, m_steps=5, seed=7777 + 29 * lv)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for pm_try in [pm for pm in (4, 3, 2, 1) if pm < p_max_base]:
                P_try = truncate_prolongator_cf(P_raw, is_c, tau_tr=0.10, p_max=pm_try)
                if pm_try >= 2:
                    P_try = energy_minimize_prolongator(A, P_try, m_steps=5, seed=7777 + 29 * lv)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        used_cf = True
        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp
                used_cf = False

        if used_cf:
            mask_c = is_c[rcm]
            perms.append(np.concatenate([rcm[mask_c], rcm[~mask_c]]).astype(np.int32, copy=False))
        else:
            perms.append(rcm)

        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    ok = (
        len(P_list) > 0
        and A_list[-1].shape[0] <= n_coarse_max
        and _check_spd_coarse(A_list[-1])
        and work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) <= gamma_max - 1e-9
    )
    return A_list, P_list, perms, ok


def select_root_nodes(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    own_col: np.ndarray,
    n_c: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select one algebraic center (root node) per aggregate (Manteuffel et al. SISC 2017)."""
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-30)
    sqrt_d = np.sqrt(diag)
    A_S = A.multiply(S.tocsr()).tocsr()
    s_indptr, s_indices, s_data = A_S.indptr, A_S.indices, A_S.data
    s_deg = np.diff(s_indptr)

    best_node = np.full(n_c, -1, dtype=np.int32)
    best_score = np.full(n_c, -1.0, dtype=np.float64)
    best_deg = np.full(n_c, -1, dtype=np.int32)
    best_diag = np.full(n_c, -1.0, dtype=np.float64)

    for u in range(n):
        a = int(own_col[u])
        su = float(sqrt_d[u])
        intra_w = 0.0
        for k in range(int(s_indptr[u]), int(s_indptr[u + 1])):
            v = int(s_indices[k])
            if v != u and int(own_col[v]) == a:
                intra_w += (-float(s_data[k])) / (su * float(sqrt_d[v]))
        du = int(s_deg[u])
        dval = float(diag[u])
        if (
            best_node[a] < 0
            or intra_w > best_score[a] + 1e-12
            or (abs(intra_w - best_score[a]) <= 1e-12 and (du > best_deg[a] or (du == best_deg[a] and dval > best_diag[a])))
        ):
            best_node[a] = u
            best_score[a] = intra_w
            best_deg[a] = du
            best_diag[a] = dval

    is_c = np.zeros(n, dtype=bool)
    is_c[best_node] = True
    return best_node, is_c


def _inject_root_identity(P: sp.csr_matrix, roots: np.ndarray, own_col: np.ndarray) -> sp.csr_matrix:
    P = P.tocsr()
    n, n_c = P.shape
    is_root = np.zeros(n, dtype=bool)
    is_root[roots] = True

    indptr, indices, data = P.indptr, P.indices, P.data
    out_indptr = np.zeros(n + 1, dtype=np.int32)
    out_cols: list[int] = []
    out_vals: list[float] = []

    for u in range(n):
        if is_root[u]:
            out_cols.append(int(own_col[u]))
            out_vals.append(1.0)
        else:
            s, e = int(indptr[u]), int(indptr[u + 1])
            for k in range(s, e):
                out_cols.append(int(indices[k]))
                out_vals.append(float(data[k]))
        out_indptr[u + 1] = len(out_cols)

    out = sp.csr_matrix(
        (np.asarray(out_vals, dtype=np.float64), np.asarray(out_cols, dtype=np.int32), out_indptr),
        shape=(n, n_c),
    )
    return canonicalize_csr(out)


def build_rootnode_em_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """RootNode_EM_cf: Root-Node AMG (Manteuffel et al. SISC 2017; theta=0.08, max_agg=6, EM m=5)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = 3 if is_lean else 5

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = symmetric_sa_soc_graph(A, 0.08)
        P0, own_col = sa_mis_aggregate(A, S, max_agg=6)
        n_c = P0.shape[1]
        roots, is_c = select_root_nodes(A, S, own_col, n_c)

        P_sm = filtered_jacobi_smooth_P(A, S, P0, own_col, max_row=mr_base, seed=7777 + 43 * lv)
        P_raw = _inject_root_identity(P_sm, roots, own_col)
        P_cand = energy_minimize_prolongator(A, P_raw, m_steps=5, seed=8888 + 43 * lv)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for mr_try in [mr for mr in (4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_sub = safe_truncate_sa_prolongator(P_sm, own_col, max_per_row=mr_try)
                    P_try = _inject_root_identity(P_sub, roots, own_col)
                    P_try = energy_minimize_prolongator(A, P_try, m_steps=5, seed=8888 + 43 * lv)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        used_cf = True
        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp
                used_cf = False

        if used_cf:
            perms.append(cf_strong_rcm(A, is_c))
        else:
            perms.append(strong_rcm(A))

        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=1.00)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy='w_fine_then_sweeps', max_nu=4)
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': 1.00, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


def build_amge_prolongator(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    is_c: np.ndarray,
    p_max: int = 6,
    max_f_loc: int = 12,
) -> sp.csr_matrix:
    """Element-free AMGe local energy-minimization prolongator (Henson & Vassilevski, SISC 23, 2001)."""
    n = A.shape[0]
    c_nodes = np.flatnonzero(is_c)
    n_c = len(c_nodes)
    c_map = np.full(n, -1, dtype=np.int32)
    c_map[c_nodes] = np.arange(n_c, dtype=np.int32)

    A_indptr, A_indices, A_data = A.indptr, A.indices, A.data
    S_indptr, S_indices = S.indptr, S.indices
    row_surplus = np.maximum(0.0, np.asarray(A.sum(axis=1)).ravel())

    f_stamp = np.zeros(n, dtype=np.int32)
    f_local = np.zeros(n, dtype=np.int32)
    c_stamp = np.zeros(n, dtype=np.int32)
    c_local = np.zeros(n, dtype=np.int32)
    s_stamp = np.zeros(n, dtype=np.int32)
    stamp = 0

    out_indptr = np.zeros(n + 1, dtype=np.int32)
    out_cols: list[int] = []
    out_vals: list[float] = []

    for i in range(n):
        if is_c[i]:
            out_cols.append(int(c_map[i]))
            out_vals.append(1.0)
            out_indptr[i + 1] = len(out_cols)
            continue

        stamp += 1
        a0, a1 = int(A_indptr[i]), int(A_indptr[i + 1])

        for k in range(int(S_indptr[i]), int(S_indptr[i + 1])):
            s_stamp[S_indices[k]] = stamp

        c_cands: list[tuple[float, int]] = []
        f_cands: list[tuple[float, int]] = []
        for k in range(a0, a1):
            j = int(A_indices[k])
            if j == i:
                continue
            w = -float(A_data[k])
            if w <= 0.0:
                continue
            if is_c[j]:
                c_cands.append((w, j))
            else:
                f_cands.append((w, j))

        if not c_cands:
            seen_d2: set[int] = set()
            for _, fk in f_cands:
                if s_stamp[fk] != stamp:
                    continue
                for k2 in range(int(S_indptr[fk]), int(S_indptr[fk + 1])):
                    cn = int(S_indices[k2])
                    if is_c[cn] and cn not in seen_d2:
                        seen_d2.add(cn)
                        c_cands.append((1.0, cn))
            if not c_cands:
                out_indptr[i + 1] = len(out_cols)
                continue

        if len(c_cands) > p_max:
            c_cands.sort(key=lambda x: -x[0])
            c_cands = c_cands[:p_max]

        m_c = len(c_cands)
        c_list = [cn for _, cn in c_cands]
        for idx_c, cn in enumerate(c_list):
            c_stamp[cn] = stamp
            c_local[cn] = idx_c

        f_keep: list[tuple[float, int]] = []
        for w_ik, fk in f_cands:
            if s_stamp[fk] == stamp:
                f_keep.append((w_ik, fk))
            else:
                fk0, fk1 = int(A_indptr[fk]), int(A_indptr[fk + 1])
                for k2 in range(fk0, fk1):
                    nb = int(A_indices[k2])
                    if c_stamp[nb] == stamp and float(A_data[k2]) < 0.0:
                        f_keep.append((w_ik, fk))
                        break

        if len(f_keep) > max_f_loc - 1:
            f_keep.sort(key=lambda x: -x[0])
            f_keep = f_keep[: max_f_loc - 1]

        f_list = [i] + [fk for _, fk in f_keep]
        m_f = len(f_list)
        for idx_f, fn in enumerate(f_list):
            f_stamp[fn] = stamp
            f_local[fn] = idx_f

        if m_f == 1:
            a_fc_row = np.zeros(m_c, dtype=np.float64)
            for k in range(a0, a1):
                j = int(A_indices[k])
                if c_stamp[j] == stamp:
                    a_fc_row[c_local[j]] = float(A_data[k])
            denom = float(row_surplus[i]) - float(np.sum(a_fc_row))
            if denom > 1e-30:
                w_row = -a_fc_row / denom
            else:
                w_row = np.full(m_c, 1.0 / m_c, dtype=np.float64)
        else:
            A_ff = np.zeros((m_f, m_f), dtype=np.float64)
            A_fc = np.zeros((m_f, m_c), dtype=np.float64)
            for r_p, p in enumerate(f_list):
                p0, p1 = int(A_indptr[p]), int(A_indptr[p + 1])
                off_sum = 0.0
                for k in range(p0, p1):
                    q = int(A_indices[k])
                    if q == p:
                        continue
                    val = float(A_data[k])
                    if val >= 0.0:
                        continue
                    if f_stamp[q] == stamp:
                        A_ff[r_p, f_local[q]] = val
                        off_sum += val
                    elif c_stamp[q] == stamp:
                        A_fc[r_p, c_local[q]] = val
                        off_sum += val
                A_ff[r_p, r_p] = float(row_surplus[p]) - off_sum

            A_ff = 0.5 * (A_ff + A_ff.T)
            d_ff = np.diag(A_ff)
            pos_d = d_ff > 1e-30
            inv_sd = np.where(pos_d, 1.0 / np.sqrt(np.maximum(d_ff, 1e-30)), 0.0)
            A_ff_scaled = (A_ff * inv_sd[:, None]) * inv_sd[None, :]
            A_ff_scaled = 0.5 * (A_ff_scaled + A_ff_scaled.T)
            evals, evecs = np.linalg.eigh(A_ff_scaled)
            lam_max = float(evals[-1])
            w_row = None
            if math.isfinite(lam_max) and lam_max > 1e-30 and inv_sd[0] > 0.0:
                pos = evals > 1e-10 * lam_max
                if np.any(pos):
                    e0_pinv_s = (evecs[0, pos] / evals[pos]) @ evecs[:, pos].T
                    e0_pinv = inv_sd[0] * (e0_pinv_s * inv_sd)
                    w_cand = -(e0_pinv @ A_fc)
                    s_w = float(np.sum(w_cand))
                    if (
                        np.all(np.isfinite(w_cand))
                        and s_w > 1e-12
                        and float(np.sum(np.abs(w_cand))) <= 2.5 * max(abs(s_w), 1.0)
                    ):
                        w_row = w_cand

            if w_row is None:
                a_fc0 = A_fc[0]
                neg_fc = np.minimum(a_fc0, 0.0)
                denom = float(row_surplus[i]) - float(np.sum(neg_fc))
                if denom > 1e-30:
                    w_row = -neg_fc / denom
                else:
                    w_row = np.full(m_c, 1.0 / m_c, dtype=np.float64)

        for idx_c, cn in enumerate(c_list):
            wv = float(w_row[idx_c])
            if wv != 0.0:
                out_cols.append(int(c_map[cn]))
                out_vals.append(wv)
        out_indptr[i + 1] = len(out_cols)

    P = sp.csr_matrix(
        (np.asarray(out_vals, dtype=np.float64), np.asarray(out_cols, dtype=np.int32), out_indptr),
        shape=(n, n_c),
    )
    return canonicalize_csr(P)


def build_amge_local_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """AMGe_local_energy: Element-free AMGe (PMIS theta=0.25, p_max 4/6, [C,F] SSOR 1.00)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = 4 if is_lean else 6

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = classical_soc_graph(A, 0.25)
        is_c = coarsen_pmis(S, seed=101 + 31 * lv)
        P_cand = build_amge_prolongator(A, S, is_c, p_max=p_max_base, max_f_loc=12)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for pm_try in [pm for pm in (5, 4, 3, 2, 1) if pm < p_max_base]:
                P_try = truncate_prolongator_cf(P_cand, is_c, tau_tr=0.0, p_max=pm_try)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        used_cf = True
        if (
            (not valid_diag)
            or (_est_total(P_cand, A_next) > budget_units * 0.98)
            or (A_next.shape[0] > int(0.80 * A.shape[0]) and A_next.shape[0] > n_coarse_max)
        ):
            P_dp = _double_pairwise(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
            An_dp = symmetrize_galerkin(P_dp, A)
            if np.all(An_dp.diagonal() > 0.0) and (
                (not valid_diag) or _est_total(P_dp, An_dp) < _est_total(P_cand, A_next)
            ):
                P_cand = P_dp
                A_next = An_dp
                used_cf = False

        if used_cf:
            perms.append(cf_strong_rcm(A, is_c))
        else:
            perms.append(strong_rcm(A))

        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=1.00)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy='w_fine_then_sweeps', max_nu=4)
    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': 1.00, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
    return P_list, metas, perms


# ============================================================================
# 8. Internal Strict Galerkin + Full A-Reorthogonalized Lanczos Evaluator
# ============================================================================

try:
    from scipy.sparse.linalg._dsolve import _superlu as _SUPERLU_MOD
except Exception:
    _SUPERLU_MOD = None


class _FastPortfolioEvaluator:
    """Strict Galerkin + full A-reorthogonalized Lanczos evaluator (dense inv for n_l <= 128)."""

    def __init__(
        self,
        A0: sp.csr_matrix,
        P_list: list[sp.csr_matrix],
        metas: list[dict[str, Any]],
        perms: list[np.ndarray | None] | None,
        n_coarse_max: int,
        gamma_max: float,
        dense_thresh: int = 128,
    ):
        A_cur = canonicalize_csr(A0)
        self.A_list: list[sp.csr_matrix] = [A_cur]
        self.P_list: list[sp.csr_matrix] = []
        self.PT_list: list[sp.csr_matrix] = []
        self.gammas: list[int] = []
        self.level_ops: list[dict[str, Any]] = []

        L = len(P_list)
        if L < 1 or L > 64 or len(metas) != L:
            raise ValueError('Invalid hierarchy length')

        nus_eff: list[int] = []
        for lv in range(L):
            P = canonicalize_csr(P_list[lv])
            n_f, n_c = P.shape
            if n_f != A_cur.shape[0] or not (1 <= n_c < n_f) or P.nnz == 0 or not np.all(np.isfinite(P.data)):
                raise ValueError(f'Level {lv}: invalid P')
            lm = metas[lv]
            g = int(lm.get('gamma', 1))
            if g not in (1, 2):
                raise ValueError(f'Level {lv}: invalid gamma')
            kind = str(lm['smoother'])
            nu = int(lm.get('nu', 1))
            nu_eff = nu * int(lm.get('degree', 1)) if kind == 'chebyshev' else nu
            if not (1 <= nu_eff <= 64):
                raise ValueError(f'Level {lv}: invalid effective sweeps')
            nus_eff.append(nu_eff)

            PT = canonicalize_csr(P.T)
            self.P_list.append(P)
            self.PT_list.append(PT)
            self.gammas.append(g)

            perm = perms[lv] if (perms is not None and lv < len(perms)) else None
            self.level_ops.append(self._prep_level(A_cur, P, PT, lm, perm, dense_thresh))

            A_next = symmetrize_galerkin(P, A_cur)
            if not np.all(np.isfinite(A_next.data)) or not np.all(A_next.diagonal() > 0.0):
                raise ValueError(f'Level {lv + 1}: invalid Galerkin matrix')
            self.A_list.append(A_next)
            A_cur = A_next

        n_coarse = A_cur.shape[0]
        if n_coarse > n_coarse_max:
            raise ValueError(f'Coarsest size {n_coarse} > {n_coarse_max}')
        Ac_dense = A_cur.toarray()
        try:
            L_c = np.linalg.cholesky(Ac_dense)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Coarsest matrix not SPD') from exc
        self.Ac_inv = la.cho_solve((L_c, True), np.eye(n_coarse, dtype=np.float64))

        cc = work_ratio(self.A_list, self.P_list, nus_eff, self.gammas)
        if cc > gamma_max + 1e-12:
            raise ValueError(f'Cycle complexity {cc:.4f} > {gamma_max}')

    @staticmethod
    def _prep_level(
        A: sp.csr_matrix,
        P: sp.csr_matrix,
        PT: sp.csr_matrix,
        lm: dict[str, Any],
        perm: np.ndarray | None,
        dense_thresh: int,
    ) -> dict[str, Any]:
        n = A.shape[0]
        kind = str(lm['smoother'])
        nu = int(lm.get('nu', 1))
        use_dense = n <= dense_thresh
        op: dict[str, Any] = {
            'kind': kind,
            'nu': nu,
            'dense': use_dense,
            'A': A.toarray() if use_dense else A,
            'P': P.toarray() if use_dense else P,
            'PT': PT.toarray() if use_dense else PT,
        }
        if kind == 'l1_jacobi':
            l1 = np.asarray(np.abs(A).sum(axis=1)).ravel()
            op['inv_d'] = 1.0 / l1
            return op
        if kind == 'ssor':
            omega = float(lm.get('omega', 1.0))
            if perm is not None:
                p = np.asarray(perm, dtype=np.int32)
                P_ord = sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), p)), shape=(n, n))
                Ao = canonicalize_csr(P_ord @ A @ P_ord.T)
            else:
                p = None
                Ao = A
            d_o = Ao.diagonal()
            L = (sp.tril(Ao, k=-1, format='csr') + sp.diags(d_o / omega, format='csr')).tocsr()
            L.sort_indices()
            if use_dense:
                L_inv_o = la.solve_triangular(L.toarray(), np.eye(n, dtype=np.float64), lower=True)
                if p is not None:
                    inv_p = np.empty(n, dtype=np.int32)
                    inv_p[p] = np.arange(n, dtype=np.int32)
                    L_inv = L_inv_o[np.ix_(inv_p, inv_p)]
                else:
                    L_inv = L_inv_o
                op['L_inv'] = np.ascontiguousarray(L_inv)
                op['U_inv'] = np.ascontiguousarray(L_inv.T)
            else:
                op['perm'] = p
                op['Ao'] = Ao
                if _SUPERLU_MOD is not None:
                    L_csc = L.tocsc()
                    invd = 1.0 / L_csc.diagonal()
                    L_norm = (L_csc @ sp.diags(invd, format='csc')).tocsc()
                    L_norm.sum_duplicates()
                    U_empty = sp.csc_matrix((n, n), dtype=np.float64)
                    op['use_gstrs'] = True
                    op['n'] = n
                    op['invd'] = invd
                    op['L_norm'] = L_norm
                    op['U_empty'] = U_empty
                else:
                    U = L.T.tocsr()
                    U.sort_indices()
                    op['use_gstrs'] = False
                    op['L'] = L
                    op['U'] = U
            return op
        raise ValueError(f'Unsupported smoother {kind!r}')

    def _smooth_pre(self, lv: int, b: np.ndarray) -> np.ndarray:
        op = self.level_ops[lv]
        kind = op['kind']
        nu = op['nu']
        if kind == 'l1_jacobi':
            inv_d = op['inv_d']
            A = op['A']
            x = inv_d * b
            for _ in range(nu - 1):
                x = x + inv_d * (b - A @ x)
            return x
        if op['dense']:
            L_inv = op['L_inv']
            A = op['A']
            x = L_inv @ b
            for _ in range(nu - 1):
                x = x + L_inv @ (b - A @ x)
            return x
        p = op['perm']
        bo, Ao = (b[p], op['Ao']) if p is not None else (b, op['A'])
        if op['use_gstrs']:
            n = op['n']
            Ln = op['L_norm']
            Ue = op['U_empty']
            invd = op['invd']
            xo, info = _SUPERLU_MOD.gstrs(
                'N', n, Ln.nnz, Ln.data, Ln.indices, Ln.indptr,
                n, Ue.nnz, Ue.data, Ue.indices, Ue.indptr, bo.copy(),
            )
            if info:
                raise ValueError('Singular L in SSOR')
            xo *= invd
            for _ in range(nu - 1):
                dx, info = _SUPERLU_MOD.gstrs(
                    'N', n, Ln.nnz, Ln.data, Ln.indices, Ln.indptr,
                    n, Ue.nnz, Ue.data, Ue.indices, Ue.indptr, bo - Ao @ xo,
                )
                if info:
                    raise ValueError('Singular L in SSOR')
                xo += dx * invd
        else:
            L = op['L']
            xo = spla.spsolve_triangular(L, bo, lower=True)
            for _ in range(nu - 1):
                xo = xo + spla.spsolve_triangular(L, bo - Ao @ xo, lower=True)
        if p is not None:
            out = np.empty_like(b)
            out[p] = xo
            return out
        return xo

    def _smooth_post(self, lv: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        op = self.level_ops[lv]
        kind = op['kind']
        nu = op['nu']
        if kind == 'l1_jacobi':
            inv_d = op['inv_d']
            A = op['A']
            for _ in range(nu):
                x = x + inv_d * (b - A @ x)
            return x
        if op['dense']:
            U_inv = op['U_inv']
            A = op['A']
            for _ in range(nu):
                x = x + U_inv @ (b - A @ x)
            return x
        p = op['perm']
        xo, bo, Ao = (x[p].copy(), b[p], op['Ao']) if p is not None else (x.copy(), b, op['A'])
        if op['use_gstrs']:
            n = op['n']
            Ln = op['L_norm']
            Ue = op['U_empty']
            invd = op['invd']
            for _ in range(nu):
                dx, info = _SUPERLU_MOD.gstrs(
                    'T', n, Ln.nnz, Ln.data, Ln.indices, Ln.indptr,
                    n, Ue.nnz, Ue.data, Ue.indices, Ue.indptr, (bo - Ao @ xo) * invd,
                )
                if info:
                    raise ValueError('Singular U in SSOR')
                xo += dx
        else:
            U = op['U']
            for _ in range(nu):
                xo = xo + spla.spsolve_triangular(U, bo - Ao @ xo, lower=False)
        if p is not None:
            out = np.empty_like(x)
            out[p] = xo
            return out
        return xo

    def _cycle(self, lv: int, b: np.ndarray) -> np.ndarray:
        if lv == len(self.P_list):
            return self.Ac_inv @ b
        op = self.level_ops[lv]
        A = op['A']
        x = self._smooth_pre(lv, b)
        r = b - A @ x
        rc = op['PT'] @ r
        if self.gammas[lv] == 1:
            ec = self._cycle(lv + 1, rc)
        else:
            Ac = self.level_ops[lv + 1]['A'] if (lv + 1 < len(self.P_list)) else self.A_list[lv + 1]
            ec = self._cycle(lv + 1, rc)
            ec = ec + self._cycle(lv + 1, rc - Ac @ ec)
        x = x + op['P'] @ ec
        return self._smooth_post(lv, x, b)

    def apply(self, b: np.ndarray) -> np.ndarray:
        return self._cycle(0, np.asarray(b, dtype=np.float64))

    def estimate_kappa(self, max_iters: int = 50, tol: float = 2e-3, seed: int = 12345) -> float:
        A = self.A_list[0]
        n = A.shape[0]
        rng = np.random.default_rng(seed)

        u1, u2 = rng.standard_normal(n), rng.standard_normal(n)
        z1, z2 = self.apply(u1), self.apply(u2)
        if not (np.all(np.isfinite(z1)) and np.all(np.isfinite(z2))):
            raise ValueError('Non-finite Z')
        d12 = float(np.dot(u1, z2))
        d21 = float(np.dot(u2, z1))
        sym_rel = abs(d12 - d21) / max(1e-30, abs(d12) + abs(d21))
        if sym_rel > 1e-8:
            raise ValueError(f'Non-symmetric Z ({sym_rel:.2e})')
        if float(np.dot(u1, z1)) <= 0.0 or float(np.dot(u2, z2)) <= 0.0:
            raise ValueError('Non-positive Z')

        v = rng.standard_normal(n)
        w = A @ v
        nrm_sq = float(np.dot(v, w))
        if nrm_sq <= 0.0:
            raise ValueError('A not positive')
        nrm = math.sqrt(nrm_sq)
        v /= nrm
        w /= nrm

        max_k = min(int(max_iters), n)
        V = np.zeros((n, max_k + 1), dtype=np.float64)
        W = np.zeros((n, max_k + 1), dtype=np.float64)
        V[:, 0] = v
        W[:, 0] = w
        alphas = np.zeros(max_k, dtype=np.float64)
        betas = np.zeros(max_k, dtype=np.float64)

        lmin, lmax = 0.0, 0.0
        for j in range(max_k):
            z = self.apply(W[:, j])
            if not np.all(np.isfinite(z)):
                raise ValueError('Non-finite Z(w)')
            alpha = float(np.dot(W[:, j], z))
            if alpha <= 0.0 or not math.isfinite(alpha):
                raise ValueError('Non-positive Rayleigh quotient')
            alphas[j] = alpha

            r = z - alpha * V[:, j]
            if j > 0:
                r -= betas[j - 1] * V[:, j - 1]
            for _ in range(2):
                h = W[:, : j + 1].T @ r
                r -= V[:, : j + 1] @ h

            wr = A @ r
            beta_sq = float(np.dot(r, wr))
            if beta_sq <= 1e-28:
                m = j + 1
                T = np.diag(alphas[:m]) + np.diag(betas[: m - 1], 1) + np.diag(betas[: m - 1], -1)
                evals = np.linalg.eigvalsh(T)
                lmin, lmax = float(evals[0]), float(evals[-1])
                break

            beta = math.sqrt(beta_sq)
            betas[j] = beta
            V[:, j + 1] = r / beta
            W[:, j + 1] = wr / beta

            if (j + 1) >= 20 and ((j + 1) % 10 == 0 or j == max_k - 1):
                m = j + 1
                T = np.diag(alphas[:m]) + np.diag(betas[: m - 1], 1) + np.diag(betas[: m - 1], -1)
                evals, evecs = np.linalg.eigh(T)
                lmin, lmax = float(evals[0]), float(evals[-1])
                if lmin <= 0.0 or not (math.isfinite(lmin) and math.isfinite(lmax)):
                    raise ValueError('Non-positive Ritz value')
                res_min = beta * abs(float(evecs[-1, 0])) / max(lmin, 1e-30)
                res_max = beta * abs(float(evecs[-1, -1])) / max(lmax, 1e-30)
                if res_min < tol and res_max < tol:
                    break

        if lmin <= 0.0 or not (math.isfinite(lmin) and math.isfinite(lmax)):
            raise ValueError('Invalid Lanczos spectrum')
        return lmax / lmin


# ============================================================================
# 9. Frozen Winning Configuration: #47 Port20_New_acc
# ============================================================================


PORT20_NEW_MEMBERS: list[tuple[str, Any]] = [
    (
        'RS1_exti_EM_cf_w100',
        CFConfig(
            coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'RS1_exti_EM_cf_sw',
        CFConfig(
            coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='sweeps_fine_then_w',
        ),
    ),
    (
        'RS1_t35_exti_EM_cf',
        CFConfig(
            coarsening='rs1', theta=0.35, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'PMIS_t25_exti_EM_cf',
        CFConfig(
            coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=6,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'PMIS_t50_exti_EM_cf',
        CFConfig(
            coarsening='pmis', theta=0.50, use_em=True, em_steps=5, p_max_lean=4, p_max_std=6,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'Agg2_RS_exti_EM_cf',
        CFConfig(
            coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=4, p_max_std=6,
            agg2_lv0=True, omega_ssor=1.00, ordering='cf_strong_rcm', schedule='sweeps_fine_then_w',
        ),
    ),
    (
        'Elim4_RS_exti_EM',
        CFConfig(
            coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
            elim_dmax=4, elim_rho_fill=1.05, omega_ssor=1.00, ordering='cf_strong_rcm',
            schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'Elim6_PMIS_exti_EM',
        CFConfig(
            coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=6,
            elim_dmax=6, elim_rho_fill=1.55, omega_ssor=1.00, ordering='cf_strong_rcm',
            schedule='w_fine_then_sweeps',
        ),
    ),
    ('SA_EM_t08_ssor115', 'sa'),
    ('LAMG_EM_K6_ssor115', 'lamg'),
    ('BAMG_LSI_RS1_cf', 'bamg_rs1'),
    ('CR_gs_exti_EM_sw', ('cr_gs', 'sweeps_fine_then_w')),
    (
        'RS1_exti_cf_w100',
        CFConfig(
            coarsening='rs1', theta=0.25, use_em=False, em_steps=5, p_max_lean=3, p_max_std=5,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'PMIS_t25_exti_cf',
        CFConfig(
            coarsening='pmis', theta=0.25, use_em=False, em_steps=5, p_max_lean=3, p_max_std=5,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    (
        'Elim4_PMIS_exti_EM',
        CFConfig(
            coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=6,
            elim_dmax=4, elim_rho_fill=1.05, omega_ssor=1.00, ordering='cf_strong_rcm',
            schedule='w_fine_then_sweeps',
        ),
    ),
    ('CR_gs_exti_EM_cf', ('cr_gs', 'w_fine_then_sweeps')),
    ('RootNode_EM_cf', 'rootnode'),
    (
        'RS1_exti_EM10_wide',
        CFConfig(
            coarsening='rs1', theta=0.25, tau_tr=0.06, use_em=True, em_steps=10, p_max_lean=5, p_max_std=8,
            omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
        ),
    ),
    ('AMGe_local_energy', 'amge'),
    ('SA_twopass_EM', 'sa_twopass'),
]


def build_strong_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    time_cutoff_s: float = 14.0,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Frozen winning configuration #47 Port20_New_acc (max_iters=80, tol=1e-3, seed=12345)."""
    t0 = time.perf_counter()
    A = canonicalize_csr(A0)
    is_lean = gamma_max <= 9.0

    base_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    eval_cache: dict[tuple[Any, ...], float] = {}
    best_hier: tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]] | None = None
    best_kappa = float('inf')

    for _name, mcfg in PORT20_NEW_MEMBERS:
        if best_hier is not None and (time.perf_counter() - t0) > time_cutoff_s:
            break
        try:
            if isinstance(mcfg, CFConfig):
                p_max_eff = mcfg.p_max_lean if is_lean else mcfg.p_max_std
                elim_res = None
                elim_triggered = False
                if mcfg.elim_dmax is not None:
                    elim_res = try_exact_elimination(
                        A,
                        d_max=mcfg.elim_dmax,
                        rho_fill=mcfg.elim_rho_fill,
                        gamma_max=gamma_max,
                        n_coarse_max=n_coarse_max,
                    )
                    elim_triggered = elim_res is not None
                base_key = (
                    'cf',
                    mcfg.coarsening,
                    mcfg.theta,
                    mcfg.tau_tr,
                    mcfg.use_em,
                    mcfg.em_steps,
                    p_max_eff,
                    mcfg.agg2_lv0,
                    (mcfg.elim_dmax, mcfg.elim_rho_fill) if elim_triggered else None,
                    mcfg.omega_ssor,
                    mcfg.ordering,
                )
                if base_key in base_cache:
                    A_list, P_list, perms, is_exact_elim, ok, ev_obj = base_cache[base_key]
                else:
                    A_list, P_list, perms, is_exact_elim, ok = _cf_hierarchy_base(
                        A, n_coarse_max, gamma_max, mcfg, precomputed_elim=elim_res, elim_checked=True
                    )
                    ev_obj = None
                    base_cache[base_key] = (A_list, P_list, perms, is_exact_elim, ok, ev_obj)

                if not ok:
                    P_list, metas, perms = _safety_fallback(A, n_coarse_max, gamma_max, omega=mcfg.omega_ssor)
                    ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                    kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
                else:
                    nus, gammas = schedule_cycle(
                        A_list,
                        P_list,
                        gamma_max,
                        strategy=mcfg.schedule,
                        is_exact_elim=is_exact_elim,
                        max_nu=4,
                    )
                    sched_sig = (tuple(nus), tuple(gammas))
                    full_key = (base_key, sched_sig)
                    if full_key in eval_cache:
                        continue
                    metas = [
                        {
                            'smoother': 'ssor',
                            'nu': int(nu),
                            'omega': float(1.00 if is_exact_elim[lv_i] else mcfg.omega_ssor),
                            'gamma': int(g),
                        }
                        for lv_i, (nu, g) in enumerate(zip(nus, gammas))
                    ]
                    if ev_obj is None:
                        ev_obj = _FastPortfolioEvaluator(
                            A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max
                        )
                        base_cache[base_key] = (A_list, P_list, perms, is_exact_elim, ok, ev_obj)
                    else:
                        cc = work_ratio(ev_obj.A_list, ev_obj.P_list, nus, gammas)
                        if cc > gamma_max + 1e-12:
                            continue
                        ev_obj.gammas = [int(g) for g in gammas]
                        for lv_i, nu in enumerate(nus):
                            ev_obj.level_ops[lv_i]['nu'] = int(nu)
                    kappa_hat = ev_obj.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
                    eval_cache[full_key] = kappa_hat
            elif isinstance(mcfg, tuple) and mcfg[0] == 'cr_gs':
                sched_name = mcfg[1]
                base_key = ('cr_gs',)
                if base_key in base_cache:
                    A_list, P_list, perms, _, ok, ev_obj = base_cache[base_key]
                else:
                    A_list, P_list, perms, ok = _cr_gs_hierarchy_base(A, n_coarse_max, gamma_max)
                    ev_obj = None
                    base_cache[base_key] = (A_list, P_list, perms, None, ok, ev_obj)

                if not ok:
                    P_list, metas, perms = _safety_fallback(A, n_coarse_max, gamma_max, omega=1.00)
                    ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                    kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
                else:
                    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=sched_name, max_nu=4)
                    sched_sig = (tuple(nus), tuple(gammas))
                    full_key = (base_key, sched_sig)
                    if full_key in eval_cache:
                        continue
                    metas = [{'smoother': 'ssor', 'nu': int(nu), 'omega': 1.00, 'gamma': int(g)} for nu, g in zip(nus, gammas)]
                    if ev_obj is None:
                        ev_obj = _FastPortfolioEvaluator(
                            A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max
                        )
                        base_cache[base_key] = (A_list, P_list, perms, None, ok, ev_obj)
                    else:
                        cc = work_ratio(ev_obj.A_list, ev_obj.P_list, nus, gammas)
                        if cc > gamma_max + 1e-12:
                            continue
                        ev_obj.gammas = [int(g) for g in gammas]
                        for lv_i, nu in enumerate(nus):
                            ev_obj.level_ops[lv_i]['nu'] = int(nu)
                    kappa_hat = ev_obj.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
                    eval_cache[full_key] = kappa_hat
            elif mcfg == 'sa':
                P_list, metas, perms = build_sa_em_hierarchy(
                    A, n_coarse_max, gamma_max, smooth_passes=1, max_row_lean=3, max_row_std=5
                )
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
            elif mcfg == 'sa_twopass':
                P_list, metas, perms = build_sa_em_hierarchy(
                    A, n_coarse_max, gamma_max, smooth_passes=2, max_row_lean=4, max_row_std=7
                )
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
            elif mcfg == 'lamg':
                P_list, metas, perms = build_lamg_em_hierarchy(A, n_coarse_max, gamma_max)
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
            elif mcfg == 'bamg_rs1':
                P_list, metas, perms = build_bamg_rs1_hierarchy(A, n_coarse_max, gamma_max)
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
            elif mcfg == 'rootnode':
                P_list, metas, perms = build_rootnode_em_hierarchy(A, n_coarse_max, gamma_max)
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)
            else:
                P_list, metas, perms = build_amge_local_hierarchy(A, n_coarse_max, gamma_max)
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=80, tol=1e-3, seed=12345)

            if math.isfinite(kappa_hat) and kappa_hat >= 1.0 - 1e-6 and kappa_hat < best_kappa:
                best_kappa = kappa_hat
                best_hier = (P_list, metas, perms)
        except Exception:
            continue

    if best_hier is None:
        return _safety_fallback(A, n_coarse_max, gamma_max, omega=1.15)
    return best_hier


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
    for lv, P_raw in enumerate(P_list):
        P = canonicalize_csr(P_raw)
        arrays[f'P_{lv}_data'] = P.data
        arrays[f'P_{lv}_indices'] = P.indices
        arrays[f'P_{lv}_indptr'] = P.indptr
        arrays[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)
        if perms[lv] is not None:
            arrays[f'perm_{lv}'] = np.ascontiguousarray(perms[lv], dtype=np.int32)

    np.savez(out_path, **arrays)


if __name__ == '__main__':
    main()
