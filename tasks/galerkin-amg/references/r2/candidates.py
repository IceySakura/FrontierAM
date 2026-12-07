#!/usr/bin/env python3
"""Pre-registered human-literature AMG candidates for galerkin-amg v2 (r2 strong reference).

Implements the configurations registered in tasks/galerkin-amg/references/r2/SELECTION.md
(sections 3-5), strictly from published human AMG literature using pure NumPy + SciPy.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

# ============================================================================
# 1. Basic CSR Utilities & Exact Work Model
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


def pack_output_dict(
    P_list: list[sp.csr_matrix],
    meta_levels: list[dict[str, Any]],
    perms: list[np.ndarray | None] | None = None,
) -> dict[str, Any]:
    L = len(P_list)
    out: dict[str, Any] = {
        'num_levels': np.int64(L),
        'meta_json': np.array(json.dumps({'levels': meta_levels}, separators=(',', ':'))),
    }
    for lv, P_raw in enumerate(P_list):
        P = canonicalize_csr(P_raw)
        out[f'P_{lv}_data'] = P.data
        out[f'P_{lv}_indices'] = P.indices
        out[f'P_{lv}_indptr'] = P.indptr
        out[f'P_{lv}_shape'] = np.asarray(P.shape, dtype=np.int64)
        if perms is not None and perms[lv] is not None:
            out[f'perm_{lv}'] = np.ascontiguousarray(perms[lv], dtype=np.int32)
    return out


# ============================================================================
# 2. Spectral Estimation, Ordering (strong_rcm / cf_strong_rcm) & SOC Graphs
# ============================================================================


def estimate_rho_dinv_a(A: sp.csr_matrix, n_steps: int = 20, seed: int = 7777) -> float:
    """Power-iteration estimate of lambda_max(D^{-1/2} A D^{-1/2})."""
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
    """Return (rows, cols, pos_weights=-a_ij, row_max_neg) for strictly negative off-diagonals."""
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
    """Reverse Cuthill-McKee ordering on the symmetric strong-connection graph."""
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
    G = sp.csr_matrix(
        (np.ones(len(rk), dtype=np.int8), (rk, ck)),
        shape=(n, n),
    )
    return csgraph.reverse_cuthill_mckee(G, symmetric_mode=True).astype(np.int32)


def cf_strong_rcm(A: sp.csr_matrix, is_c: np.ndarray, theta_ord: float = 0.20) -> np.ndarray:
    """Classic [C, F] ordering: C-points in strong_rcm order followed by F-points in strong_rcm order."""
    rcm = strong_rcm(A, theta_ord=theta_ord)
    mask_c = is_c[rcm]
    return np.concatenate([rcm[mask_c], rcm[~mask_c]]).astype(np.int32, copy=False)


def classical_soc_graph(A: sp.csr_matrix, theta: float) -> sp.csr_matrix:
    """Directed Ruge-Stuben SOC graph S: S[i, j] = 1 iff -a_ij >= theta * max_{k != i}(-a_ik) > 0."""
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
    """Symmetric Vanek-Mandel-Brezina SOC graph: -a_ij >= theta * sqrt(a_ii * a_jj)."""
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
# 3. C/F Coarsening: RS1 & PMIS
# ============================================================================


def coarsen_rs1(S: sp.csr_matrix) -> np.ndarray:
    """Classical Ruge-Stuben first-pass C/F coarsening using a dynamic bucket queue.

    Returns boolean array `is_c` of length n.
    """
    n = S.shape[0]
    ST = S.T.tocsr()
    S_indptr, S_indices = S.indptr, S.indices
    ST_indptr, ST_indices = ST.indptr, ST.indices

    # Initial lambda_i = |S_i^T|
    lam = np.diff(ST_indptr).astype(np.int32)
    s_deg = np.diff(S_indptr).astype(np.int32)

    # state: 0 = U, 1 = C, -1 = F
    state = np.zeros(n, dtype=np.int8)
    max_lam = int(lam.max()) if n > 0 else 0
    buckets: list[set[int]] = [set() for _ in range(max_lam + 8)]

    for i in range(n):
        li = int(lam[i])
        if li == 0 and s_deg[i] == 0:
            state[i] = -1  # isolated / pure Dirichlet node -> F
        elif li > 0:
            buckets[li].add(i)

    # Nodes with lam[i] == 0 and s_deg[i] > 0 remain U in bucket 0 (no need to add to buckets[0]
    # unless incremented later; handled in final sweep).
    cur_max = max_lam
    while cur_max > 0:
        b = buckets[cur_max]
        if not b:
            cur_max -= 1
            continue
        i = b.pop()
        if state[i] != 0:
            continue
        state[i] = 1  # Mark C

        # All undecided j in S_i^T become F
        newly_f: list[int] = []
        for idx in range(ST_indptr[i], ST_indptr[i + 1]):
            j = int(ST_indices[idx])
            if state[j] == 0:
                state[j] = -1
                lj = int(lam[j])
                if lj > 0:
                    buckets[lj].discard(j)
                newly_f.append(j)

        # For each newly F node j, increment lambda of undecided k in S_j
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

        # Decrement lambda of undecided j in S_i (standard RS1)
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

    # Finalize any remaining U nodes: mark F if they have a strong C-neighbor, else C if needed
    # (note: if they have strong F-neighbors that have C-neighbors, ext+i still handles them as F,
    # so only promote if they have no strong neighbor at all in C or F->C)
    is_c = state == 1
    rem_u = np.flatnonzero(state == 0)
    if len(rem_u) > 0:
        has_c = (S @ is_c.astype(np.int8)) > 0
        for u in rem_u:
            if not has_c[u]:
                # Check if any strong neighbor has a C-neighbor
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
    """Parallel Modified Independent Set (PMIS) coarsening on G = S U S^T (De Sterck et al. 2006).

    Returns boolean array `is_c` of length n.
    """
    n = S.shape[0]
    ST = S.T.tocsr()
    st_deg = np.diff(ST.indptr).astype(np.float64)

    # Symmetric strong graph G = S U S^T (binary, no self-loops)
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

    # state: 0 = U, 1 = C, -1 = F
    state = np.zeros(n, dtype=np.int8)
    # Isolated nodes in G become F immediately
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
            # Tie fallback: pick max-weight undecided node
            idx = int(np.argmax(w_active))
            new_c[idx] = True
        state[new_c] = 1
        # All U neighbors in G = S U S^T of new_c become F
        adj_c = (G @ new_c.astype(np.int8)) > 0
        state[u_mask & (~new_c) & adj_c] = -1

    is_c = state == 1
    n_c = int(np.count_nonzero(is_c))
    if n_c == 0 or n_c >= n:
        is_c = np.zeros(n, dtype=bool)
        is_c[::2] = True
    return is_c


# ============================================================================
# 4. Extended+i Distance-2 Interpolation & Row-Sum Preserving Truncation
# ============================================================================


def truncate_prolongator_cf(
    P: sp.csr_matrix,
    is_c: np.ndarray,
    tau_tr: float = 0.10,
    p_max: int = 5,
) -> sp.csr_matrix:
    """Truncate F-rows of a C/F prolongator by relative threshold tau_tr and p_max, preserving row sum."""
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

        # Relative threshold truncation (keep at least max element)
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

    # Precompute for every node k:
    # 1) strong C-neighbors of k (mapped to 0..n_c-1) -> S_C_indptr, S_C_cols
    # 2) negative C-neighbors of k in A (mapped to 0..n_c-1, with values a_kc < 0) -> AN_C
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

    # Also store strong connections as a fast lookup per row: mark strong neighbors via stamp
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

        # Mark strong neighbors S_i
        stamp_s += 1
        s0, s1 = int(S_indptr[i]), int(S_indptr[i + 1])
        for idx in range(s0, s1):
            strong_stamp[S_indices[idx]] = stamp_s

        # Build C_hat_i = C_i U (U_{k in D_i^s} C_k)
        stamp_c += 1
        chat_list: list[int] = []
        # Strong C-neighbors of i
        sc0, sc1 = int(SC_indptr[i]), int(SC_indptr[i + 1])
        for idx in range(sc0, sc1):
            c_id = int(SC_indices[idx])
            if chat_stamp[c_id] != stamp_c:
                chat_stamp[c_id] = stamp_c
                acc[c_id] = 0.0
                chat_list.append(c_id)

        # Scan row i of A: partition off-diagonals into C_i, D_i^s, and D_i^w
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
                    # Add C_j to C_hat_i
                    kc0, kc1 = int(SC_indptr[j]), int(SC_indptr[j + 1])
                    for kidx in range(kc0, kc1):
                        c_id = int(SC_indices[kidx])
                        if chat_stamp[c_id] != stamp_c:
                            chat_stamp[c_id] = stamp_c
                            acc[c_id] = 0.0
                            chat_list.append(c_id)
            else:
                # Weak neighbor -> lump to diagonal
                a_ii_tilde += val

        if not chat_list:
            # Fallback: direct interpolation from any negative C-neighbor in A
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
                # Effective diagonal excluding those C-neighbors: a_ii + sum_{j not in neg_C} a_ij
                denom = float(np.sum(A_data[a0:a1])) + sum_neg_c
                if denom <= 1e-14 * float(diag[i]):
                    denom = max(float(diag[i]), sum_neg_c)
                if denom > 0.0:
                    inv_d = 1.0 / denom
                    # Truncate if needed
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

        # Distribute each strong F-neighbor k in D_i^s onto C_hat_i U {i}
        for k, a_ik in zip(ds_nodes, ds_vals):
            # a_ik < 0, and by symmetry a_ki = a_ik < 0
            sigma_k = a_ik
            kc0, kc1 = int(ANC_indptr[k]), int(ANC_indptr[k + 1])
            for idx in range(kc0, kc1):
                c_id = int(ANC_indices[idx])
                if chat_stamp[c_id] == stamp_c:
                    sigma_k += float(ANC_data[idx])
            if sigma_k >= -1e-30:
                a_ii_tilde += a_ik
                continue
            fac = a_ik / sigma_k  # positive in (0, 1]
            a_ii_tilde += fac * a_ik
            for idx in range(kc0, kc1):
                c_id = int(ANC_indices[idx])
                if chat_stamp[c_id] == stamp_c:
                    acc[c_id] += fac * float(ANC_data[idx])

        # Compute interpolation weights w_ic = -acc[c] / a_ii_tilde
        # Safeguard diagonal on coarse non-M-matrix levels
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


# ============================================================================
# 5. Scale-Invariant Chebyshev-Accelerated Energy Minimization (EM)
# ============================================================================


def energy_minimize_prolongator(
    A: sp.csr_matrix,
    P0: sp.csr_matrix,
    m_steps: int = 5,
    seed: int = 7777,
) -> sp.csr_matrix:
    """Chebyshev-accelerated constrained energy minimization of 0.5*tr(P^T A P) on fixed pattern N.

    Preserves P 1_c = P0 1_c row-wise (hence P_CC = I_C automatically for C/F prolongation).
    Update: P <- P - omega_t * D^{-1} * P_tan(A P), with Chebyshev nodes in [0.20*rho_hat, 1.02*rho_hat].
    """
    P = canonicalize_csr(P0)
    n, n_c = P.shape
    nnz = P.nnz
    if nnz == 0 or m_steps <= 0:
        return P

    indptr = P.indptr
    row_nnz = np.diff(indptr)
    if np.all(row_nnz <= 1):
        return P  # No degrees of freedom to optimize

    diag = A.diagonal()
    inv_diag = np.where(diag > 1e-30, 1.0 / diag, 0.0)

    rho = estimate_rho_dinv_a(A, n_steps=20, seed=seed)
    rho_hat = 1.05 * rho
    a_lo = 0.20 * rho_hat
    b_hi = 1.02 * rho_hat
    theta = (2.0 * np.arange(m_steps, dtype=np.float64) + 1.0) * math.pi / (2.0 * m_steps)
    roots = 0.5 * (a_lo + b_hi) + 0.5 * (b_hi - a_lo) * np.cos(theta)
    omegas = 1.0 / roots
    # Interleave roots for numerical stability
    if m_steps == 5:
        omegas = omegas[[0, 4, 2, 1, 3]]
    elif m_steps == 10:
        omegas = omegas[[0, 9, 4, 5, 2, 7, 1, 8, 3, 6]]

    # Precompute pattern coordinates and row groupings
    p_rows = np.repeat(np.arange(n, dtype=np.int32), row_nnz)
    p_cols = P.indices
    inv_row_nnz = np.where(row_nnz > 0, 1.0 / np.maximum(row_nnz, 1), 0.0)
    # Only rows with >= 2 nonzeros can move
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
        # Row-wise mean of g over pattern N (safe even when trailing rows are empty)
        row_sums = np.bincount(p_rows, weights=g, minlength=n)
        row_means = row_sums * inv_row_nnz
        g_tan = g - row_means[p_rows]
        cur_data = cur_data - (omega * active_row_scale[p_rows]) * g_tan
        if step_idx + 1 < m_steps:
            g = _sample_ap(cur_data)

    # Monotonicity & finite safeguard
    g_fin = _sample_ap(cur_data)
    e_fin = float(np.dot(cur_data, g_fin))
    if math.isfinite(e_fin) and np.all(np.isfinite(cur_data)) and e_fin <= e0 * (1.0 + 1e-10):
        best_data = cur_data

    P_out = sp.csr_matrix((best_data, p_cols.copy(), indptr.copy()), shape=(n, n_c))
    return canonicalize_csr(P_out)


# ============================================================================
# 6. Exact Independent Set Schur Elimination (Family B)
# ============================================================================


def try_exact_elimination(
    A: sp.csr_matrix,
    d_max: int,
    rho_fill: float,
    gamma_max: float,
    n_coarse_max: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray] | None:
    """Attempt exact independent set Schur elimination on level 0 (Livne & Brandt 2012 §3.1).

    Returns (P0, A1, is_c) if all acceptance criteria hold, else None.
    """
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    deg = np.diff(indptr) - 1  # off-diagonal degree

    cand = np.flatnonzero(deg <= d_max)
    if len(cand) < int(0.15 * n):
        return None
    # Process lowest-degree candidates first to minimize Schur fill-in
    order = cand[np.argsort(deg[cand], kind='mergesort')]

    # Greedy maximal independent set among deg <= d_max
    state = np.zeros(n, dtype=np.int8)  # 0=free, 1=F (elim), 2=C (blocked)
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

    # Construct P0 = [-D_FF^{-1} A_FC ; I_C] in original indexing
    diag = A.diagonal()
    rows_A = np.repeat(np.arange(n, dtype=np.int32), np.diff(indptr))
    cols_A = indices
    # Entries (i, j) with i in F and j in C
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

    # Exact budget margin check from SELECTION.md
    if n_c <= n_coarse_max:
        est_work = 3.0 + 2.0 * float(P0.nnz) / float(A.nnz) + float(n_c * n_c) / float(A.nnz)
    else:
        est_work = 3.0 + 2.0 * float(P0.nnz) / float(A.nnz) + 5.0 * fill_ratio
    if est_work > gamma_max:
        return None

    return P0, A1, is_c


# ============================================================================
# 7. Filtered-Matrix Smoothed Aggregation (SA-AMG, Family C)
# ============================================================================


def safe_truncate_sa_prolongator(P: sp.csr_matrix, own_col: np.ndarray, max_per_row: int) -> sp.csr_matrix:
    """Truncate SA prolongator keeping own aggregate column and preserving row sum."""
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
    """Size-bounded, ascending-strong-degree, hub-safe MIS aggregation (Vanek-Mandel-Brezina 1996)."""
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-30)
    sqrt_d = np.sqrt(diag)

    # Full matrix degree for hub detection
    deg_a = np.diff(A.indptr) - 1
    med_deg = float(np.median(deg_a)) if n > 0 else 0.0
    hub_thr = max(16.0, 4.0 * med_deg)
    is_hub = deg_a >= hub_thr

    # Build strong neighbor weights from A restricted to S
    S_bin = S.tocsr()
    # Extract normalized weights -a_ij / sqrt(a_ii a_jj) on edges of S
    A_S = A.multiply(S_bin).tocsr()
    A_S.sort_indices()
    s_indptr, s_indices, s_data = A_S.indptr, A_S.indices, A_S.data
    s_deg = np.diff(s_indptr)

    order = np.argsort(s_deg, kind='mergesort')
    agg = -np.ones(n, dtype=np.int32)
    agg_size: list[int] = []
    agg_is_hub: list[bool] = []
    n_c = 0

    # Protect hubs: keep each hub as a singleton aggregate so it never merges across communities
    for u in np.flatnonzero(is_hub):
        agg[int(u)] = n_c
        agg_size.append(1)
        agg_is_hub.append(True)
        n_c += 1

    # Pass 1: MIS seeding among non-hubs in ascending strong-degree order
    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        # Check if any strong non-hub neighbor is already aggregated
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
        # Seed new aggregate with u and up to max_agg - 1 strongest unaggregated neighbors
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

    # Pass 2: Absorb remaining unaggregated non-hub nodes into strongest non-hub aggregate (< max_agg)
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

    # Pass 3: Form new size-bounded aggregates from any remaining unaggregated nodes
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

    # Pass 4: If coarsening is too slow (> 0.65*n), merge non-hub singletons along strongest negative edge in A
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
        inv = (np.arange(n, dtype=np.int32) // 2)
        n_c = int(inv.max()) + 1

    own_col = inv.astype(np.int32, copy=False)
    P0 = canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), own_col)), shape=(n, n_c))
    )
    return P0, own_col


def build_filtered_matrix(A: sp.csr_matrix, S: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """Build Vanek-Mandel-Brezina filtered matrix A_F with weak off-diagonals lumped to diagonal.

    Guarantees A_F 1 = A 1 for active rows; inactive rows (d_F <= 0 or no strong edges) get inv_dF = 0.
    """
    n = A.shape[0]
    diag = A.diagonal()
    row_sum_A = np.asarray(A.sum(axis=1)).ravel()

    # Keep only strong off-diagonal entries
    A_off = A.copy()
    A_off.setdiag(0.0)
    A_off.eliminate_zeros()
    AF_off = A_off.multiply(S).tocsr()
    AF_off.eliminate_zeros()

    sum_strong_off = np.asarray(AF_off.sum(axis=1)).ravel()
    # d_F = a_ii + sum_{weak} a_ij = (A 1)_i - sum_{strong} a_ij
    d_F = row_sum_A - sum_strong_off

    # Active rows: have strong off-diagonals and safely positive d_F
    s_nnz = np.diff(AF_off.indptr)
    active = (s_nnz > 0) & (d_F > 1e-12 * np.maximum(diag, 1e-30))
    d_F_safe = np.where(active, d_F, diag)
    inv_dF = np.where(active, 1.0 / d_F_safe, 0.0)

    # Zero out AF_off on inactive rows so inactive rows stay unsmoothed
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
    """Filtered-matrix damped Jacobi prolongator smoothing: (I - (4/(3*rho_hat)) D_F^{-1} A_F)^passes P0."""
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
# 8. Cycle Scheduling & Safety Fallback
# ============================================================================


def schedule_cycle(
    A_list: list[sp.csr_matrix],
    P_list: list[sp.csr_matrix],
    gamma_max: float,
    strategy: str = 'w_fine_then_sweeps',
    is_exact_elim: list[bool] | None = None,
    max_nu: int = 4,
) -> tuple[list[int], list[int]]:
    """Pre-registered cycle scheduling strategies (SELECTION.md §3.4)."""
    L = len(P_list)
    gammas = [1] * L
    nus = [1] * L
    if is_exact_elim is None:
        is_exact_elim = [False] * L

    def _fits() -> bool:
        return work_ratio(A_list, P_list, nus, gammas) <= gamma_max - 1e-9

    if strategy == 'sweeps_fine_then_w':
        # 1. Upgrade nu = 2 on the finest non-exact-elim level
        for lv in range(L):
            if not is_exact_elim[lv]:
                nus[lv] = 2
                if not _fits():
                    nus[lv] = 1
                break
        # 2. Upgrade gamma_l = 2 for l = 1..L-2, then l = 0
        for lv in range(1, L - 1):
            gammas[lv] = 2
            if not _fits():
                gammas[lv] = 1
        if L >= 2:
            gammas[0] = 2
            if not _fits():
                gammas[0] = 1
        # 3. Round-robin sweep upgrades from fine to coarse up to max_nu
        for target_nu in range(2, max_nu + 1):
            for lv in range(L):
                if is_exact_elim[lv] or nus[lv] >= target_nu:
                    continue
                prev = nus[lv]
                nus[lv] = target_nu
                if not _fits():
                    nus[lv] = prev
    else:
        # w_fine_then_sweeps (default)
        # 1. Upgrade gamma_l = 2 for l = 1..L-2, then l = 0
        for lv in range(1, L - 1):
            gammas[lv] = 2
            if not _fits():
                gammas[lv] = 1
        if L >= 2:
            gammas[0] = 2
            if not _fits():
                gammas[0] = 1
        # 2. Round-robin sweep upgrades from fine to coarse up to max_nu
        for target_nu in range(2, max_nu + 1):
            for lv in range(L):
                if is_exact_elim[lv]:
                    continue
                prev = nus[lv]
                nus[lv] = target_nu
                if not _fits():
                    nus[lv] = prev

    return nus, gammas


def make_chebyshev_meta(A: sp.csr_matrix, degree: int, nu: int, gamma: int) -> dict[str, Any]:
    """Chebyshev polynomial smoother spec (Adams et al. JCP 2003; SELECTION.md §3.3).

    Uses 25-step power iteration for lambda_max(D^{-1/2} A D^{-1/2}), interval [0.08, 1.06] * lmax_hat,
    and guarantees strict stability against the 20-step evaluator lower bound.
    """
    lam25 = estimate_rho_dinv_a(A, n_steps=25, seed=7777)
    lam20 = estimate_rho_dinv_a(A, n_steps=20, seed=7777)
    lam_hat = max(lam25, lam20, 1e-6)
    lmin = 0.08 * lam_hat
    lmax = 1.06 * lam_hat
    k = int(degree)
    theta = (2.0 * np.arange(k, dtype=np.float64) + 1.0) * math.pi / (2.0 * k)
    for _ in range(5):
        roots = 0.5 * (lmax + lmin) + 0.5 * (lmax - lmin) * np.cos(theta)
        poly_val = abs(float(np.prod(1.0 - lam_hat / roots)))
        if poly_val < 0.98:
            break
        lmax *= 1.10
        lmin = min(lmin, 0.08 * lmax)
    return {
        'smoother': 'chebyshev',
        'degree': k,
        'nu': int(nu),
        'lmin': float(lmin),
        'lmax': float(lmax),
        'gamma': int(gamma),
    }


def schedule_cycle_cheb(
    A_list: list[sp.csr_matrix],
    P_list: list[sp.csr_matrix],
    degrees: list[int],
    gamma_max: float,
    strategy: str = 'w_fine_then_sweeps',
    max_eff: int = 4,
) -> tuple[list[int], list[int], list[int]]:
    """Schedule (degrees, nus, gammas) for Chebyshev smoother with effective sweeps = nu * degree <= max_eff."""
    L = len(P_list)
    degs = list(degrees)
    nus = [1] * L
    gammas = [1] * L

    def _eff() -> list[int]:
        return [int(n_l * d_l) for n_l, d_l in zip(nus, degs)]

    def _fits() -> bool:
        return work_ratio(A_list, P_list, _eff(), gammas) <= gamma_max - 1e-9

    # If initial degree=2 exceeds budget, downgrade coarse-to-fine to degree=1 until legal
    if not _fits():
        for lv in range(L - 1, -1, -1):
            if degs[lv] > 1:
                degs[lv] = 1
                if _fits():
                    break

    if strategy == 'sweeps_fine_then_w':
        if L > 0 and (nus[0] + 1) * degs[0] <= max_eff:
            nus[0] += 1
            if not _fits():
                nus[0] -= 1
        for lv in range(1, L - 1):
            gammas[lv] = 2
            if not _fits():
                gammas[lv] = 1
        if L >= 2:
            gammas[0] = 2
            if not _fits():
                gammas[0] = 1
        for target_eff in range(2, max_eff + 1):
            for lv in range(L):
                if nus[lv] * degs[lv] >= target_eff:
                    continue
                if (nus[lv] + 1) * degs[lv] > max_eff:
                    continue
                nus[lv] += 1
                if not _fits():
                    nus[lv] -= 1
    else:
        for lv in range(1, L - 1):
            gammas[lv] = 2
            if not _fits():
                gammas[lv] = 1
        if L >= 2:
            gammas[0] = 2
            if not _fits():
                gammas[0] = 1
        for target_eff in range(2, max_eff + 1):
            for lv in range(L):
                if nus[lv] * degs[lv] >= target_eff:
                    continue
                if (nus[lv] + 1) * degs[lv] > max_eff:
                    continue
                nus[lv] += 1
                if not _fits():
                    nus[lv] -= 1

    return degs, nus, gammas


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
        agg = (np.arange(n, dtype=np.int32) // 2)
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
    """Guaranteed-legal fallback: double-pairwise + strong_rcm SSOR, or triple-pairwise L1-Jacobi."""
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

    # Ultra-lean triple-pairwise V(1,1) L1-Jacobi safety fallback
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


def _check_spd_coarse(A_L: sp.csr_matrix) -> bool:
    try:
        np.linalg.cholesky(A_L.toarray())
        return True
    except np.linalg.LinAlgError:
        return False


# ============================================================================
# 9. Unified Hierarchy Builders for Families A, B, C
# ============================================================================


@dataclass
class CFConfig:
    coarsening: str  # 'rs1' or 'pmis'
    theta: float = 0.25
    tau_tr: float = 0.10
    use_em: bool = False
    em_steps: int = 5
    p_max_lean: int = 3
    p_max_std: int = 5
    agg2_lv0: bool = False
    elim_dmax: int | None = None
    elim_rho_fill: float = 1.05
    omega_ssor: float = 1.00
    ordering: str = 'cf_strong_rcm'  # 'cf_strong_rcm' or 'strong_rcm'
    schedule: str = 'w_fine_then_sweeps'
    smoother: str = 'ssor'  # 'ssor', 'chebyshev', 'l1_jacobi'


def build_cf_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: CFConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Build strict Galerkin hierarchy for Family A (RS1/PMIS/Agg2) and Family B (Elim+RS1/PMIS)."""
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

    def _build_single_level_P(
        Mat: sp.csr_matrix,
        S: sp.csr_matrix,
        is_c: np.ndarray,
        p_max_cur: int,
        lvl: int,
    ) -> sp.csr_matrix:
        P_loc = build_exti_prolongator(Mat, S, is_c, tau_tr=cfg.tau_tr, p_max=p_max_cur)
        if cfg.use_em and p_max_cur >= 2:
            P_loc = energy_minimize_prolongator(Mat, P_loc, m_steps=cfg.em_steps, seed=7777 + 17 * lvl)
        return P_loc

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
        # Optional level-0 exact independent set Schur elimination
        if lv == 0 and cfg.elim_dmax is not None:
            elim = try_exact_elimination(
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

        # Standard C/F level (or lv0 Agg2)
        if lv == 0 and cfg.agg2_lv0:
            P_raw, is_c = _build_agg2_lv0(A, p_max_base)
            P_cand = energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=7777) if (cfg.use_em and p_max_base >= 2) else P_raw
        else:
            S_cur, is_c = _coarsen_step(A, lv)
            P_raw = build_exti_prolongator(A, S_cur, is_c, tau_tr=cfg.tau_tr, p_max=p_max_base)
            P_cand = energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=7777 + 17 * lv) if (cfg.use_em and p_max_base >= 2) else P_raw

        A_next = symmetrize_galerkin(P_cand, A)

        # Budget-aware per-level tightening (SELECTION.md §3.4)
        base_mult_lv = 5.0 if (cfg.smoother == 'chebyshev' and ((not is_lean) or lv >= 1)) else 3.0
        tail_mult = 5.0 if cfg.smoother == 'chebyshev' else 3.0

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = base_mult_lv * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            # Conservative V(1,1) remaining-levels tail estimate
            return work_so_far + lv_w + 1.35 * (tail_mult * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        tight_trigger = (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96)

        if tight_trigger:
            # Progressively tighten p_max on this level only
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

        # If still over budget or coarsening stalled, switch this level to aggressive double-pairwise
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
                is_c = None  # aggregation level -> use strong_rcm

        if cfg.smoother == 'ssor':
            if is_c is not None and cfg.ordering == 'cf_strong_rcm':
                perms.append(cf_strong_rcm(A, is_c))
            else:
                perms.append(strong_rcm(A))
        else:
            perms.append(None)

        P_list.append(P_cand)
        A_list.append(A_next)
        is_exact_elim.append(False)
        work_so_far += base_mult_lv * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    # Verify legality (n_L <= n_coarse_max, SPD coarsest, exact V(1,1) within budget)
    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    if cfg.smoother == 'chebyshev':
        init_degs = [1 if (is_lean and lv_i == 0) else 2 for lv_i in range(len(P_list))]
        degs, nus, gammas = schedule_cycle_cheb(
            A_list, P_list, init_degs, gamma_max, strategy=cfg.schedule, max_eff=4
        )
        metas = [
            make_chebyshev_meta(A_list[lv_i], deg, nu, g)
            for lv_i, (deg, nu, g) in enumerate(zip(degs, nus, gammas))
        ]
        return P_list, metas, perms

    nus, gammas = schedule_cycle(
        A_list,
        P_list,
        gamma_max,
        strategy=cfg.schedule,
        is_exact_elim=is_exact_elim,
        max_nu=4,
    )
    if cfg.smoother == 'l1_jacobi':
        metas = [{'smoother': 'l1_jacobi', 'nu': int(nu), 'gamma': int(g)} for nu, g in zip(nus, gammas)]
        return P_list, metas, perms

    metas = []
    for lv_idx, (nu, g) in enumerate(zip(nus, gammas)):
        om = 1.00 if is_exact_elim[lv_idx] else cfg.omega_ssor
        metas.append({'smoother': 'ssor', 'nu': int(nu), 'omega': float(om), 'gamma': int(g)})
    return P_list, metas, perms


@dataclass
class SAConfig:
    theta: float = 0.08
    max_agg: int = 6
    use_em: bool = False
    em_steps: int = 5
    max_row_lean: int = 3
    max_row_std: int = 5
    omega_ssor: float = 1.15
    schedule: str = 'w_fine_then_sweeps'
    smoother: str = 'ssor'  # 'ssor', 'chebyshev', 'l1_jacobi'
    smooth_passes: int = 1


def build_sa_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: SAConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Build strict Galerkin hierarchy for Family C (Filtered-Matrix SA-AMG + optional EM)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = cfg.max_row_lean if is_lean else cfg.max_row_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = symmetric_sa_soc_graph(A, cfg.theta)
        P0, own_col = sa_mis_aggregate(A, S, max_agg=cfg.max_agg)
        P_raw = filtered_jacobi_smooth_P(
            A, S, P0, own_col, max_row=mr_base, seed=7777 + 23 * lv, passes=cfg.smooth_passes
        )
        P_cand = energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=8888 + 23 * lv) if (cfg.use_em and mr_base >= 2) else P_raw
        A_next = symmetrize_galerkin(P_cand, A)

        base_mult_lv = 5.0 if (cfg.smoother == 'chebyshev' and ((not is_lean) or lv >= 1)) else 3.0
        tail_mult = 5.0 if cfg.smoother == 'chebyshev' else 3.0

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = base_mult_lv * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (tail_mult * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for mr_try in [mr for mr in (6, 5, 4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_try = safe_truncate_sa_prolongator(P_raw, own_col, max_per_row=mr_try)
                    if cfg.use_em:
                        P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=8888 + 23 * lv)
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

        perms.append(strong_rcm(A) if cfg.smoother == 'ssor' else None)
        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += base_mult_lv * float(A.nnz) + 2.0 * float(P_cand.nnz)
        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    if cfg.smoother == 'chebyshev':
        init_degs = [1 if (is_lean and lv_i == 0) else 2 for lv_i in range(len(P_list))]
        degs, nus, gammas = schedule_cycle_cheb(
            A_list, P_list, init_degs, gamma_max, strategy=cfg.schedule, max_eff=4
        )
        metas = [
            make_chebyshev_meta(A_list[lv_i], deg, nu, g)
            for lv_i, (deg, nu, g) in enumerate(zip(degs, nus, gammas))
        ]
        return P_list, metas, perms

    nus, gammas = schedule_cycle(
        A_list,
        P_list,
        gamma_max,
        strategy=cfg.schedule,
        max_nu=4,
    )
    if cfg.smoother == 'l1_jacobi':
        metas = [{'smoother': 'l1_jacobi', 'nu': int(nu), 'gamma': int(g)} for nu, g in zip(nus, gammas)]
        return P_list, metas, perms

    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


# ============================================================================
# 10. Tier 3: Enhanced LAMG & Bootstrap AMG (BAMG LSI) — Family D
# ============================================================================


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
    X = X / np.maximum(nrms, 1e-15)
    return X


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

    # Hub protection: hubs never merge into other aggregates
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

    # Merge stranded non-hub singletons if coarsening is slow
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
        inv = (np.arange(n, dtype=np.int32) // 2)
        n_c = int(inv.max()) + 1

    own_col = inv.astype(np.int32, copy=False)
    P0 = canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), own_col)), shape=(n, n_c))
    )
    return P0, own_col


@dataclass
class LAMGConfig:
    K: int = 6
    nu_tv: int = 5
    tau_soc: float = 0.08
    max_agg: int = 4
    em_steps: int = 5
    max_row_lean: int = 3
    max_row_std: int = 5
    omega_ssor: float = 1.15
    schedule: str = 'w_fine_then_sweeps'


def build_lamg_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: LAMGConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Enhanced LAMG: ordered SSOR test vectors + hub-safe affinity agg + filtered pattern + EM."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = cfg.max_row_lean if is_lean else cfg.max_row_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        perm = strong_rcm(A)
        X = _ssor_relaxed_test_vectors(A, perm, K=cfg.K, nu=cfg.nu_tv, include_const=False, seed=17 + 13 * lv)
        P0, own_col = lamg_affinity_aggregate(A, X, tau_soc=cfg.tau_soc, max_agg=cfg.max_agg)
        S_filt = symmetric_sa_soc_graph(A, cfg.tau_soc)
        P_raw = filtered_jacobi_smooth_P(A, S_filt, P0, own_col, max_row=mr_base, seed=7777 + 29 * lv)
        P_cand = (
            energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=8888 + 29 * lv)
            if (cfg.em_steps > 0 and mr_base >= 2)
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
            for mr_try in [mr for mr in (4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_try = safe_truncate_sa_prolongator(P_raw, own_col, max_per_row=mr_try)
                    if cfg.em_steps > 0:
                        P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=8888 + 29 * lv)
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
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


def build_bamg_lsi_prolongator(
    A: sp.csr_matrix,
    P_pattern: sp.csr_matrix,
    is_c: np.ndarray,
    X: np.ndarray,
    ridge: float = 1e-10,
) -> sp.csr_matrix:
    """Constrained energy-weighted Least-Squares Interpolation (Brandt et al. SISC 2011).

    Solves per-F-row weighted least squares on the distance-2 C-neighborhood pattern of P_pattern,
    preserving row sum (P 1_c)_i = (P_pattern 1_c)_i with ridge regularization.
    """
    P = canonicalize_csr(P_pattern)
    n, n_c = P.shape
    c_nodes = np.flatnonzero(is_c)
    if len(c_nodes) != n_c:
        return P

    # Energy weights omega_k = 1 / mu_k where mu_k = (x_k^T A x_k) / (x_k^T D x_k)
    diag = np.maximum(A.diagonal(), 1e-30)
    AX = A @ X
    num = np.sum(X * AX, axis=0)
    den = np.sum((X * X) * diag[:, None], axis=0)
    mu = np.maximum(num / np.maximum(den, 1e-30), 1e-30)
    med_mu = float(np.median(mu))
    # Cap dynamic range of weights to prevent single near-nullspace vector from causing rank-1 collapse
    inv_mu = 1.0 / np.maximum(mu, 1e-3 * max(med_mu, 1e-12))
    omega = inv_mu / max(float(np.mean(inv_mu)), 1e-30)
    Xw = X * np.sqrt(omega)[None, :]  # (n, K)

    indptr = P.indptr
    indices = P.indices
    data = P.data.copy()
    row_nnz = np.diff(indptr)

    # Process F-rows batched by row length q >= 2
    max_q = int(row_nnz.max()) if n > 0 else 0
    for q in range(2, max_q + 1):
        f_rows = np.flatnonzero((~is_c) & (row_nnz == q))
        m_q = len(f_rows)
        if m_q == 0:
            continue
        starts = indptr[f_rows]
        offsets = starts[:, None] + np.arange(q, dtype=np.int32)[None, :]
        col_ids = indices[offsets]  # (m_q, q) in 0..n_c-1
        w_init = data[offsets]  # (m_q, q)
        s_target = np.sum(w_init, axis=1)  # (m_q,)

        # Global node indices of C-neighbors
        c_global = c_nodes[col_ids]  # (m_q, q)
        VC = Xw[c_global]  # (m_q, q, K)
        y = Xw[f_rows]  # (m_q, K)

        G = np.einsum('mqk,mrk->mqr', VC, VC)  # (m_q, q, q)
        b = np.einsum('mqk,mk->mq', VC, y)  # (m_q, q)

        # Scale-invariant ridge regularization: ridge * max(trace(G)/q, 1e-30)
        tr_G = np.einsum('mqq->m', G) / float(q)
        reg = ridge * np.maximum(tr_G, 1e-30)
        G[:, np.arange(q), np.arange(q)] += reg[:, None]

        rhs = np.empty((m_q, q, 2), dtype=np.float64)
        rhs[:, :, 0] = b
        rhs[:, :, 1] = 1.0

        try:
            sol = np.linalg.solve(G, rhs)  # (m_q, q, 2)
        except np.linalg.LinAlgError:
            # Rare singular batch fallback: stronger ridge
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

        # Stability safeguard: prevent extreme oscillatory weights on nearly collinear test vectors
        l1_w = np.sum(np.abs(w_lsi), axis=1)
        l1_cap = 2.5 * np.maximum(np.abs(s_target), 1.0)
        ok = valid_s1 & np.all(np.isfinite(w_lsi), axis=1) & (l1_w <= l1_cap)

        w_final = np.where(ok[:, None], w_lsi, w_init)
        data[offsets] = w_final

    P_out = sp.csr_matrix((data, indices.copy(), indptr.copy()), shape=(n, n_c))
    return canonicalize_csr(P_out)


@dataclass
class BAMGConfig:
    coarsening: str = 'pmis'
    theta: float = 0.25
    tau_tr: float = 0.10
    K: int = 8
    nu_tv: int = 6
    ridge: float = 1e-10
    p_max_lean: int = 3
    p_max_std: int = 5
    omega_ssor: float = 1.00
    schedule: str = 'w_fine_then_sweeps'


def build_bamg_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: BAMGConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Bootstrap AMG (BAMG): K=8 energy-weighted smooth test vectors + PMIS/RS1 + constrained LSI."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = cfg.p_max_lean if is_lean else cfg.p_max_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = classical_soc_graph(A, cfg.theta)
        if cfg.coarsening == 'rs1':
            is_c = coarsen_rs1(S)
        else:
            is_c = coarsen_pmis(S, seed=101 + 31 * lv)

        rcm = strong_rcm(A)
        X = _ssor_relaxed_test_vectors(A, rcm, K=cfg.K, nu=cfg.nu_tv, include_const=True, seed=42 + 19 * lv)

        P_pat = build_exti_prolongator(A, S, is_c, tau_tr=cfg.tau_tr, p_max=p_max_base)
        P_cand = build_bamg_lsi_prolongator(A, P_pat, is_c, X, ridge=cfg.ridge)
        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if (not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96):
            for pm_try in [pm for pm in (4, 3, 2, 1) if pm < p_max_base]:
                P_sub = truncate_prolongator_cf(P_pat, is_c, tau_tr=cfg.tau_tr, p_max=pm_try)
                P_try = build_bamg_lsi_prolongator(A, P_sub, is_c, X, ridge=cfg.ridge) if pm_try >= 2 else P_sub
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
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


# ============================================================================
# 10b. Remaining Pre-Registered Single Methods: AlphaSA (#26), Notay QC (#27-29), CR-AMG (#30-32)
# ============================================================================


def alphasa_aggregate(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    X: np.ndarray,
    max_agg: int = 5,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Hub-safe size-bounded MIS aggregation combining SA strength with test-vector affinity."""
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-30)
    sqrt_d = np.sqrt(diag)
    x_norm_sq = np.sum(X * X, axis=1) + 1e-30

    deg_a = np.diff(A.indptr) - 1
    med_deg = float(np.median(deg_a)) if n > 0 else 0.0
    is_hub = (deg_a > 4.0 * med_deg) & (deg_a >= 16)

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

    def _edge_score(u: int, v: int, neg_a_uv: float) -> float:
        st = neg_a_uv / (float(sqrt_d[u]) * float(sqrt_d[v]))
        dot = float(np.dot(X[u], X[v]))
        aff = (dot * dot) / (float(x_norm_sq[u]) * float(x_norm_sq[v]))
        return st * (0.25 + 0.75 * aff)

    # Pass 1: MIS seeding in ascending strong degree
    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        blocked = False
        cands: list[tuple[float, int]] = []
        for k in range(s0, s1):
            v = int(s_indices[k])
            if v == u or is_hub[v]:
                continue
            if agg[v] >= 0:
                blocked = True
                break
            cands.append((_edge_score(u, v, -float(s_data[k])), v))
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

    # Pass 2: Absorb remaining non-hub nodes into highest-scoring neighbor aggregate (< max_agg)
    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        best_a = -1
        best_sc = -1.0
        for k in range(s0, s1):
            v = int(s_indices[k])
            if v == u:
                continue
            av = int(agg[v])
            if av >= 0 and (not agg_is_hub[av]) and agg_size[av] < max_agg:
                sc = _edge_score(u, v, -float(s_data[k]))
                if sc > best_sc:
                    best_sc = sc
                    best_a = av
        if best_a >= 0:
            agg[u] = best_a
            agg_size[best_a] += 1

    # Pass 3: New size-bounded aggregates from remaining unaggregated nodes
    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        a_id = n_c
        agg[u] = a_id
        sz = 1
        s0, s1 = int(s_indptr[u]), int(s_indptr[u + 1])
        cands2: list[tuple[float, int]] = []
        for k in range(s0, s1):
            v = int(s_indices[k])
            if v != u and agg[v] < 0:
                cands2.append((_edge_score(u, v, -float(s_data[k])), v))
        if len(cands2) > max_agg - 1:
            cands2.sort(key=lambda x: -x[0])
            cands2 = cands2[: max_agg - 1]
        for _, v in cands2:
            agg[v] = a_id
            sz += 1
        agg_size.append(sz)
        agg_is_hub.append(False)
        n_c += 1

    # Pass 4: Merge stranded non-hub singletons if coarsening is slow
    if n_c > int(0.65 * n):
        A_indptr, A_indices, A_data = A.indptr, A.indices, A.data
        for u_np in order:
            u = int(u_np)
            au = int(agg[u])
            if agg_is_hub[au] or agg_size[au] > 1:
                continue
            best_a = -1
            best_sc = -1.0
            for k in range(A_indptr[u], A_indptr[u + 1]):
                v = int(A_indices[k])
                if v == u:
                    continue
                av = int(agg[v])
                if av == au or agg_is_hub[av] or agg_size[av] >= max_agg:
                    continue
                w = -float(A_data[k])
                if w > 0.0:
                    sc = _edge_score(u, v, w)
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
        inv = (np.arange(n, dtype=np.int32) // 2)
        n_c = int(inv.max()) + 1

    own_col = inv.astype(np.int32, copy=False)
    P0 = canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), own_col)), shape=(n, n_c))
    )
    return P0, own_col


@dataclass
class AlphaSAConfig:
    theta: float = 0.08
    max_agg: int = 5
    n_slow: int = 4
    n_smooth: int = 3
    v_steps: int = 2
    em_steps: int = 5
    max_row_lean: int = 3
    max_row_std: int = 5
    omega_ssor: float = 1.15
    schedule: str = 'w_fine_then_sweeps'


def build_alphasa_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: AlphaSAConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Adaptive Smoothed Aggregation (alphaSA; Brezina et al. SIAM Rev. 2005; SELECTION.md #26)."""
    A_init = canonicalize_csr(A0)
    n0 = A_init.shape[0]

    # Step 1: Initial SA V(1,1) hierarchy to expose slowest-converging error modes
    init_cfg = SAConfig(
        theta=cfg.theta,
        max_agg=cfg.max_agg,
        use_em=False,
        max_row_lean=cfg.max_row_lean,
        max_row_std=cfg.max_row_std,
        omega_ssor=cfg.omega_ssor,
        schedule='w_fine_then_sweeps',
    )
    P_init, m_init, perm_init = build_sa_hierarchy(A_init, n_coarse_max, gamma_max, init_cfg)
    # Use V(1,1) cycle for fast error-mode exposure
    m_v11 = [{'smoother': m['smoother'], 'nu': 1, 'omega': m.get('omega', cfg.omega_ssor), 'gamma': 1} for m in m_init]

    rng_slow = np.random.default_rng(131)
    X_slow = rng_slow.standard_normal((n0, cfg.n_slow))
    try:
        ev_init = _FastPortfolioEvaluator(
            A_init, P_init, m_v11, perm_init, n_coarse_max=n_coarse_max, gamma_max=1e9
        )
        for col in range(cfg.n_slow):
            x = X_slow[:, col]
            for _ in range(cfg.v_steps):
                x = x - ev_init.apply(A_init @ x)
            nrm = float(np.linalg.norm(x))
            X_slow[:, col] = x / max(nrm, 1e-15)
    except Exception:
        perm0_fb = strong_rcm(A_init)
        X_slow = _ssor_relaxed_test_vectors(A_init, perm0_fb, K=cfg.n_slow, nu=5, seed=131)

    perm0 = strong_rcm(A_init)
    X_sm = _ssor_relaxed_test_vectors(A_init, perm0, K=cfg.n_smooth, nu=4, include_const=False, seed=137)
    X = np.hstack([X_slow, X_sm])

    # Step 2: Re-aggregate level-by-level combining affinity + strength, then filtered Jacobi + EM
    A = A_init
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = cfg.max_row_lean if is_lean else cfg.max_row_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        perm = perm0 if lv == 0 else strong_rcm(A)
        S = symmetric_sa_soc_graph(A, cfg.theta)
        P0, own_col = alphasa_aggregate(A, S, X, max_agg=cfg.max_agg)
        P_raw = filtered_jacobi_smooth_P(A, S, P0, own_col, max_row=mr_base, seed=7777 + 37 * lv)
        P_cand = (
            energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=8888 + 37 * lv)
            if (cfg.em_steps > 0 and mr_base >= 2)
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
            for mr_try in [mr for mr in (4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_try = safe_truncate_sa_prolongator(P_raw, own_col, max_per_row=mr_try)
                    if cfg.em_steps > 0:
                        P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=8888 + 37 * lv)
                An_try = symmetrize_galerkin(P_try, A)
                if np.all(An_try.diagonal() > 0.0) and np.all(np.isfinite(An_try.data)):
                    P_cand = P_try
                    A_next = An_try
                    valid_diag = True
                    if _est_total(P_cand, A_next) <= budget_units * 0.96:
                        break

        used_p0 = P0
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
                used_p0 = P_dp

        perms.append(perm)
        P_list.append(P_cand)
        A_list.append(A_next)
        work_so_far += 3.0 * float(A.nnz) + 2.0 * float(P_cand.nnz)

        # Restrict test vectors to coarse level and smooth briefly
        if A_next.shape[0] > n_coarse_max:
            col_cnt = np.maximum(np.asarray(used_p0.sum(axis=0)).ravel(), 1.0)
            X_c = (used_p0.T @ X) / col_cnt[:, None]
            # 2 SSOR sweeps on A_next to keep test vectors algebraically smooth
            perm_c = strong_rcm(A_next)
            P_ord = sp.csr_matrix(
                (np.ones(A_next.shape[0], dtype=np.float64), (np.arange(A_next.shape[0], dtype=np.int32), perm_c)),
                shape=A_next.shape,
            )
            Ao_c = canonicalize_csr(P_ord @ A_next @ P_ord.T)
            L_c = sp.tril(Ao_c, format='csr')
            L_c.sort_indices()
            U_c = L_c.T.tocsr()
            U_c.sort_indices()
            Xo_c = X_c[perm_c].copy()
            for _ in range(2):
                Xo_c = Xo_c + spla.spsolve_triangular(L_c, -(Ao_c @ Xo_c), lower=True)
                Xo_c = Xo_c + spla.spsolve_triangular(U_c, -(Ao_c @ Xo_c), lower=False)
            X_next = np.empty_like(Xo_c)
            X_next[perm_c] = Xo_c
            X_next /= np.maximum(np.linalg.norm(X_next, axis=0, keepdims=True), 1e-15)
            X = X_next

        A = A_next
        lv += 1

    if (
        len(P_list) == 0
        or A_list[-1].shape[0] > n_coarse_max
        or (not _check_spd_coarse(A_list[-1]))
        or work_ratio(A_list, P_list, [1] * len(P_list), [1] * len(P_list)) > gamma_max - 1e-9
    ):
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


def notay_qc_pairwise_pass(
    A: sp.csr_matrix,
    beta: float = 8.0,
    theta_soc: float = 0.08,
) -> sp.csr_matrix:
    """Napov & Notay (SISC 34, 2012, Eq. 3.2 & Alg. 4.1) quality-controlled pairwise pass.

    Two-grid quality factor:
        mu(i, j) = [ (1/a_ii + 1/a_jj) * (w_ij + s_i*s_j/(s_i + s_j)) ]^{-1} <= beta,
    with hub protection and symmetric SOC filtering.
    """
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-30)
    sqrt_d = np.sqrt(diag)
    inv_d = 1.0 / diag
    # Diagonal surplus s_i = max(0, a_ii - sum_{k != i} |a_ik|) (= exact row sum on SWCDDM)
    abs_row_sum = np.asarray(np.abs(A).sum(axis=1)).ravel()
    s_vec = np.maximum(0.0, 2.0 * diag - abs_row_sum)

    deg = np.diff(A.indptr) - 1
    med_deg = float(np.median(deg)) if n > 0 else 0.0
    is_hub = (deg > 4.0 * med_deg) & (deg >= 16)

    # Vectorized computation of quality factor mu(i, j) on SOC-filtered non-hub negative edges
    r, c, w, _ = _neg_offdiag_coo(A)
    if len(r) > 0:
        soc_ok = (w >= theta_soc * sqrt_d[r] * sqrt_d[c]) & (~is_hub[r]) & (~is_hub[c])
        r_f = r[soc_ok]
        c_f = c[soc_ok]
        w_f = w[soc_ok]
        if len(r_f) > 0:
            si = s_vec[r_f]
            sj = s_vec[c_f]
            s_sum = si + sj
            s_harm = np.where(s_sum > 1e-30, (si * sj) / np.maximum(s_sum, 1e-30), 0.0)
            inv_mu = (inv_d[r_f] + inv_d[c_f]) * (w_f + s_harm)
            mu_vals = np.where(inv_mu > 1e-30, 1.0 / np.maximum(inv_mu, 1e-30), np.inf)
            qual_ok = mu_vals <= beta
            MU = sp.csr_matrix((mu_vals[qual_ok], (r_f[qual_ok], c_f[qual_ok])), shape=(n, n), dtype=np.float64)
            MU.sort_indices()
        else:
            MU = sp.csr_matrix((n, n), dtype=np.float64)
    else:
        MU = sp.csr_matrix((n, n), dtype=np.float64)

    mu_indptr, mu_indices, mu_data = MU.indptr, MU.indices, MU.data
    elig_deg = np.diff(mu_indptr)
    order = np.argsort(elig_deg, kind='mergesort')

    agg = -np.ones(n, dtype=np.int32)
    n_c = 0

    # Hubs stay singleton aggregates
    for u in np.flatnonzero(is_hub):
        agg[int(u)] = n_c
        n_c += 1

    for u_np in order:
        u = int(u_np)
        if agg[u] >= 0:
            continue
        best_v = -1
        best_mu = float('inf')
        for k in range(mu_indptr[u], mu_indptr[u + 1]):
            v = int(mu_indices[k])
            if agg[v] >= 0:
                continue
            mv = float(mu_data[k])
            if mv < best_mu:
                best_mu = mv
                best_v = v
        agg[u] = n_c
        if best_v >= 0:
            agg[best_v] = n_c
        n_c += 1

    # If quality threshold left too many singletons (> 0.85*n), relax once on remaining non-hub singletons
    if n_c > int(0.85 * n) and n > 2:
        agg_cnt = np.bincount(agg, minlength=n_c)
        A_indptr, A_indices, A_data = A.indptr, A.indices, A.data
        for u_np in order:
            u = int(u_np)
            au = int(agg[u])
            if is_hub[u] or agg_cnt[au] > 1:
                continue
            best_v = -1
            best_sc = -1.0
            su = float(sqrt_d[u])
            for k in range(A_indptr[u], A_indptr[u + 1]):
                v = int(A_indices[k])
                if v == u or is_hub[v]:
                    continue
                av = int(agg[v])
                if av == au or agg_cnt[av] > 1:
                    continue
                wv = -float(A_data[k])
                if wv > 0.0:
                    sc = wv / (su * float(sqrt_d[v]))
                    if sc > best_sc:
                        best_sc = sc
                        best_v = v
            if best_v >= 0:
                av = int(agg[best_v])
                agg[best_v] = au
                agg_cnt[au] += 1
                agg_cnt[av] -= 1

    uniq, inv = np.unique(agg, return_inverse=True)
    n_c = len(uniq)
    if n_c >= n:
        inv = np.arange(n, dtype=np.int32) // 2
        n_c = int(inv.max()) + 1

    return canonicalize_csr(
        sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), inv.astype(np.int32))), shape=(n, n_c))
    )


def notay_qc_double_pairwise(
    A: sp.csr_matrix,
    n_coarse_max: int,
    beta: float = 8.0,
    theta_soc: float = 0.08,
) -> tuple[sp.csr_matrix, np.ndarray]:
    P1 = notay_qc_pairwise_pass(A, beta=beta, theta_soc=theta_soc)
    if P1.shape[1] <= n_coarse_max:
        return P1, P1.indices.astype(np.int32, copy=True)
    A1 = symmetrize_galerkin(P1, A)
    P2 = notay_qc_pairwise_pass(A1, beta=beta, theta_soc=theta_soc)
    P0 = canonicalize_csr((P1 @ P2).tocsr())
    return P0, P0.indices.astype(np.int32, copy=True)


@dataclass
class NotayQCConfig:
    beta: float = 8.0
    theta_soc: float = 0.08
    use_smooth: bool = False
    use_em: bool = False
    em_steps: int = 5
    max_row_lean: int = 1
    max_row_std: int = 1
    omega_ssor: float = 1.15
    schedule: str = 'w_fine_then_sweeps'


def build_notay_qc_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: NotayQCConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Quality-controlled double-pairwise aggregation / Notay AGMG (Family E: #27-29)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = cfg.max_row_lean if is_lean else cfg.max_row_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P0, own_col = notay_qc_double_pairwise(A, n_coarse_max=n_coarse_max, beta=cfg.beta, theta_soc=cfg.theta_soc)
        if cfg.use_smooth and mr_base >= 2:
            S_filt = symmetric_sa_soc_graph(A, cfg.theta_soc)
            P_raw = filtered_jacobi_smooth_P(A, S_filt, P0, own_col, max_row=mr_base, seed=7777 + 41 * lv)
            P_cand = (
                energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=8888 + 41 * lv)
                if cfg.use_em
                else P_raw
            )
        else:
            P_raw = P0
            P_cand = P0

        A_next = symmetrize_galerkin(P_cand, A)

        def _est_total(P_try: sp.csr_matrix, An_try: sp.csr_matrix) -> float:
            lv_w = 3.0 * float(A.nnz) + 2.0 * float(P_try.nnz)
            if An_try.shape[0] <= n_coarse_max:
                return work_so_far + lv_w + float(An_try.shape[0] ** 2)
            return work_so_far + lv_w + 1.35 * (3.0 * float(An_try.nnz) + 2.0 * float(An_try.shape[0]))

        valid_diag = bool(np.all(A_next.diagonal() > 0.0)) and bool(np.all(np.isfinite(A_next.data)))
        if cfg.use_smooth and ((not valid_diag) or (_est_total(P_cand, A_next) > budget_units * 0.96)):
            for mr_try in [mr for mr in (4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_try = safe_truncate_sa_prolongator(P_raw, own_col, max_per_row=mr_try)
                    if cfg.use_em:
                        P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=8888 + 41 * lv)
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
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


def coarsen_cr(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    f_relax: str = 'gs',
    theta_cr: float = 0.55,
    nu_cr: int = 4,
    rcm: np.ndarray | None = None,
    seed: int = 303,
) -> np.ndarray:
    """Multi-stage Compatible Relaxation C/F coarsening (Brannick & Falgout SISC 32, 2010).

    Pre-seeds hubs into C, relaxes A_FF e_F = 0 from e_F^(0) = 1_F with l1-Jacobi or strong_rcm
    Gauss-Seidel, and extracts maximal independent sets of slow-converging nodes in S U S^T into C
    until convergence factor rho <= theta_cr.
    """
    n = A.shape[0]
    deg = np.diff(A.indptr) - 1
    med_deg = float(np.median(deg)) if n > 0 else 0.0
    is_c = (deg > 4.0 * med_deg) & (deg >= 16)

    # Symmetric strong graph G = S U S^T (binary, no self-loops)
    G = (S + S.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    G.data[:] = 1
    G_coo = G.tocoo()
    g_rows = G_coo.row
    g_cols = G_coo.col
    g_deg = np.diff(G.indptr).astype(np.float64)

    if f_relax == 'gs' and rcm is None:
        rcm = strong_rcm(A)

    rng = np.random.default_rng(seed + n)
    jitter = rng.uniform(0.01, 0.99, size=n)

    max_stages = 8
    for _stage in range(max_stages):
        n_c = int(np.count_nonzero(is_c))
        if n_c >= int(0.65 * n):
            break
        if f_relax == 'gs':
            assert rcm is not None
            f_nodes = rcm[~is_c[rcm]]
        else:
            f_nodes = np.flatnonzero(~is_c)
        n_f = len(f_nodes)
        if n_f == 0:
            break

        A_ff = A[f_nodes, :][:, f_nodes].tocsr()
        e = np.ones(n_f, dtype=np.float64)
        e_prev = e

        if f_relax == 'l1':
            l1_ff = np.maximum(np.asarray(np.abs(A_ff).sum(axis=1)).ravel(), 1e-30)
            inv_l1 = 1.0 / l1_ff
            for _ in range(nu_cr):
                e_prev = e
                e = e - inv_l1 * (A_ff @ e)
        else:
            L_ff = sp.tril(A_ff, format='csr')
            L_ff.sort_indices()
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

        # Maximal independent set of slow candidate set U in G = S U S^T
        state = np.full(n, -1, dtype=np.int8)  # -1=excluded, 0=U_active, 1=selected C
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


@dataclass
class CRConfig:
    f_relax: str = 'gs'  # 'l1' or 'gs'
    theta_cr: float = 0.55
    nu_cr: int = 4
    theta_soc: float = 0.25
    tau_tr: float = 0.10
    use_em: bool = True
    em_steps: int = 5
    p_max_lean: int = 3
    p_max_std: int = 5
    omega_ssor: float = 1.00
    schedule: str = 'w_fine_then_sweeps'


def _cr_hierarchy_base(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: CRConfig,
) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix], list[np.ndarray | None], bool]:
    """Build schedule-independent CR-AMG hierarchy base (A_list, P_list, perms, ok)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = cfg.p_max_lean if is_lean else cfg.p_max_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        rcm = strong_rcm(A)
        S = classical_soc_graph(A, cfg.theta_soc)
        is_c = coarsen_cr(
            A, S, f_relax=cfg.f_relax, theta_cr=cfg.theta_cr, nu_cr=cfg.nu_cr, rcm=rcm, seed=303 + 29 * lv
        )
        P_raw = build_exti_prolongator(A, S, is_c, tau_tr=cfg.tau_tr, p_max=p_max_base)
        P_cand = (
            energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=7777 + 29 * lv)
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
            for pm_try in [pm for pm in (4, 3, 2, 1) if pm < p_max_base]:
                P_try = truncate_prolongator_cf(P_raw, is_c, tau_tr=cfg.tau_tr, p_max=pm_try)
                if cfg.use_em and pm_try >= 2:
                    P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=7777 + 29 * lv)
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


def build_cr_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: CRConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Compatible Relaxation AMG (CR-AMG; Family F: #30-32)."""
    A_list, P_list, perms, ok = _cr_hierarchy_base(A0, n_coarse_max, gamma_max, cfg)
    if not ok:
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


# ============================================================================
# 10c. Round-4 New Published AMG Methods: RootNode (#42) & Element-Free AMGe (#44)
# ============================================================================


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

    # Score each node by intra-aggregate normalized strong connectivity (tie-break: strong deg, diag)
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
    """Set row r of P strictly to e_{own_col[r]}^T for every root node r (enforcing P_CC = I_C)."""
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


@dataclass
class RootNodeConfig:
    theta: float = 0.08
    max_agg: int = 6
    em_steps: int = 5
    max_row_lean: int = 3
    max_row_std: int = 5
    omega_ssor: float = 1.00
    schedule: str = 'w_fine_then_sweeps'


def build_rootnode_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: RootNodeConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Root-Node AMG (Manteuffel, Olson, Schroder & Southworth, SISC 39, 2017; SELECTION.md #42)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    mr_base = cfg.max_row_lean if is_lean else cfg.max_row_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = symmetric_sa_soc_graph(A, cfg.theta)
        P0, own_col = sa_mis_aggregate(A, S, max_agg=cfg.max_agg)
        n_c = P0.shape[1]
        roots, is_c = select_root_nodes(A, S, own_col, n_c)

        P_sm = filtered_jacobi_smooth_P(A, S, P0, own_col, max_row=mr_base, seed=7777 + 43 * lv)
        P_raw = _inject_root_identity(P_sm, roots, own_col)
        P_cand = (
            energy_minimize_prolongator(A, P_raw, m_steps=cfg.em_steps, seed=8888 + 43 * lv)
            if (cfg.em_steps > 0 and mr_base >= 2)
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
            for mr_try in [mr for mr in (4, 3, 2, 1) if mr < mr_base]:
                if mr_try == 1:
                    P_try = P0
                else:
                    P_sub = safe_truncate_sa_prolongator(P_sm, own_col, max_per_row=mr_try)
                    P_try = _inject_root_identity(P_sub, roots, own_col)
                    if cfg.em_steps > 0:
                        P_try = energy_minimize_prolongator(A, P_try, m_steps=cfg.em_steps, seed=8888 + 43 * lv)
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
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


def build_amge_prolongator(
    A: sp.csr_matrix,
    S: sp.csr_matrix,
    is_c: np.ndarray,
    p_max: int = 6,
    max_f_loc: int = 12,
) -> sp.csr_matrix:
    """Element-free AMGe local energy-minimization prolongator (Henson & Vassilevski, SISC 23, 2001).

    For each F-point i, takes its distance-1 negative C-neighbors C_i (capped to p_max) and local
    F-neighborhood F_loc = {i} U (adjacent F-points connected strongly to i or to C_i, capped to
    max_f_loc), assembles the local Neumann stiffness submatrix A_Omega (with global Dirichlet surplus
    s_p = max(0, (A 1)_p)), and computes w_i = -(A_ff^+ A_fc)[0, :] via symmetric PSD pseudoinverse.
    """
    n = A.shape[0]
    c_nodes = np.flatnonzero(is_c)
    n_c = len(c_nodes)
    c_map = np.full(n, -1, dtype=np.int32)
    c_map[c_nodes] = np.arange(n_c, dtype=np.int32)

    A_indptr, A_indices, A_data = A.indptr, A.indices, A.data
    S_indptr, S_indices = S.indptr, S.indices
    diag = np.maximum(A.diagonal(), 1e-30)
    row_surplus = np.maximum(0.0, np.asarray(A.sum(axis=1)).ravel())

    # Reusable stamp arrays for O(deg) local patch assembly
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

        # Mark strong neighbors of i
        for k in range(int(S_indptr[i]), int(S_indptr[i + 1])):
            s_stamp[S_indices[k]] = stamp

        # Gather distance-1 negative C-neighbors and F-neighbors of i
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

        # Fallback to distance-2 strong C-neighbors if i has no distance-1 negative C-neighbor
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

        # Select local F-patch F_loc = {i} U relevant F-neighbors (strong or connected to C_i)
        f_keep: list[tuple[float, int]] = []
        for w_ik, fk in f_cands:
            if s_stamp[fk] == stamp:
                f_keep.append((w_ik, fk))
            else:
                # Check if fk connects negatively to any node in C_i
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

        # Fast path when m_f == 1 (all neighbors in C_i, no local F-F coupling)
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
            # Assemble local Neumann stiffness blocks A_ff (m_f x m_f) and A_fc (m_f x m_c)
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
            # Scale-invariant SPSD pseudoinverse: D_f^{-1/2} (D_f^{-1/2} A_ff D_f^{-1/2})^+ D_f^{-1/2}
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
                # Direct fallback on C_i preserving constant reproduction on interior rows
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


@dataclass
class AMGeConfig:
    theta: float = 0.25
    p_max_lean: int = 4
    p_max_std: int = 6
    max_f_loc: int = 12
    omega_ssor: float = 1.00
    schedule: str = 'w_fine_then_sweeps'


def build_amge_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: AMGeConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Element-free AMGe hierarchy (Henson & Vassilevski, SISC 23, 2001; SELECTION.md #44)."""
    A = canonicalize_csr(A0)
    nnz0 = float(A.nnz)
    budget_units = gamma_max * nnz0
    is_lean = gamma_max <= 9.0
    p_max_base = cfg.p_max_lean if is_lean else cfg.p_max_std

    A_list: list[sp.csr_matrix] = [A]
    P_list: list[sp.csr_matrix] = []
    perms: list[np.ndarray | None] = []
    work_so_far = 0.0
    lv = 0

    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        S = classical_soc_graph(A, cfg.theta)
        is_c = coarsen_pmis(S, seed=101 + 31 * lv)
        P_cand = build_amge_prolongator(A, S, is_c, p_max=p_max_base, max_f_loc=cfg.max_f_loc)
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
        return _safety_fallback(A0, n_coarse_max, gamma_max, omega=cfg.omega_ssor)

    nus, gammas = schedule_cycle(A_list, P_list, gamma_max, strategy=cfg.schedule, max_nu=4)
    metas = [
        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(cfg.omega_ssor), 'gamma': int(g)}
        for nu, g in zip(nus, gammas)
    ]
    return P_list, metas, perms


# ============================================================================
# 11. Tier 4: Pre-Registered Human-Literature Portfolios (Family P)
# ============================================================================


try:
    from scipy.sparse.linalg._dsolve import _superlu as _SUPERLU_MOD
except Exception:
    _SUPERLU_MOD = None


class _FastPortfolioEvaluator:
    """Self-contained strict Galerkin + A-reorthogonalized Lanczos evaluator for Portfolio selection.

    Matches amg_core.VerifiedGalerkinAMG and amg_core.estimate_kappa_lanczos exactly, using
    mathematically equivalent dense triangular inverses on coarse levels n_l <= 128 to eliminate
    W-cycle sparse-solve wrapper overhead.
    """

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
        import scipy.linalg as la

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
            if kind == 'chebyshev':
                deg = int(lm.get('degree', 1))
                nu_eff = nu * deg
            else:
                nu_eff = nu
            if not (1 <= nu_eff <= 64):
                raise ValueError(f'Level {lv}: invalid effective sweeps')
            nus_eff.append(nu_eff)

            PT = canonicalize_csr(P.T)
            self.P_list.append(P)
            self.PT_list.append(PT)
            self.gammas.append(g)

            perm = perms[lv] if (perms is not None and lv < len(perms)) else None
            self.level_ops.append(self._prep_level(A_cur, P, PT, lm, perm, dense_thresh, la))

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
        # Mathematically equivalent dense inverse via Cholesky solve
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
        la: Any,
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
        if kind == 'jacobi':
            omega = float(lm.get('omega', 2.0 / 3.0))
            op['inv_d'] = omega / A.diagonal()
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
                L_dense = L.toarray()
                L_inv_o = la.solve_triangular(L_dense, np.eye(n, dtype=np.float64), lower=True)
                if p is not None:
                    # Transform back to original ordering: M_pre = P_ord^T L_inv_o P_ord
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
        raise ValueError(f'Unsupported smoother {kind!r} in portfolio evaluator')

    def _smooth_pre(self, lv: int, b: np.ndarray) -> np.ndarray:
        op = self.level_ops[lv]
        kind = op['kind']
        nu = op['nu']
        if kind in ('l1_jacobi', 'jacobi'):
            inv_d = op['inv_d']
            A = op['A']
            x = inv_d * b
            for _ in range(nu - 1):
                x = x + inv_d * (b - A @ x)
            return x
        if kind == 'ssor':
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
        raise RuntimeError('unreachable')

    def _smooth_post(self, lv: int, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        op = self.level_ops[lv]
        kind = op['kind']
        nu = op['nu']
        if kind in ('l1_jacobi', 'jacobi'):
            inv_d = op['inv_d']
            A = op['A']
            for _ in range(nu):
                x = x + inv_d * (b - A @ x)
            return x
        if kind == 'ssor':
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
        raise RuntimeError('unreachable')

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

        # Symmetry & strict positivity check (identical to amg_core.estimate_kappa_lanczos)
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


@dataclass
class PortfolioConfig:
    members: tuple[str, ...] = ()
    members_lean: tuple[str, ...] | None = None
    members_std: tuple[str, ...] | None = None
    max_iters: int = 50
    tol: float = 2e-3
    seed: int = 12345
    time_cutoff_s: float = 11.5


def _cf_hierarchy_base(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: CFConfig,
    precomputed_elim: tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray] | None = None,
    elim_checked: bool = False,
) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix], list[np.ndarray | None], list[bool], bool]:
    """Build the schedule-independent C/F hierarchy base (A_list, P_list, perms, is_exact_elim, ok)."""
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


def _build_single_member(
    name: str,
    A: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    all_single: dict[str, Any] = {
        **TIER1_CONFIGS,
        **TIER2_CONFIGS,
        **TIER3_CONFIGS,
        **GROUP2_SINGLES_CONFIGS,
        **ROUND4_SINGLES_CONFIGS,
    }
    cfg = all_single[name]
    if isinstance(cfg, CFConfig):
        return build_cf_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, SAConfig):
        return build_sa_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, LAMGConfig):
        return build_lamg_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, BAMGConfig):
        return build_bamg_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, AlphaSAConfig):
        return build_alphasa_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, NotayQCConfig):
        return build_notay_qc_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, CRConfig):
        return build_cr_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, RootNodeConfig):
        return build_rootnode_hierarchy(A, n_coarse_max, gamma_max, cfg)
    if isinstance(cfg, AMGeConfig):
        return build_amge_hierarchy(A, n_coarse_max, gamma_max, cfg)
    raise TypeError(f'Unsupported single-member config: {name!r}')


def build_portfolio_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: PortfolioConfig,
) -> tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]]:
    """Evaluate pre-registered portfolio members via internal Lanczos and return minimum-kappa hierarchy.

    Reuses identical schedule-independent C/F hierarchies and prepared smoother operators (SELECTION.md §4 Family P)
    when two members differ only in cycle scheduling (or when lv0 elimination does not trigger).
    """
    t0 = time.perf_counter()
    A = canonicalize_csr(A0)
    is_lean = gamma_max <= 9.0
    if cfg.members_lean is not None and cfg.members_std is not None:
        member_list = cfg.members_lean if is_lean else cfg.members_std
    else:
        member_list = cfg.members

    all_single: dict[str, Any] = {
        **TIER1_CONFIGS,
        **TIER2_CONFIGS,
        **TIER3_CONFIGS,
        **GROUP2_SINGLES_CONFIGS,
        **ROUND4_SINGLES_CONFIGS,
    }

    # Cache keyed by structural C/F hierarchy signature -> (A_list, P_list, perms, is_exact_elim, ok, ev_cache)
    cf_base_cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    # Cache keyed by (base_key, schedule_sig) -> kappa_hat to skip exact duplicate evaluations
    eval_cache: dict[tuple[Any, ...], float] = {}

    best_hier: tuple[list[sp.csr_matrix], list[dict[str, Any]], list[np.ndarray | None]] | None = None
    best_kappa = float('inf')

    for member_name in member_list:
        if best_hier is not None and (time.perf_counter() - t0) > cfg.time_cutoff_s:
            break
        try:
            mcfg = all_single[member_name]
            if isinstance(mcfg, CFConfig) and mcfg.smoother == 'ssor':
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
                if base_key in cf_base_cache:
                    A_list, P_list, perms, is_exact_elim, ok, ev_obj = cf_base_cache[base_key]
                else:
                    A_list, P_list, perms, is_exact_elim, ok = _cf_hierarchy_base(
                        A, n_coarse_max, gamma_max, mcfg, precomputed_elim=elim_res, elim_checked=True
                    )
                    ev_obj = None
                    cf_base_cache[base_key] = (A_list, P_list, perms, is_exact_elim, ok, ev_obj)

                if not ok:
                    P_list, metas, perms = _safety_fallback(A, n_coarse_max, gamma_max, omega=mcfg.omega_ssor)
                    ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                    kappa_hat = ev.estimate_kappa(max_iters=cfg.max_iters, tol=cfg.tol, seed=cfg.seed)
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
                        # Exact same hierarchy & schedule already evaluated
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
                        cf_base_cache[base_key] = (A_list, P_list, perms, is_exact_elim, ok, ev_obj)
                    else:
                        # Reuse precomputed A_list, P_list, PT_list, Ac_inv, L/U/L_inv/U_inv; update nu & gamma only
                        cc = work_ratio(ev_obj.A_list, ev_obj.P_list, nus, gammas)
                        if cc > gamma_max + 1e-12:
                            continue
                        ev_obj.gammas = [int(g) for g in gammas]
                        for lv_i, nu in enumerate(nus):
                            ev_obj.level_ops[lv_i]['nu'] = int(nu)
                    kappa_hat = ev_obj.estimate_kappa(max_iters=cfg.max_iters, tol=cfg.tol, seed=cfg.seed)
                    eval_cache[full_key] = kappa_hat
            elif isinstance(mcfg, CRConfig):
                p_max_eff = mcfg.p_max_lean if is_lean else mcfg.p_max_std
                base_key = (
                    'cr',
                    mcfg.f_relax,
                    mcfg.theta_cr,
                    mcfg.nu_cr,
                    mcfg.theta_soc,
                    mcfg.tau_tr,
                    mcfg.use_em,
                    mcfg.em_steps,
                    p_max_eff,
                    mcfg.omega_ssor,
                )
                if base_key in cf_base_cache:
                    A_list, P_list, perms, _, ok, ev_obj = cf_base_cache[base_key]
                else:
                    A_list, P_list, perms, ok = _cr_hierarchy_base(A, n_coarse_max, gamma_max, mcfg)
                    ev_obj = None
                    cf_base_cache[base_key] = (A_list, P_list, perms, None, ok, ev_obj)

                if not ok:
                    P_list, metas, perms = _safety_fallback(A, n_coarse_max, gamma_max, omega=mcfg.omega_ssor)
                    ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                    kappa_hat = ev.estimate_kappa(max_iters=cfg.max_iters, tol=cfg.tol, seed=cfg.seed)
                else:
                    nus, gammas = schedule_cycle(
                        A_list, P_list, gamma_max, strategy=mcfg.schedule, max_nu=4
                    )
                    sched_sig = (tuple(nus), tuple(gammas))
                    full_key = (base_key, sched_sig)
                    if full_key in eval_cache:
                        continue
                    metas = [
                        {'smoother': 'ssor', 'nu': int(nu), 'omega': float(mcfg.omega_ssor), 'gamma': int(g)}
                        for nu, g in zip(nus, gammas)
                    ]
                    if ev_obj is None:
                        ev_obj = _FastPortfolioEvaluator(
                            A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max
                        )
                        cf_base_cache[base_key] = (A_list, P_list, perms, None, ok, ev_obj)
                    else:
                        cc = work_ratio(ev_obj.A_list, ev_obj.P_list, nus, gammas)
                        if cc > gamma_max + 1e-12:
                            continue
                        ev_obj.gammas = [int(g) for g in gammas]
                        for lv_i, nu in enumerate(nus):
                            ev_obj.level_ops[lv_i]['nu'] = int(nu)
                    kappa_hat = ev_obj.estimate_kappa(max_iters=cfg.max_iters, tol=cfg.tol, seed=cfg.seed)
                    eval_cache[full_key] = kappa_hat
            else:
                P_list, metas, perms = _build_single_member(member_name, A, n_coarse_max, gamma_max)
                ev = _FastPortfolioEvaluator(A, P_list, metas, perms, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
                kappa_hat = ev.estimate_kappa(max_iters=cfg.max_iters, tol=cfg.tol, seed=cfg.seed)

            if math.isfinite(kappa_hat) and kappa_hat >= 1.0 - 1e-6 and kappa_hat < best_kappa:
                best_kappa = kappa_hat
                best_hier = (P_list, metas, perms)
        except Exception:
            continue

    if best_hier is None:
        return _safety_fallback(A, n_coarse_max, gamma_max, omega=1.15)
    return best_hier


# ============================================================================
# 12. Reference Anchors (r1 weak & r1 strong)
# ============================================================================


def _run_anchor_weak(A: sp.csr_matrix, n_coarse_max: int, gamma_max: float) -> dict[str, Any]:
    import importlib.util

    p = Path(__file__).resolve().parent.parent / 'r1' / 'weak' / 'solve.py'
    spec = importlib.util.spec_from_file_location('r1_weak_solve', str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    P_list, metas = mod.build_hierarchy(A, n_coarse_max, gamma_max)
    return pack_output_dict(P_list, metas, None)


def _run_anchor_r1_strong(A: sp.csr_matrix, n_coarse_max: int, gamma_max: float) -> dict[str, Any]:
    import importlib.util

    p = Path(__file__).resolve().parent.parent / 'r1' / 'strong' / 'solve.py'
    spec = importlib.util.spec_from_file_location('r1_strong_solve', str(p))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    P_list, metas, perms = mod.build_strong_hierarchy(A, n_coarse_max, gamma_max)
    return pack_output_dict(P_list, metas, perms)


# ============================================================================
# 11. Pre-Registered Candidate Registry (Tier 1 + Anchors)
# ============================================================================


TIER1_CONFIGS: dict[str, CFConfig | SAConfig] = {
    # #1
    'RS1_exti_cf_w100': CFConfig(
        coarsening='rs1', theta=0.25, use_em=False, p_max_lean=3, p_max_std=5,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #2
    'RS1_exti_EM_cf_w100': CFConfig(
        coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #6
    'PMIS_t25_exti_cf': CFConfig(
        coarsening='pmis', theta=0.25, use_em=False, p_max_lean=3, p_max_std=5,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #7
    'PMIS_t25_exti_EM_cf': CFConfig(
        coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=6,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #10
    'Agg2_RS_exti_EM_cf': CFConfig(
        coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=4, p_max_std=6,
        agg2_lv0=True, omega_ssor=1.00, ordering='cf_strong_rcm', schedule='sweeps_fine_then_w',
    ),
    # #13
    'Elim4_RS_exti_EM': CFConfig(
        coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        elim_dmax=4, elim_rho_fill=1.05, omega_ssor=1.00, ordering='cf_strong_rcm',
        schedule='w_fine_then_sweeps',
    ),
    # #16
    'SA_filt_t08_ssor115': SAConfig(
        theta=0.08, max_agg=6, use_em=False, max_row_lean=3, max_row_std=5,
        omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
    # #17
    'SA_EM_t08_ssor115': SAConfig(
        theta=0.08, max_agg=6, use_em=True, em_steps=5, max_row_lean=3, max_row_std=5,
        omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
}

TIER2_CONFIGS: dict[str, CFConfig | SAConfig] = {
    # #3
    'RS1_exti_EM_cf_sw': CFConfig(
        coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='sweeps_fine_then_w',
    ),
    # #4
    'RS1_exti_EM_rcm_w115': CFConfig(
        coarsening='rs1', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        omega_ssor=1.15, ordering='strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #5
    'RS1_t35_exti_EM_cf': CFConfig(
        coarsening='rs1', theta=0.35, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #8
    'PMIS_t25_exti_EM_sw': CFConfig(
        coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='sweeps_fine_then_w',
    ),
    # #9
    'PMIS_t50_exti_EM_cf': CFConfig(
        coarsening='pmis', theta=0.50, use_em=True, em_steps=5, p_max_lean=4, p_max_std=6,
        omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #14
    'Elim4_PMIS_exti_EM': CFConfig(
        coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=6,
        elim_dmax=4, elim_rho_fill=1.05, omega_ssor=1.00, ordering='cf_strong_rcm',
        schedule='w_fine_then_sweeps',
    ),
    # #18
    'SA_EM_t08_ssor100_sw': SAConfig(
        theta=0.08, max_agg=6, use_em=True, em_steps=5, max_row_lean=3, max_row_std=5,
        omega_ssor=1.00, schedule='sweeps_fine_then_w',
    ),
    # #19
    'SA_EM_t15_agg4_ssor115': SAConfig(
        theta=0.15, max_agg=4, use_em=True, em_steps=5, max_row_lean=3, max_row_std=5,
        omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
}

TIER3_CONFIGS: dict[str, LAMGConfig | BAMGConfig] = {
    # #22
    'LAMG_EM_K6_ssor115': LAMGConfig(
        K=6, nu_tv=5, tau_soc=0.08, max_agg=4, em_steps=5,
        max_row_lean=3, max_row_std=5, omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
    # #23
    'LAMG_EM_K6_sw': LAMGConfig(
        K=6, nu_tv=5, tau_soc=0.08, max_agg=4, em_steps=5,
        max_row_lean=3, max_row_std=5, omega_ssor=1.15, schedule='sweeps_fine_then_w',
    ),
    # #24
    'BAMG_LSI_PMIS_cf': BAMGConfig(
        coarsening='pmis', theta=0.25, tau_tr=0.10, K=8, nu_tv=6, ridge=1e-10,
        p_max_lean=3, p_max_std=5, omega_ssor=1.00, schedule='w_fine_then_sweeps',
    ),
}

TIER4_CONFIGS: dict[str, PortfolioConfig] = {
    # #33
    'Port4_Core': PortfolioConfig(
        members=(
            'RS1_exti_EM_cf_w100',
            'PMIS_t25_exti_EM_cf',
            'SA_EM_t08_ssor115',
            'LAMG_EM_K6_ssor115',
        ),
    ),
    # #34
    'Port6_Broad': PortfolioConfig(
        members=(
            'RS1_exti_EM_cf_w100',
            'PMIS_t25_exti_EM_cf',
            'Agg2_RS_exti_EM_cf',
            'Elim4_PMIS_exti_EM',
            'SA_EM_t08_ssor115',
            'LAMG_EM_K6_ssor115',
        ),
    ),
}

GROUP2_SINGLES_CONFIGS: dict[str, Any] = {
    # #11
    'Agg2_PMIS_exti_EM_w': CFConfig(
        coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=4, p_max_std=6,
        agg2_lv0=True, omega_ssor=1.00, ordering='cf_strong_rcm', schedule='w_fine_then_sweeps',
    ),
    # #12
    'PMIS_exti_EM_cheb': CFConfig(
        coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=5,
        smoother='chebyshev', schedule='w_fine_then_sweeps',
    ),
    # #15
    'Elim6_PMIS_exti_EM': CFConfig(
        coarsening='pmis', theta=0.25, use_em=True, em_steps=5, p_max_lean=3, p_max_std=6,
        elim_dmax=6, elim_rho_fill=1.55, omega_ssor=1.00, ordering='cf_strong_rcm',
        schedule='w_fine_then_sweeps',
    ),
    # #20
    'SA_EM_t08_cheb': SAConfig(
        theta=0.08, max_agg=6, use_em=True, em_steps=5, max_row_lean=3, max_row_std=5,
        smoother='chebyshev', schedule='w_fine_then_sweeps',
    ),
    # #21
    'SA_EM_t08_l1jac': SAConfig(
        theta=0.08, max_agg=6, use_em=True, em_steps=5, max_row_lean=3, max_row_std=5,
        smoother='l1_jacobi', schedule='w_fine_then_sweeps',
    ),
    # #25
    'BAMG_LSI_RS1_cf': BAMGConfig(
        coarsening='rs1', theta=0.25, tau_tr=0.10, K=8, nu_tv=6, ridge=1e-10,
        p_max_lean=3, p_max_std=5, omega_ssor=1.00, schedule='w_fine_then_sweeps',
    ),
    # #26
    'AlphaSA_EM_ssor115': AlphaSAConfig(
        theta=0.08, max_agg=5, n_slow=4, n_smooth=3, v_steps=2, em_steps=5,
        max_row_lean=3, max_row_std=5, omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
    # #27
    'Notay_QC_b8_W': NotayQCConfig(
        beta=8.0, theta_soc=0.08, use_smooth=False, use_em=False,
        max_row_lean=1, max_row_std=1, omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
    # #28
    'Notay_QC_b6_EM': NotayQCConfig(
        beta=6.0, theta_soc=0.08, use_smooth=True, use_em=True, em_steps=5,
        max_row_lean=3, max_row_std=5, omega_ssor=1.15, schedule='w_fine_then_sweeps',
    ),
    # #29
    'Notay_QC_b8_EM_sw': NotayQCConfig(
        beta=8.0, theta_soc=0.08, use_smooth=True, use_em=True, em_steps=5,
        max_row_lean=3, max_row_std=5, omega_ssor=1.15, schedule='sweeps_fine_then_w',
    ),
    # #30
    'CR_l1_exti_EM_cf': CRConfig(
        f_relax='l1', theta_cr=0.60, nu_cr=5, theta_soc=0.25, tau_tr=0.10,
        use_em=True, em_steps=5, p_max_lean=3, p_max_std=5, omega_ssor=1.00,
        schedule='w_fine_then_sweeps',
    ),
    # #31
    'CR_gs_exti_EM_cf': CRConfig(
        f_relax='gs', theta_cr=0.55, nu_cr=4, theta_soc=0.25, tau_tr=0.10,
        use_em=True, em_steps=5, p_max_lean=3, p_max_std=5, omega_ssor=1.00,
        schedule='w_fine_then_sweeps',
    ),
    # #32
    'CR_gs_exti_EM_sw': CRConfig(
        f_relax='gs', theta_cr=0.55, nu_cr=4, theta_soc=0.25, tau_tr=0.10,
        use_em=True, em_steps=5, p_max_lean=3, p_max_std=5, omega_ssor=1.00,
        schedule='sweeps_fine_then_w',
    ),
}

GROUP2_PORTFOLIO_CONFIGS: dict[str, PortfolioConfig] = {
    # #35
    'Port8_Full': PortfolioConfig(
        members=(
            'RS1_exti_EM_cf_w100',
            'RS1_exti_EM_cf_sw',
            'PMIS_t25_exti_EM_cf',
            'PMIS_t50_exti_EM_cf',
            'Agg2_RS_exti_EM_cf',
            'Elim4_PMIS_exti_EM',
            'SA_EM_t08_ssor115',
            'CR_gs_exti_EM_cf',
        ),
    ),
    # #36
    'Port8_Regime': PortfolioConfig(
        members_lean=(
            'RS1_exti_EM_cf_w100',
            'RS1_exti_EM_cf_sw',
            'PMIS_t25_exti_EM_cf',
            'PMIS_t25_exti_EM_sw',
            'Agg2_RS_exti_EM_cf',
            'Agg2_PMIS_exti_EM_w',
            'SA_EM_t08_ssor115',
            'LAMG_EM_K6_ssor115',
        ),
        members_std=(
            'RS1_exti_EM_cf_w100',
            'PMIS_t25_exti_EM_cf',
            'PMIS_t50_exti_EM_cf',
            'Elim4_RS_exti_EM',
            'Elim6_PMIS_exti_EM',
            'Agg2_RS_exti_EM_cf',
            'SA_EM_t08_ssor115',
            'CR_gs_exti_EM_cf',
        ),
    ),
    # #37
    'Port10_AllFam': PortfolioConfig(
        members_lean=(
            'RS1_exti_EM_cf_w100',
            'RS1_exti_EM_cf_sw',
            'PMIS_t25_exti_EM_cf',
            'PMIS_t25_exti_EM_sw',
            'Agg2_RS_exti_EM_cf',
            'Agg2_PMIS_exti_EM_w',
            'SA_EM_t08_ssor115',
            'LAMG_EM_K6_ssor115',
            'Notay_QC_b6_EM',
            'CR_gs_exti_EM_cf',
        ),
        members_std=(
            'RS1_exti_EM_cf_w100',
            'RS1_exti_EM_cf_sw',
            'PMIS_t25_exti_EM_cf',
            'PMIS_t50_exti_EM_cf',
            'Elim4_RS_exti_EM',
            'Elim6_PMIS_exti_EM',
            'Agg2_RS_exti_EM_cf',
            'SA_EM_t08_ssor115',
            'LAMG_EM_K6_ssor115',
            'BAMG_LSI_PMIS_cf',
        ),
    ),
}

_PORT12_WIDE_MEMBERS = (
    'RS1_exti_EM_cf_w100',
    'RS1_exti_EM_cf_sw',
    'RS1_t35_exti_EM_cf',
    'PMIS_t25_exti_EM_cf',
    'PMIS_t50_exti_EM_cf',
    'Agg2_RS_exti_EM_cf',
    'Elim4_RS_exti_EM',
    'Elim6_PMIS_exti_EM',
    'SA_EM_t08_ssor115',
    'LAMG_EM_K6_ssor115',
    'BAMG_LSI_RS1_cf',
    'CR_gs_exti_EM_sw',
)

_PORT16_ALL_MEMBERS = _PORT12_WIDE_MEMBERS + (
    'RS1_exti_cf_w100',
    'PMIS_t25_exti_cf',
    'Elim4_PMIS_exti_EM',
    'CR_gs_exti_EM_cf',
)

ROUND3_PORTFOLIO_CONFIGS: dict[str, PortfolioConfig] = {
    # #38
    'Port12_Wide': PortfolioConfig(members=_PORT12_WIDE_MEMBERS, time_cutoff_s=11.5),
    # #39
    'Port16_All': PortfolioConfig(members=_PORT16_ALL_MEMBERS, time_cutoff_s=11.5),
    # #40
    'Port12_Wide_t14': PortfolioConfig(members=_PORT12_WIDE_MEMBERS, time_cutoff_s=14.0),
    # #41
    'Port16_All_t14': PortfolioConfig(members=_PORT16_ALL_MEMBERS, time_cutoff_s=14.0),
}

ROUND4_SINGLES_CONFIGS: dict[str, Any] = {
    # #42
    'RootNode_EM_cf': RootNodeConfig(
        theta=0.08, max_agg=6, em_steps=5, max_row_lean=3, max_row_std=5,
        omega_ssor=1.00, schedule='w_fine_then_sweeps',
    ),
    # #43
    'RS1_exti_EM10_wide': CFConfig(
        coarsening='rs1', theta=0.25, tau_tr=0.06, use_em=True, em_steps=10,
        p_max_lean=5, p_max_std=8, omega_ssor=1.00, ordering='cf_strong_rcm',
        schedule='w_fine_then_sweeps',
    ),
    # #44
    'AMGe_local_energy': AMGeConfig(
        theta=0.25, p_max_lean=4, p_max_std=6, max_f_loc=12,
        omega_ssor=1.00, schedule='w_fine_then_sweeps',
    ),
    # #45
    'SA_twopass_EM': SAConfig(
        theta=0.08, max_agg=6, use_em=True, em_steps=5, max_row_lean=4, max_row_std=7,
        omega_ssor=1.15, schedule='w_fine_then_sweeps', smooth_passes=2,
    ),
}

_PORT20_NEW_MEMBERS = _PORT16_ALL_MEMBERS + (
    'RootNode_EM_cf',
    'RS1_exti_EM10_wide',
    'AMGe_local_energy',
    'SA_twopass_EM',
)

# Top 8 single (non-portfolio) configurations by recorded E60 across sections 1-9 (#1-#32)
_PORT8_BEST_MEMBERS = (
    'RS1_t35_exti_EM_cf',    # #5  E60=0.2893
    'RS1_exti_cf_w100',      # #1  E60=0.3274
    'RS1_exti_EM_cf_sw',     # #3  E60=0.3578
    'RS1_exti_EM_cf_w100',   # #2  E60=0.3608
    'Elim4_RS_exti_EM',      # #13 E60=0.3675
    'PMIS_t25_exti_EM_sw',   # #8  E60=0.3934
    'Elim4_PMIS_exti_EM',    # #14 E60=0.3972
    'RS1_exti_EM_rcm_w115',  # #4  E60=0.3991
)

ROUND4_PORTFOLIO_CONFIGS: dict[str, PortfolioConfig] = {
    # #46
    'Port20_New': PortfolioConfig(
        members=_PORT20_NEW_MEMBERS, max_iters=50, tol=2e-3, seed=12345, time_cutoff_s=14.0,
    ),
    # #47
    'Port20_New_acc': PortfolioConfig(
        members=_PORT20_NEW_MEMBERS, max_iters=80, tol=1e-3, seed=12345, time_cutoff_s=14.0,
    ),
    # #48
    'Port8_Best_acc': PortfolioConfig(
        members=_PORT8_BEST_MEMBERS, max_iters=80, tol=1e-3, seed=12345, time_cutoff_s=14.0,
    ),
}

ANCHOR_NAMES = ['Anchor_Weak_UA_L1Jac', 'Anchor_R1_Strong']

TIER_MAP: dict[str, list[str]] = {
    'anchors': list(ANCHOR_NAMES),
    'tier1': list(TIER1_CONFIGS.keys()),
    'tier2': list(TIER2_CONFIGS.keys()),
    'tier3': list(TIER3_CONFIGS.keys()),
    'tier4': list(TIER4_CONFIGS.keys()),
    'group2_singles': list(GROUP2_SINGLES_CONFIGS.keys()),
    'group2_portfolios': list(GROUP2_PORTFOLIO_CONFIGS.keys()),
    'round3_portfolios': list(ROUND3_PORTFOLIO_CONFIGS.keys()),
    'round4_singles': list(ROUND4_SINGLES_CONFIGS.keys()),
    'round4_portfolios': list(ROUND4_PORTFOLIO_CONFIGS.keys()),
}


def list_configs() -> list[str]:
    return (
        ANCHOR_NAMES
        + list(TIER1_CONFIGS.keys())
        + list(TIER2_CONFIGS.keys())
        + list(TIER3_CONFIGS.keys())
        + list(GROUP2_SINGLES_CONFIGS.keys())
        + list(ROUND4_SINGLES_CONFIGS.keys())
        + list(TIER4_CONFIGS.keys())
        + list(GROUP2_PORTFOLIO_CONFIGS.keys())
        + list(ROUND3_PORTFOLIO_CONFIGS.keys())
        + list(ROUND4_PORTFOLIO_CONFIGS.keys())
    )


def solve_config(name: str, A: sp.csr_matrix, n_coarse_max: int, gamma_max: float) -> dict[str, Any]:
    """Run a named configuration and return an output.npz-compatible dict."""
    if name == 'Anchor_Weak_UA_L1Jac':
        return _run_anchor_weak(A, n_coarse_max, gamma_max)
    if name == 'Anchor_R1_Strong':
        return _run_anchor_r1_strong(A, n_coarse_max, gamma_max)

    all_port = {
        **TIER4_CONFIGS,
        **GROUP2_PORTFOLIO_CONFIGS,
        **ROUND3_PORTFOLIO_CONFIGS,
        **ROUND4_PORTFOLIO_CONFIGS,
    }
    if name in all_port:
        P_list, metas, perms = build_portfolio_hierarchy(A, n_coarse_max, gamma_max, all_port[name])
        return pack_output_dict(P_list, metas, perms)

    all_single: dict[str, Any] = {
        **TIER1_CONFIGS,
        **TIER2_CONFIGS,
        **TIER3_CONFIGS,
        **GROUP2_SINGLES_CONFIGS,
        **ROUND4_SINGLES_CONFIGS,
    }
    if name in all_single:
        P_list, metas, perms = _build_single_member(name, A, n_coarse_max, gamma_max)
        return pack_output_dict(P_list, metas, perms)

    raise KeyError(f'Unknown configuration: {name!r}')
