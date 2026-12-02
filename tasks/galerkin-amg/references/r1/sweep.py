#!/usr/bin/env python3
"""Pre-registered public-only strong human AMG reference sweep for galerkin-amg v1.

Strictly evaluates ONLY the 36 public instances (samples 12 + public 24); NEVER touches data/private.
All methods come exclusively from published human AMG literature documented in SELECTION.md.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[2]
GEN_DIR = ROOT / 'versions' / 'v1' / 'generation'
sys.path.insert(0, str(GEN_DIR))

from amg_core import (
    ERROR_CAP,
    SmootherSpec,
    VerifiedGalerkinAMG,
    aggregate,
    canonicalize_csr,
    estimate_kappa_lanczos,
    generate_instance,
    log10_kappa,
    score_100,
)


# ============================================================================
# Published Human AMG Building Blocks
# ============================================================================

def _row_max_neg_offdiag(A: sp.csr_matrix) -> np.ndarray:
    A_off = A.copy()
    A_off.setdiag(0.0)
    A_off.data = np.maximum(-A_off.data, 0.0)
    return np.asarray(A_off.max(axis=1).toarray()).ravel()


def _estimate_lmax_dinv_a(A: sp.csr_matrix, n_steps: int = 12) -> float:
    diag = A.diagonal()
    if np.any(diag <= 0.0):
        return 2.0
    inv_sqrt = 1.0 / np.sqrt(diag)
    rng = np.random.default_rng(101 + A.shape[0])
    x = rng.standard_normal(A.shape[0])
    x /= max(float(np.linalg.norm(x)), 1e-30)
    lam = 2.0
    for _ in range(n_steps):
        y = inv_sqrt * (A @ (inv_sqrt * x))
        nrm = float(np.linalg.norm(y))
        if nrm <= 1e-30 or not math.isfinite(nrm):
            return 2.0
        lam = float(np.dot(x, y))
        x = y / nrm
    return max(lam, 0.5)


def _pairwise_pass(A: sp.csr_matrix, theta: float = 0.25, quality_metric: bool = False) -> sp.csr_matrix:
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


def _double_pairwise_P(A: sp.csr_matrix, n_coarse_max: int, theta: float = 0.25, quality_metric: bool = True) -> sp.csr_matrix:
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
    A: sp.csr_matrix, P0: sp.csr_matrix, own_col: np.ndarray,
    n_steps: int = 1, max_row: int = 2, omega: float = 0.75,
) -> sp.csr_matrix:
    """Contrast-safe L1-Jacobi harmonic prolongator smoother P <- (I - omega D_L1^{-1} A) P."""
    l1 = np.asarray(np.abs(A).sum(axis=1)).ravel()
    inv_d = sp.diags(omega / np.maximum(l1, 1e-30), format='csr')
    P = P0.tocsr().copy()
    for step in range(n_steps):
        fac = 1.0 if step == 0 else 0.75
        P = (P - (fac * inv_d) @ (A @ P)).tocsr()
        P = _safe_truncate_prolongator(P, own_col, max_per_row=max_row)
    return P


def _low_deg_elim_P(A: sp.csr_matrix, max_deg: int = 2, min_frac: float = 0.08) -> sp.csr_matrix | None:
    """Livne-Brandt (2012, SISC §3.1) zero-fill-in exact Schur elimination of an independent set of degree<=max_deg nodes."""
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
    deg = np.diff(indptr) - 1
    cands = np.flatnonzero((deg >= 1) & (deg <= max_deg))
    if len(cands) < int(min_frac * n):
        return None
    # Check off-diagonal non-positivity for candidates
    in_F = np.zeros(n, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    for u in cands:
        if blocked[u]:
            continue
        ok = True
        nbrs = []
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u:
                continue
            if data[k] >= 0.0:
                ok = False
                break
            nbrs.append(v)
        if not ok or not nbrs:
            continue
        in_F[u] = True
        blocked[u] = True
        for v in nbrs:
            blocked[v] = True
    n_F = int(np.sum(in_F))
    if n_F < int(min_frac * n) or n_F >= n - 1:
        return None
    c_nodes = np.flatnonzero(~in_F)
    c_map = -np.ones(n, dtype=np.int32)
    c_map[c_nodes] = np.arange(len(c_nodes), dtype=np.int32)
    rows, cols, vals = [], [], []
    for u in range(n):
        if not in_F[u]:
            rows.append(u)
            cols.append(int(c_map[u]))
            vals.append(1.0)
        else:
            du = float(diag[u])
            for k in range(indptr[u], indptr[u + 1]):
                v = int(indices[k])
                if v != u:
                    rows.append(u)
                    cols.append(int(c_map[v]))
                    vals.append(-float(data[k]) / du)
    P = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(c_nodes)), dtype=np.float64)
    P.eliminate_zeros()
    return P


def _rs_cf_direct_P(A: sp.csr_matrix, theta: float = 0.25, max_interp: int = 4) -> sp.csr_matrix:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    diag = A.diagonal()
    max_off = _row_max_neg_offdiag(A)

    S_out: list[list[int]] = [[] for _ in range(n)]
    S_in: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        thr = theta * max_off[u]
        if thr <= 0.0:
            continue
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v != u and (-data[k]) >= thr:
                S_out[u].append(v)
                S_in[v].append(u)

    lam = np.array([len(S_in[u]) for u in range(n)], dtype=np.int32)
    order = np.argsort(-lam, kind='mergesort')
    state = np.zeros(n, dtype=np.int8)
    for u in order:
        if state[u] != 0:
            continue
        state[u] = 1
        for v in S_in[u]:
            if state[v] == 0:
                state[v] = -1
    for u in range(n):
        if state[u] == -1 and not any(state[v] == 1 for v in S_out[u]):
            state[u] = 1

    c_nodes = np.flatnonzero(state == 1)
    if len(c_nodes) >= n or len(c_nodes) == 0:
        return _pairwise_pass(A, theta=theta, quality_metric=True)
    c_map = -np.ones(n, dtype=np.int32)
    c_map[c_nodes] = np.arange(len(c_nodes), dtype=np.int32)

    rows, cols, vals = [], [], []
    for u in range(n):
        if state[u] == 1:
            rows.append(u)
            cols.append(int(c_map[u]))
            vals.append(1.0)
            continue
        c_nbrs, c_w = [], []
        sum_neg_all, sum_neg_c = 0.0, 0.0
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v == u:
                continue
            val = float(data[k])
            if val < 0.0:
                sum_neg_all += (-val)
                if state[v] == 1:
                    c_nbrs.append(int(c_map[v]))
                    c_w.append(-val)
                    sum_neg_c += (-val)
        if not c_nbrs or sum_neg_c <= 1e-15:
            continue
        w_arr = ((sum_neg_all / sum_neg_c) / float(diag[u])) * np.array(c_w, dtype=np.float64)
        c_arr = np.array(c_nbrs, dtype=np.int32)
        if len(c_arr) > max_interp:
            keep = np.argpartition(w_arr, -max_interp)[-max_interp:]
            old_sum = float(np.sum(w_arr))
            c_arr = c_arr[keep]
            w_arr = w_arr[keep]
            new_sum = float(np.sum(w_arr))
            if new_sum > 1e-15:
                w_arr *= old_sum / new_sum
        rows.extend([u] * len(c_arr))
        cols.extend(c_arr.tolist())
        vals.extend(w_arr.tolist())

    P = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(c_nodes)), dtype=np.float64)
    P.eliminate_zeros()
    return P


def _sa_aggregation_P(A: sp.csr_matrix, theta: float = 0.08, max_row: int = 4, omega_p: float = 0.75) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    n = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    sqrt_d = np.sqrt(A.diagonal())
    strong_nbrs: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        sdu = sqrt_d[u]
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v != u and (-data[k]) >= theta * sdu * sqrt_d[v]:
                strong_nbrs[u].append(v)

    agg = -np.ones(n, dtype=np.int32)
    n_c = 0
    for u in range(n):
        if agg[u] >= 0:
            continue
        nbrs = strong_nbrs[u]
        if all(agg[v] < 0 for v in nbrs):
            agg[u] = n_c
            for v in nbrs:
                agg[v] = n_c
            n_c += 1
    for u in range(n):
        if agg[u] >= 0:
            continue
        best_a, best_w = -1, -1.0
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v != u and agg[v] >= 0 and (-data[k]) > best_w:
                best_w = -float(data[k])
                best_a = int(agg[v])
        if best_a >= 0:
            agg[u] = best_a
        else:
            agg[u] = n_c
            n_c += 1
    if n_c >= n:
        agg = (np.arange(n, dtype=np.int32) // 2)
        n_c = int(agg.max()) + 1

    P0 = sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), agg)), shape=(n, n_c))
    P = _l1_jacobi_smooth_P(A, P0, agg, n_steps=1, max_row=max_row, omega=omega_p)
    return P, P0


def _relaxed_test_vectors(A: sp.csr_matrix, K: int = 4, nu: int = 3, seed: int = 7) -> np.ndarray:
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
    A: sp.csr_matrix, X: np.ndarray, tau_soc: float = 0.10,
    max_row: int = 2, max_agg_size: int = 4, omega_p: float = 0.75,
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
    P = _l1_jacobi_smooth_P(A, P0, inv, n_steps=1, max_row=max_row, omega=omega_p)
    return P, P0


def _work_ratio(A_list: list[sp.csr_matrix], P_list: list[sp.csr_matrix], smoothers: list[SmootherSpec], gammas: list[int]) -> float:
    L = len(P_list)
    w = float(A_list[L].shape[0] ** 2)
    for lv in range(L - 1, -1, -1):
        w = (
            (2.0 * float(smoothers[lv].sweeps_eff) + 1.0) * float(A_list[lv].nnz)
            + 2.0 * float(P_list[lv].nnz)
            + float(gammas[lv]) * w
        )
    return w / float(A_list[0].nnz)


def _make_smoother(A: sp.csr_matrix, kind: str, omega: float = 1.0, rcm: bool = True, cheb_deg: int = 2, nu: int = 1) -> SmootherSpec:
    if kind == 'l1_jacobi':
        return SmootherSpec(kind='l1_jacobi', nu=nu)
    if kind == 'ssor':
        perm = csgraph.reverse_cuthill_mckee(A, symmetric_mode=True).astype(np.int32) if rcm else None
        return SmootherSpec(kind='ssor', nu=nu, omega=omega, perm=perm)
    if kind == 'chebyshev':
        lmax = _estimate_lmax_dinv_a(A) * 1.08
        lmin = max(0.06 * lmax, 1e-4)
        return SmootherSpec(kind='chebyshev', nu=nu, degree=cheb_deg, lmin=lmin, lmax=lmax)
    raise ValueError(kind)


def _schedule_budget(
    A_list: list[sp.csr_matrix],
    P_list: list[sp.csr_matrix],
    smoothers: list[SmootherSpec],
    gamma_max: float,
    sched: str = 'gamma_then_sweep',
) -> tuple[list[SmootherSpec], list[int]]:
    L = len(P_list)
    gammas = [1] * L
    sms = list(smoothers)

    def try_gamma(lv: int) -> None:
        gammas[lv] = 2
        if _work_ratio(A_list, P_list, sms, gammas) > gamma_max - 1e-9:
            gammas[lv] = 1

    def try_bump_sweep(lv: int, max_nu: int = 2) -> None:
        old = sms[lv]
        if old.kind == 'chebyshev':
            if old.degree >= 4:
                return
            cand = SmootherSpec(kind='chebyshev', nu=old.nu, degree=old.degree + 1, lmin=old.lmin, lmax=old.lmax)
        else:
            if old.nu >= max_nu:
                return
            cand = SmootherSpec(kind=old.kind, nu=old.nu + 1, omega=old.omega, perm=old.perm)
        sms[lv] = cand
        if _work_ratio(A_list, P_list, sms, gammas) > gamma_max - 1e-9:
            sms[lv] = old

    if sched == 'none':
        return sms, gammas

    if sched == 'gamma_then_sweep':
        for lv in range(L - 2, 0, -1):
            try_gamma(lv)
        if L >= 2:
            try_gamma(0)
        for lv in range(L - 1, -1, -1):
            try_bump_sweep(lv, max_nu=2)
    elif sched == 'coarse_gamma_sweep_lv0':
        # Upgrade coarse gammas (lv >= 1) first, then finest sweeps, then lv 0 gamma, then remaining sweeps
        for lv in range(L - 2, 0, -1):
            try_gamma(lv)
        if L >= 1:
            try_bump_sweep(0, max_nu=2)
        if L >= 2:
            try_gamma(0)
        for lv in range(L - 1, 0, -1):
            try_bump_sweep(lv, max_nu=2)
    elif sched == 'sweep_then_gamma':
        for lv in range(L - 1, -1, -1):
            try_bump_sweep(lv, max_nu=2)
        for lv in range(L - 2, -1, -1):
            try_gamma(lv)
    return sms, gammas


# ============================================================================
# Unified Solver Dispatcher for All Candidate Configurations
# ============================================================================

def _build_notay_fallback(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float, omega: float = 1.0, rcm: bool = True, sched: str = 'gamma_then_sweep'):
    A = canonicalize_csr(A0)
    A_list = [A]
    P_list: list[sp.csr_matrix] = []
    sms: list[SmootherSpec] = []
    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P = _double_pairwise_P(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
        A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        P_list.append(P)
        A_list.append(A_next)
        sms.append(_make_smoother(A, 'ssor', omega=omega, rcm=rcm, nu=1))
        A = A_next
    sms, gammas = _schedule_budget(A_list, P_list, sms, gamma_max, sched=sched)
    if _work_ratio(A_list, P_list, sms, gammas) > gamma_max - 1e-9:
        # Ultra-lean triple-pairwise at lv 0 fallback
        return _build_weak(A0, n_coarse_max, gamma_max)
    return P_list, sms, gammas


def _build_weak(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float):
    A = canonicalize_csr(A0)
    A_list = [A]
    P_list: list[sp.csr_matrix] = []
    sms: list[SmootherSpec] = []
    while A.shape[0] > n_coarse_max and len(P_list) < 25:
        P = _double_pairwise_P(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=False)
        A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        P_list.append(P)
        A_list.append(A_next)
        sms.append(SmootherSpec(kind='l1_jacobi', nu=1))
        A = A_next
    gammas = [1] * len(P_list)
    if _work_ratio(A_list, P_list, sms, gammas) > gamma_max - 1e-9:
        # Extra unsmoothed pairwise pass at level 0 if hub fill-in exceeded budget
        A = canonicalize_csr(A0)
        A_list = [A]
        P_list = []
        sms = []
        lv = 0
        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P = _double_pairwise_P(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=False)
            if lv == 0 and P.shape[1] > n_coarse_max:
                A_tmp = (P.T @ A @ P).tocsr()
                P_extra = _pairwise_pass(A_tmp, theta=0.25, quality_metric=False)
                P = (P @ P_extra).tocsr()
            A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            P_list.append(P)
            A_list.append(A_next)
            sms.append(SmootherSpec(kind='l1_jacobi', nu=1))
            A = A_next
            lv += 1
        gammas = [1] * len(P_list)
    return P_list, sms, gammas


def build_candidate(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float, cfg: dict[str, Any]):
    fam = cfg['family']
    if fam == 'weak':
        return _build_weak(A0, n_coarse_max, gamma_max)

    if fam == 'notay':
        A = canonicalize_csr(A0)
        A_list = [A]
        P_list: list[sp.csr_matrix] = []
        sms: list[SmootherSpec] = []
        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P = _double_pairwise_P(A, n_coarse_max=n_coarse_max, theta=cfg['theta'], quality_metric=True)
            A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            P_list.append(P)
            A_list.append(A_next)
            sms.append(_make_smoother(A, 'ssor', omega=cfg['omega'], rcm=cfg['rcm'], nu=1))
            A = A_next
        sms, gammas = _schedule_budget(A_list, P_list, sms, gamma_max, sched=cfg['sched'])
        if _work_ratio(A_list, P_list, sms, gammas) > gamma_max - 1e-9:
            return _build_notay_fallback(A0, n_coarse_max, gamma_max)
        return P_list, sms, gammas

    if fam == 'rs':
        A = canonicalize_csr(A0)
        A_list = [A]
        P_list = []
        sms = []
        max_interp = 2 if gamma_max <= 9.0 else 4
        op_cap = 1.85 if gamma_max <= 9.0 else 3.20
        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P = _rs_cf_direct_P(A, theta=cfg['theta'], max_interp=max_interp)
            A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap or A_next.shape[0] > 0.72 * A.shape[0]:
                P = _double_pairwise_P(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
                A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            P_list.append(P)
            A_list.append(A_next)
            sms.append(_make_smoother(A, 'ssor', omega=cfg['omega'], rcm=cfg['rcm'], nu=1))
            A = A_next
        if _work_ratio(A_list, P_list, sms, [1] * len(P_list)) > gamma_max - 1e-9:
            return _build_notay_fallback(A0, n_coarse_max, gamma_max)
        sms, gammas = _schedule_budget(A_list, P_list, sms, gamma_max, sched=cfg['sched'])
        return P_list, sms, gammas

    if fam == 'sa':
        A = canonicalize_csr(A0)
        A_list = [A]
        P_list = []
        sms = []
        max_row = 3 if gamma_max <= 9.0 else 5
        op_cap = 1.90 if gamma_max <= 9.0 else 3.30
        sm_kind = cfg['smoother']
        cheb_deg = cfg.get('cheb_deg', 2)
        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P, P0 = _sa_aggregation_P(A, theta=cfg['theta'], max_row=max_row, omega_p=cfg['omega_p'])
            A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap or A_next.shape[0] > 0.72 * A.shape[0]:
                P = P0
                A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            if A_next.shape[0] > 0.75 * A.shape[0]:
                P = _double_pairwise_P(A, n_coarse_max=n_coarse_max, theta=0.25, quality_metric=True)
                A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
            P_list.append(P)
            A_list.append(A_next)
            sms.append(_make_smoother(A, sm_kind, omega=cfg.get('omega', 1.0), rcm=True, cheb_deg=cheb_deg, nu=1))
            A = A_next
        if _work_ratio(A_list, P_list, sms, [1] * len(P_list)) > gamma_max - 1e-9:
            return _build_notay_fallback(A0, n_coarse_max, gamma_max)
        sms, gammas = _schedule_budget(A_list, P_list, sms, gamma_max, sched=cfg['sched'])
        return P_list, sms, gammas

    if fam == 'lamg':
        A = canonicalize_csr(A0)
        A_list = [A]
        P_list = []
        sms = []
        lv = 0
        is_lean = gamma_max <= 9.0
        op_cap = cfg.get('op_cap_lean', 1.90) if is_lean else cfg.get('op_cap_std', 3.40)
        cal_mode = cfg['cal_mode']
        sm_kind = cfg['smoother']
        cheb_deg = cfg.get('cheb_deg', 2)
        elim_deg = cfg.get('elim_deg', 0)

        while A.shape[0] > n_coarse_max and len(P_list) < 25:
            P = None
            if elim_deg >= 2 and lv <= 1:
                P_el = _low_deg_elim_P(A, max_deg=elim_deg, min_frac=0.10)
                if P_el is not None and P_el.shape[1] < int(0.85 * A.shape[0]):
                    A_el = canonicalize_csr(0.5 * ((P_el.T @ A @ P_el) + (P_el.T @ A @ P_el).T))
                    if (sum(M.nnz for M in A_list) + A_el.nnz) / float(A0.nnz) <= op_cap:
                        P = P_el
                        A_next = A_el

            if P is None:
                X = _relaxed_test_vectors(A, K=cfg['K'], nu=3, seed=17 + lv)
                if cal_mode == 'cal2_std':
                    mr = 2 if ((not is_lean) or lv >= 1) else 1
                elif cal_mode == 'cal2_all':
                    mr = 2
                elif cal_mode == 'cal3_std':
                    mr = 3 if (not is_lean) else (2 if lv >= 1 else 1)
                elif cal_mode == 'cal3_all_std':
                    mr = 3 if (not is_lean) else 2
                else:
                    raise ValueError(cal_mode)

                P, P0 = _affinity_agg_P(
                    A, X, tau_soc=cfg['tau_soc'], max_row=mr,
                    max_agg_size=cfg['max_agg'], omega_p=cfg['omega_p'],
                )
                A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
                if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap:
                    if mr > 2:
                        P, P0 = _affinity_agg_P(
                            A, X, tau_soc=cfg['tau_soc'], max_row=2,
                            max_agg_size=cfg['max_agg'], omega_p=cfg['omega_p'],
                        )
                        A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
                    if (sum(M.nnz for M in A_list) + A_next.nnz) / float(A0.nnz) > op_cap:
                        P = P0
                        A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
                if A_next.shape[0] > int(0.72 * A.shape[0]) and A_next.shape[0] > n_coarse_max:
                    P2 = _pairwise_pass(A_next, theta=0.20, quality_metric=True)
                    P = (P @ P2).tocsr()
                    A_next = canonicalize_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))

            P_list.append(P)
            A_list.append(A_next)
            sms.append(_make_smoother(A, sm_kind, omega=cfg.get('omega', 1.0), rcm=cfg.get('rcm', True), cheb_deg=cheb_deg, nu=1))
            A = A_next
            lv += 1

        if _work_ratio(A_list, P_list, sms, [1] * len(P_list)) > gamma_max - 1e-9:
            return _build_notay_fallback(A0, n_coarse_max, gamma_max, omega=cfg.get('omega', 1.0))
        sms, gammas = _schedule_budget(A_list, P_list, sms, gamma_max, sched=cfg['sched'])
        return P_list, sms, gammas

    raise ValueError(fam)


def get_candidates() -> list[dict[str, Any]]:
    return [
        # Weak 0-pt anchor
        {'name': 'Weak_UA_L1Jac', 'family': 'weak'},
        # Family A: Classical Ruge-Stuben AMG (1987)
        {'name': 'RS_t25_ssor_v', 'family': 'rs', 'theta': 0.25, 'omega': 1.0, 'rcm': True, 'sched': 'none'},
        {'name': 'RS_t25_rcmssor_g', 'family': 'rs', 'theta': 0.25, 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep'},
        # Family B: Smoothed Aggregation SA-AMG (Vanek-Mandel-Brezina 1996)
        {'name': 'SA_t08_rcmssor_g', 'family': 'sa', 'theta': 0.08, 'omega_p': 0.75, 'smoother': 'ssor', 'omega': 1.0, 'sched': 'gamma_then_sweep'},
        {'name': 'SA_t08_rcmssor115_g', 'family': 'sa', 'theta': 0.08, 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.15, 'sched': 'gamma_then_sweep'},
        {'name': 'SA_t15_rcmssor115_g', 'family': 'sa', 'theta': 0.15, 'omega_p': 0.75, 'smoother': 'ssor', 'omega': 1.15, 'sched': 'gamma_then_sweep'},
        {'name': 'SA_t08_cheb2_g', 'family': 'sa', 'theta': 0.08, 'omega_p': 0.75, 'smoother': 'chebyshev', 'cheb_deg': 2, 'sched': 'gamma_then_sweep'},
        # Family C: Notay AGMG (2010/2012)
        {'name': 'Notay_t25_ssor100', 'family': 'notay', 'theta': 0.25, 'omega': 1.0, 'rcm': False, 'sched': 'gamma_then_sweep'},
        {'name': 'Notay_t25_rcm100', 'family': 'notay', 'theta': 0.25, 'omega': 1.0, 'rcm': True, 'sched': 'gamma_then_sweep'},
        {'name': 'Notay_t25_rcm115', 'family': 'notay', 'theta': 0.25, 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep'},
        {'name': 'Notay_t15_rcm115', 'family': 'notay', 'theta': 0.15, 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep'},
        # Family D: LAMG / LAMG+ Bootstrap Test-Vector Affinity AMG (Livne-Brandt 2012; Livne 2026)
        {'name': 'LAMG_cal2std_w100_t10', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal2_std', 'omega_p': 0.75, 'smoother': 'ssor', 'omega': 1.00, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal2std_w115_t10', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal2_std', 'omega_p': 0.75, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal2std_w125_t10', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal2_std', 'omega_p': 0.75, 'smoother': 'ssor', 'omega': 1.25, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal2all_w115_t10', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal2_all', 'omega_p': 0.75, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal2all_w115_t05', 'family': 'lamg', 'K': 4, 'tau_soc': 0.05, 'max_agg': 4, 'cal_mode': 'cal2_all', 'omega_p': 0.80, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal2all_w115_t15', 'family': 'lamg', 'K': 4, 'tau_soc': 0.15, 'max_agg': 4, 'cal_mode': 'cal2_all', 'omega_p': 0.80, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal3std_w115_t10', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal3_std', 'omega_p': 0.80, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_w115_t10', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_w125_t05', 'family': 'lamg', 'K': 6, 'tau_soc': 0.05, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.25, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_agg3_w115', 'family': 'lamg', 'K': 6, 'tau_soc': 0.08, 'max_agg': 3, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_elim2_w115', 'family': 'lamg', 'K': 6, 'tau_soc': 0.08, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'gamma_then_sweep', 'elim_deg': 2},
        {'name': 'LAMG_cal3all_cgs_w115', 'family': 'lamg', 'K': 6, 'tau_soc': 0.08, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'coarse_gamma_sweep_lv0', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_stg_w115', 'family': 'lamg', 'K': 6, 'tau_soc': 0.08, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.15, 'rcm': True, 'sched': 'sweep_then_gamma', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_cgs_w125', 'family': 'lamg', 'K': 6, 'tau_soc': 0.08, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'ssor', 'omega': 1.25, 'rcm': True, 'sched': 'coarse_gamma_sweep_lv0', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_cheb2', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'chebyshev', 'cheb_deg': 2, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
        {'name': 'LAMG_cal3all_cheb3', 'family': 'lamg', 'K': 4, 'tau_soc': 0.10, 'max_agg': 4, 'cal_mode': 'cal3_all_std', 'omega_p': 0.85, 'smoother': 'chebyshev', 'cheb_deg': 3, 'sched': 'gamma_then_sweep', 'elim_deg': 0},
    ]


_MATS: dict[str, sp.csr_matrix] = {}
_SPECS: list[dict[str, Any]] = []


def _init_worker(specs: list[dict[str, Any]]) -> None:
    global _MATS, _SPECS
    _SPECS = specs
    _MATS = {s['id']: generate_instance(s) for s in specs}


def _eval_candidate(cfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    max_solve_s = 0.0
    max_eval_s = 0.0
    for spec in _SPECS:
        A = _MATS[spec['id']]
        n_coarse_max = int(spec['n_coarse_max'])
        gamma_max = float(spec['gamma_max'])
        t0 = time.perf_counter()
        try:
            P_list, sms, gammas = build_candidate(A, n_coarse_max, gamma_max, cfg)
            solve_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            amg = VerifiedGalerkinAMG(A, P_list, sms, gammas, n_coarse_max=n_coarse_max, gamma_max=gamma_max)
            lmin, lmax, kap = estimate_kappa_lanczos(A, amg.apply, max_iters=200, tol=1e-3)
            eval_s = time.perf_counter() - t1
            err = log10_kappa(kap)
            max_solve_s = max(max_solve_s, solve_s)
            max_eval_s = max(max_eval_s, eval_s)
            rows.append({
                'id': spec['id'],
                'split': spec['split'],
                'family': spec['family'],
                'regime': spec['regime'],
                'ok': True,
                'log10_kappa': err,
                'cycle_complexity': amg.cycle_complexity,
                'solve_s': round(solve_s, 3),
                'eval_s': round(eval_s, 3),
            })
        except Exception as exc:
            solve_s = time.perf_counter() - t0
            max_solve_s = max(max_solve_s, solve_s)
            rows.append({
                'id': spec['id'],
                'split': spec['split'],
                'family': spec['family'],
                'regime': spec['regime'],
                'ok': False,
                'reason': str(exc),
                'log10_kappa': ERROR_CAP,
                'cycle_complexity': None,
                'solve_s': round(solve_s, 3),
                'eval_s': 0.0,
            })

    agg_all = aggregate(rows)
    agg_pub = aggregate([r for r in rows if r['split'] == 'public'])
    agg_sam = aggregate([r for r in rows if r['split'] == 'samples'])
    lean_e = float(np.mean([v['regimes']['lean'] for v in agg_all['families'].values()]))
    std_e = float(np.mean([v['regimes']['standard'] for v in agg_all['families'].values()]))
    fails = sum(not r['ok'] for r in rows)
    return {
        'name': cfg['name'],
        'cfg': cfg,
        'E_36': agg_all['raw_error'],
        'E_pub24': agg_pub['raw_error'],
        'E_sam12': agg_sam['raw_error'],
        'E_lean': lean_e,
        'E_std': std_e,
        'fails': fails,
        'max_solve_s': round(max_solve_s, 3),
        'max_eval_s': round(max_eval_s, 3),
        'families': agg_all['families'],
    }


def main() -> None:
    t_start = time.perf_counter()
    data_dir = ROOT / 'versions' / 'v1' / 'data'
    # STRICTLY public-only: samples (12) + public (24) = 36 cases; NEVER touch data/private!
    sam = json.loads((data_dir / 'samples' / 'instances.json').read_text())['instances']
    pub = json.loads((data_dir / 'public' / 'instances.json').read_text())['instances']
    specs = sam + pub
    assert len(specs) == 36 and all(s['split'] in ('samples', 'public') for s in specs)

    cands = get_candidates()
    print(f'Running pre-registered public-only sweep: {len(cands)} configs x {len(specs)} cases (4 workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker, initargs=(specs,)) as pool:
        results = list(pool.map(_eval_candidate, cands))

    weak_res = next(r for r in results if r['name'] == 'Weak_UA_L1Jac')
    strong_results = sorted([r for r in results if r['name'] != 'Weak_UA_L1Jac'], key=lambda r: (r['fails'] > 0, r['E_36']))
    winner = strong_results[0]
    U_36 = weak_res['E_36']
    W_36 = winner['E_36']

    print('\n' + '=' * 108)
    print(f"{'Candidate':26s} | {'E_36':>7s} | {'Pub24':>7s} | {'Lean':>7s} | {'Std':>7s} | {'Fails':>5s} | {'MaxSolv':>7s} | {'Score':>6s}")
    print('-' * 108)
    for r in [weak_res] + strong_results:
        sc = score_100(r['E_36'], U_36, W_36)
        print(
            f"{r['name']:26s} | {r['E_36']:7.4f} | {r['E_pub24']:7.4f} | {r['E_lean']:7.4f} | "
            f"{r['E_std']:7.4f} | {r['fails']:5d} | {r['max_solve_s']:6.2f}s | {sc:6.2f}"
        )
    print('=' * 108)
    elapsed = time.perf_counter() - t_start
    print(f'Winner: {winner["name"]} | U_36={U_36:.4f}, W_36={W_36:.4f}, max_solve_s={winner["max_solve_s"]:.2f}s | Sweep elapsed={elapsed:.1f}s')

    out_json = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out_json.write_text(json.dumps({
        'elapsed_s': round(elapsed, 2),
        'n_instances': len(specs),
        'U_36': U_36,
        'W_36': W_36,
        'winner': winner['name'],
        'winner_cfg': winner['cfg'],
        'results': [weak_res] + strong_results,
    }, indent=1) + '\n')
    print(f'Saved {out_json}')


if __name__ == '__main__':
    main()
