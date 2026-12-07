#!/usr/bin/env python3
"""Strong human AMG reference (r3/strong) for galerkin-amg v3.

Reference paper:
  A. Napov & Y. Notay, "An Algebraic Multigrid Method with Guaranteed Convergence Rate",
  SIAM J. Sci. Comput. 34(2) (2012) A1079-A1109.

Frozen configuration: NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05
  Selected strictly by the pre-registered public-only sweep (../SELECTION.md) over the
  reference paper's own 24-configuration parameter grid:
    - Quality-controlled multiple pairwise aggregation (Algorithms 5.1-5.3 + §5.3 CMK priority):
      kappa_bar_TG = 8.0, npass = 2, target tau = 4.0, max_agg_size = 32, n_stop = 24
    - Generalized AMLI Chebyshev coarse-grid cycle (Algorithm 4.1, Eqs. 4.3-4.5):
      gamma_target = 3, polynomial interval scaling alpha = 0.5
    - RCM-ordered SSOR smoother (omega = 1.15, nu_max = 3 allocated from remaining budget)

Completely self-contained (NumPy + SciPy + stdlib only, zero repository imports).
Usage: python3 solve.py input.npz output.npz
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

# Frozen pre-registered parameters (NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05)
KBAR = 8.0
NPASS = 2
TAU = 4.0
GAMMA_TARGET = 3
K_POLY_SCALE = 0.5
NU_MAX = 3
N_STOP = 24
OMEGA = 1.15
MAX_AGG_SIZE = 32


def _canon_csr(A: sp.spmatrix) -> sp.csr_matrix:
    M = sp.csr_matrix(A, dtype=np.float64, copy=True)
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    M.indptr = np.ascontiguousarray(M.indptr, dtype=np.int32)
    M.indices = np.ascontiguousarray(M.indices, dtype=np.int32)
    M.data = np.ascontiguousarray(M.data, dtype=np.float64)
    return M


def _amli_cheb_poly(k_next: float, gamma: int) -> tuple[list[float], float]:
    """Napov & Notay (2012) Eqs. (4.3)-(4.5) shifted Chebyshev AMLI polynomial p(t) on [1/k_next, 1]."""
    if gamma == 1:
        return [1.0], 1.0 / max(k_next, 1.0)
    k_eff = max(float(k_next), 1.05)
    a = 1.0 / k_eff
    z0 = (1.0 + a) / (1.0 - a)
    c1 = -2.0 / (1.0 - a)
    z_poly = np.poly1d([c1, z0])
    t0 = np.poly1d([1.0])
    t1 = z_poly
    for _ in range(2, gamma + 1):
        t0, t1 = t1, 2.0 * z_poly * t1 - t0
    Tg_z0 = float(t1(0.0))
    p_poly = (Tg_z0 - t1) / (1.0 + Tg_z0)
    coeffs = [float(x) for x in p_poly.coeffs[::-1][1:]]
    p_min = (Tg_z0 - 1.0) / (Tg_z0 + 1.0)
    return coeffs, p_min


def _check_mu_le_kbar(
    A_indptr: np.ndarray,
    A_indices: np.ndarray,
    A_data: np.ndarray,
    diag_A: np.ndarray,
    s_A: np.ndarray,
    G_nodes: list[int],
    kbar: float,
) -> bool:
    """Exact local aggregate quality check mu(G) <= kbar (Napov & Notay 2012 Theorem 3.2 & §5.2)."""
    k = len(G_nodes)
    if k <= 1:
        return True
    idx_map = {u: i for i, u in enumerate(G_nodes)}
    A_sub = np.zeros((k, k), dtype=np.float64)
    abs_in = np.zeros(k, dtype=np.float64)
    for i, u in enumerate(G_nodes):
        A_sub[i, i] = diag_A[u]
        for ptr in range(A_indptr[u], A_indptr[u + 1]):
            v = int(A_indices[ptr])
            if v != u and v in idx_map:
                val = float(A_data[ptr])
                j = idx_map[v]
                A_sub[i, j] += val
                abs_in[i] += abs(val)
    sigma_ext = np.maximum(0.0, s_A[G_nodes] - abs_in)
    A_G = A_sub.copy()
    np.fill_diagonal(A_G, np.diag(A_sub) - sigma_ext)
    M_G = A_sub.copy()
    np.fill_diagonal(M_G, np.diag(A_sub) + sigma_ext)
    m1 = M_G.sum(axis=1)
    denom = float(m1.sum())
    if denom <= 1e-30:
        return False
    H = kbar * A_G - (M_G - np.outer(m1, m1) / denom)
    H = 0.5 * (H + H.T)
    scale = max(1.0, float(np.max(np.abs(np.diag(M_G)))))
    H[np.diag_indices(k)] += 1e-11 * scale
    try:
        np.linalg.cholesky(H)
        return True
    except np.linalg.LinAlgError:
        return False


def _nn_pairwise_initial(
    A: sp.csr_matrix,
    kbar: float,
    cmk_order: np.ndarray,
) -> tuple[list[list[int]], np.ndarray, np.ndarray, np.ndarray]:
    """Algorithm 5.1: Initial quality-controlled pairwise aggregation with G_0 (Eq. 3.9) & CMK priority (§5.3)."""
    n = A.shape[0]
    diag = A.diagonal().copy()
    row_sum = np.maximum(0.0, np.asarray(A.sum(axis=1)).ravel())
    s = np.maximum(0.0, diag - row_sum)

    if kbar > 1.0 + 1e-9:
        ratio = (kbar + 1.0) / (kbar - 1.0)
        in_g0 = diag >= ratio * s - 1e-12 * diag
        if np.all(in_g0):
            in_g0[:] = False
    else:
        in_g0 = np.zeros(n, dtype=bool)

    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(A.indptr))
    cols = A.indices
    w = -A.data
    mask = (rows != cols) & (w > 0.0) & (~in_g0[rows]) & (~in_g0[cols])
    r, c, wm = rows[mask], cols[mask], w[mask]
    if len(r) > 0:
        di, dj = row_sum[r], row_sum[c]
        d_harm = np.where((di > 1e-30) & (dj > 1e-30), (di * dj) / np.maximum(di + dj, 1e-30), 0.0)
        den = wm + d_harm
        mi, mj = diag[r] + s[r], diag[c] + s[c]
        ei = np.maximum(0.0, mi - 2.0 * wm)
        ej = np.maximum(0.0, mj - 2.0 * wm)
        e_harm = np.where((ei > 1e-30) & (ej > 1e-30), (ei * ej) / np.maximum(ei + ej, 1e-30), 0.0)
        num = wm + e_harm
        mu = num / np.maximum(den, 1e-30)
        ok = mu <= kbar + 1e-12
        MU = sp.csr_matrix((mu[ok], (r[ok], c[ok])), shape=(n, n), dtype=np.float64)
        MU.sort_indices()
    else:
        MU = sp.csr_matrix((n, n), dtype=np.float64)

    rank = np.empty(n, dtype=np.int32)
    rank[cmk_order] = np.arange(n, dtype=np.int32)
    mu_ptr, mu_idx, mu_dat = MU.indptr, MU.indices, MU.data
    assigned = in_g0.copy()
    groups: list[list[int]] = []
    for u_np in cmk_order:
        u = int(u_np)
        if assigned[u]:
            continue
        best_v, best_mu, best_rk = -1, float('inf'), n + 1
        for k in range(mu_ptr[u], mu_ptr[u + 1]):
            v = int(mu_idx[k])
            if assigned[v]:
                continue
            mv = float(mu_dat[k])
            rk = int(rank[v])
            tol = 1e-12 * max(1.0, abs(mv))
            if mv < best_mu - tol or (abs(mv - best_mu) <= tol and rk < best_rk):
                best_mu, best_v, best_rk = mv, v, rk
        assigned[u] = True
        if best_v >= 0:
            assigned[best_v] = True
            groups.append([u, best_v])
        else:
            groups.append([u])
    return groups, diag, row_sum, s


def _groups_to_P(n: int, groups: list[list[int]]) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    for c, g in enumerate(groups):
        for u in g:
            rows.append(u)
            cols.append(c)
    return _canon_csr(
        sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(n, len(groups)),
        )
    )


def _nn_further_pass(
    A: sp.csr_matrix,
    diag_A: np.ndarray,
    row_sum_A: np.ndarray,
    s_A: np.ndarray,
    groups: list[list[int]],
    Ac: sp.csr_matrix,
    kbar: float,
    max_agg_size: int,
) -> list[list[int]]:
    """Algorithm 5.2: Further pairwise pass with lower-bound pre-filter (Appendix B) & exact mu(G_i U G_j) <= kbar."""
    nc = len(groups)
    diag_c = Ac.diagonal().copy()
    row_sum_c = np.array([float(row_sum_A[g].sum()) for g in groups], dtype=np.float64)
    s_c = np.maximum(0.0, diag_c - row_sum_c)

    rows = np.repeat(np.arange(nc, dtype=np.int32), np.diff(Ac.indptr))
    cols = Ac.indices
    w = -Ac.data
    mask = (rows != cols) & (w > 0.0)
    r, c, wm = rows[mask], cols[mask], w[mask]
    if len(r) > 0:
        di, dj = row_sum_c[r], row_sum_c[c]
        d_harm = np.where((di > 1e-30) & (dj > 1e-30), (di * dj) / np.maximum(di + dj, 1e-30), 0.0)
        den = wm + d_harm
        ei = np.maximum(0.0, diag_c[r] + s_c[r] - 2.0 * wm)
        ej = np.maximum(0.0, diag_c[c] + s_c[c] - 2.0 * wm)
        e_harm = np.where((ei > 1e-30) & (ej > 1e-30), (ei * ej) / np.maximum(ei + ej, 1e-30), 0.0)
        num = wm + e_harm
        mu_lb = num / np.maximum(den, 1e-30)
        ok = mu_lb <= kbar + 1e-12
        MU = sp.csr_matrix((mu_lb[ok], (r[ok], c[ok])), shape=(nc, nc), dtype=np.float64)
        MU.sort_indices()
    else:
        MU = sp.csr_matrix((nc, nc), dtype=np.float64)

    mu_ptr, mu_idx, mu_dat = MU.indptr, MU.indices, MU.data
    A_ptr, A_idx, A_dat = A.indptr, A.indices, A.data
    assigned = np.zeros(nc, dtype=bool)
    new_groups: list[list[int]] = []
    for u in range(nc):
        if assigned[u]:
            continue
        gu = groups[u]
        cands = [
            (float(mu_dat[k]), int(mu_idx[k]))
            for k in range(mu_ptr[u], mu_ptr[u + 1])
            if not assigned[int(mu_idx[k])] and len(gu) + len(groups[int(mu_idx[k])]) <= max_agg_size
        ]
        cands.sort()
        merged_v = -1
        for _, v in cands:
            if _check_mu_le_kbar(A_ptr, A_idx, A_dat, diag_A, s_A, gu + groups[v], kbar):
                merged_v = v
                break
        assigned[u] = True
        if merged_v >= 0:
            assigned[merged_v] = True
            new_groups.append(gu + groups[merged_v])
        else:
            new_groups.append(gu)
    return new_groups


def _nn_multi_pairwise(
    A: sp.csr_matrix,
    kbar: float,
    npass: int,
    tau: float,
    n_stop: int,
    first_level: bool,
    max_agg_size: int,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Algorithm 5.3: Multiple quality-controlled pairwise aggregation passes."""
    n = A.shape[0]
    cmk = (
        csgraph.reverse_cuthill_mckee(A, symmetric_mode=True)[::-1].astype(np.int32)
        if first_level
        else np.arange(n, dtype=np.int32)
    )
    cur_kbar = float(kbar)
    for _attempt in range(5):
        groups, diag_A, row_sum_A, s_A = _nn_pairwise_initial(A, cur_kbar, cmk)
        P = _groups_to_P(n, groups)
        Ac = _canon_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        for _s in range(2, npass + 1):
            if Ac.nnz <= A.nnz / tau or Ac.shape[0] <= n_stop:
                break
            groups = _nn_further_pass(A, diag_A, row_sum_A, s_A, groups, Ac, cur_kbar, max_agg_size=max_agg_size)
            P = _groups_to_P(n, groups)
            Ac = _canon_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        if Ac.shape[0] < int(0.95 * n) or Ac.shape[0] <= n_stop:
            return P, Ac
        cur_kbar *= 2.0

    agg = np.arange(n, dtype=np.int32) // 2
    nc = int(agg.max()) + 1
    P = _canon_csr(sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), agg)), shape=(n, nc)))
    Ac = _canon_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
    return P, Ac


def build_hierarchy(A0: sp.csr_matrix, n_coarse_max: int, gamma_max: float) -> dict[str, Any]:
    """Build frozen Napov & Notay (2012) strict Galerkin AMG + AMLI hierarchy."""
    n_stop = min(N_STOP, int(n_coarse_max))

    def _build_levels(extra_lv0_pass: int = 0) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix]]:
        A = _canon_csr(A0)
        A_list = [A]
        P_list: list[sp.csr_matrix] = []
        lv = 0
        while A.shape[0] > n_stop and len(P_list) < 25:
            np_lv = NPASS + (extra_lv0_pass if lv == 0 else 0)
            tau_lv = TAU * (2.0 if (lv == 0 and extra_lv0_pass > 0) else 1.0)
            P, Ac = _nn_multi_pairwise(
                A,
                kbar=KBAR,
                npass=np_lv,
                tau=tau_lv,
                n_stop=n_stop,
                first_level=(lv == 0),
                max_agg_size=MAX_AGG_SIZE,
            )
            P_list.append(P)
            A_list.append(Ac)
            A = Ac
            lv += 1
        return A_list, P_list

    A_list, P_list = _build_levels(extra_lv0_pass=0)
    L = len(P_list)

    def _work_ratio(Al: list[sp.csr_matrix], Pl: list[sp.csr_matrix], nus: list[int], gammas: list[int]) -> float:
        nl = len(Pl)
        w = float(Al[nl].shape[0] ** 2)
        for lv in range(nl - 1, -1, -1):
            w = (2.0 * float(nus[lv]) + 1.0) * float(Al[lv].nnz) + 2.0 * float(Pl[lv].nnz) + float(gammas[lv]) * w
        return w / float(Al[0].nnz)

    nus = [1] * L
    gammas = [1] * L
    if _work_ratio(A_list, P_list, nus, gammas) > gamma_max - 1e-9:
        A_list, P_list = _build_levels(extra_lv0_pass=1)
        L = len(P_list)
        nus = [1] * L
        gammas = [1] * L

    # Step 1: Allocate AMLI degree gamma_l <= GAMMA_TARGET on internal levels within budget
    if L >= 2 and GAMMA_TARGET >= 2:
        placed_uniform = False
        for g in range(GAMMA_TARGET, 1, -1):
            cand = [g if l < L - 1 else 1 for l in range(L)]
            if _work_ratio(A_list, P_list, nus, cand) <= gamma_max - 1e-9:
                gammas = cand
                placed_uniform = True
                break
        if not placed_uniform:
            for l in range(L - 2, -1, -1):
                for g in range(GAMMA_TARGET, 1, -1):
                    cand = gammas.copy()
                    cand[l] = g
                    if _work_ratio(A_list, P_list, nus, cand) <= gamma_max - 1e-9:
                        gammas = cand
                        break

    # Step 2: Spend any remaining budget on extra pre/post smoother sweeps up to NU_MAX (fine-to-coarse round robin)
    for _round in range(NU_MAX - 1):
        progressed = False
        for l in range(L):
            if nus[l] >= NU_MAX:
                continue
            cand_nu = nus.copy()
            cand_nu[l] += 1
            if _work_ratio(A_list, P_list, cand_nu, gammas) <= gamma_max - 1e-9:
                nus = cand_nu
                progressed = True
        if not progressed:
            break

    # Step 3: Compute shifted Chebyshev AMLI polynomials bottom-up (Napov & Notay 2012 Eqs. 4.3-4.5)
    polys: list[list[float]] = [[1.0]] * L
    k_base = max(1.05, KBAR * K_POLY_SCALE)
    k_cur = k_base
    for l in range(L - 1, -1, -1):
        g = gammas[l]
        if l == L - 1 or g == 1:
            polys[l] = [1.0]
            k_cur = k_base
        else:
            p_coeffs, p_min = _amli_cheb_poly(k_cur, g)
            polys[l] = p_coeffs
            k_cur = min(1e4, k_base / max(p_min, 1e-6))

    # Step 4: RCM-ordered SSOR smoothers + serialize output dictionary
    meta_levels: list[dict[str, Any]] = []
    perms: list[np.ndarray] = []
    for l in range(L):
        perm = csgraph.reverse_cuthill_mckee(A_list[l], symmetric_mode=True).astype(np.int32)
        meta_levels.append({
            'smoother': 'ssor',
            'nu': int(nus[l]),
            'omega': float(OMEGA),
            'gamma': int(gammas[l]),
            'poly': polys[l],
        })
        perms.append(perm)

    out: dict[str, Any] = {
        'num_levels': np.int64(L),
        'meta_json': np.array(json.dumps({'levels': meta_levels}, separators=(',', ':'))),
    }
    for l, P in enumerate(P_list):
        out[f'P_{l}_data'] = P.data
        out[f'P_{l}_indices'] = P.indices
        out[f'P_{l}_indptr'] = P.indptr
        out[f'P_{l}_shape'] = np.asarray(P.shape, dtype=np.int64)
        out[f'perm_{l}'] = np.ascontiguousarray(perms[l], dtype=np.int32)
    return out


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

    out = build_hierarchy(A, n_coarse_max, gamma_max)
    np.savez(out_path, **out)


if __name__ == '__main__':
    main()
