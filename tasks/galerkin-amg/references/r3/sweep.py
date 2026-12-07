#!/usr/bin/env python3
"""Pre-registered public-only sweep for galerkin-amg v3 strong reference (r3).

Implements Napov & Notay (SIAM J. Sci. Comput. 34(2), 2012, pp. A1079-A1109):
  - Quality-controlled multiple pairwise aggregation (Algorithms 5.1-5.3 + §5.3 CMK priority)
  - Generalized AMLI Chebyshev coarse-grid cycle (Algorithm 4.1, Eqs. 4.3-4.5)
Sweeps the exact 24 configurations pre-registered in SELECTION.md over the 60 public instances
(12 samples + 48 public) only. Never touches private data or any model submission.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

ROOT = Path(__file__).resolve().parents[4]
V3_DIR = ROOT / 'tasks/galerkin-amg/versions/v3'
sys.path.insert(0, str(V3_DIR / 'generation'))
import amg_core as core  # noqa: E402


# ============================================================================
# Self-contained Napov & Notay (SISC 2012) Core Algorithm
# ============================================================================

@dataclass(frozen=True)
class NNConfig:
    name: str
    smoother: str          # 'l1_jacobi', 'ssor', 'chebyshev', 'jacobi'
    kbar: float            # quality threshold \bar{\kappa}_{TG}
    npass: int             # max pairwise passes per level (Algorithm 5.3)
    tau: float             # target coarsening factor (Algorithm 5.3)
    gamma_target: int      # target AMLI polynomial degree
    poly_mode: str = 'amli_nn'  # 'amli_nn' or 'stationary'
    k_poly_scale: float = 1.0   # scaling alpha on recursive k_l for AMLI Chebyshev interval
    nu_max: int = 1        # max pre/post smoother sweeps allocated from unused budget
    n_stop: int = 24       # coarsening stopping threshold (<= n_coarse_max)
    omega: float = 1.0     # SSOR relaxation parameter
    ordering: str = 'rcm'  # SSOR ordering ('cmk' or 'rcm')
    cheb_deg: int = 2      # Chebyshev smoother degree
    max_agg_size: int = 32 # aggregate size cap (cf. §6 bandwidth cap)


def _canon_csr(A: sp.spmatrix) -> sp.csr_matrix:
    M = sp.csr_matrix(A, dtype=np.float64, copy=True)
    M.sum_duplicates()
    M.eliminate_zeros()
    M.sort_indices()
    M.indptr = np.ascontiguousarray(M.indptr, dtype=np.int32)
    M.indices = np.ascontiguousarray(M.indices, dtype=np.int32)
    M.data = np.ascontiguousarray(M.data, dtype=np.float64)
    return M


def _est_lmax_dinv_a(A: sp.csr_matrix, n_steps: int = 25) -> float:
    diag = np.maximum(A.diagonal(), 1e-30)
    inv_sqrt = 1.0 / np.sqrt(diag)
    n = A.shape[0]
    rng = np.random.default_rng(7777 + n)
    x = rng.standard_normal(n)
    x /= max(float(np.linalg.norm(x)), 1e-30)
    lam = 1.0
    for _ in range(n_steps):
        y = inv_sqrt * (A @ (inv_sqrt * x))
        nrm = float(np.linalg.norm(y))
        if nrm <= 1e-30 or not math.isfinite(nrm):
            return 2.0
        lam = float(np.dot(x, y))
        x = y / nrm
    y = inv_sqrt * (A @ (inv_sqrt * x))
    return max(lam, float(np.dot(x, y)), 1e-6)


def _stationary_poly(gamma: int) -> list[float]:
    if gamma == 1:
        return [1.0]
    if gamma == 2:
        return [2.0, -1.0]
    return [float(((-1) ** (j - 1)) * math.comb(gamma, j)) for j in range(1, gamma + 1)]


def _amli_cheb_poly(k_next: float, gamma: int) -> tuple[list[float], float]:
    """Napov & Notay (2012) Eq. (4.3)-(4.5) shifted Chebyshev AMLI polynomial p(t) on [1/k_next, 1].
    Returns (coeffs [c_1, ..., c_gamma], p_min = min_{[1/k_next, 1]} p(t))."""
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
    block_m: bool,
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
    if block_m:
        M_G = A_sub.copy()
        np.fill_diagonal(M_G, np.diag(A_sub) + sigma_ext)
    else:
        M_G = np.diag(diag_A[G_nodes] + s_A[G_nodes])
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
    block_m: bool,
) -> tuple[list[list[int]], np.ndarray, np.ndarray, np.ndarray]:
    """Algorithm 5.1: Initial quality-controlled pairwise aggregation with G_0 (Eq. 3.9) & CMK priority (§5.3)."""
    n = A.shape[0]
    diag = A.diagonal().copy()
    row_sum = np.maximum(0.0, np.asarray(A.sum(axis=1)).ravel())
    s = np.maximum(0.0, diag - row_sum)  # -sum_{k!=i} a_ik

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
        if block_m:
            ei = np.maximum(0.0, mi - 2.0 * wm)
            ej = np.maximum(0.0, mj - 2.0 * wm)
            e_harm = np.where((ei > 1e-30) & (ej > 1e-30), (ei * ej) / np.maximum(ei + ej, 1e-30), 0.0)
            num = wm + e_harm
        else:
            num = (mi * mj) / np.maximum(mi + mj, 1e-30)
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
    block_m: bool,
    max_agg_size: int,
) -> list[list[int]]:
    """Algorithm 5.2: Further pairwise pass with lower-bound pre-filter (Appendix B) & exact mu(G_i U G_j) <= kbar."""
    nc = len(groups)
    diag_c = Ac.diagonal().copy()
    row_sum_c = np.array([float(row_sum_A[g].sum()) for g in groups], dtype=np.float64)
    s_c = np.maximum(0.0, diag_c - row_sum_c)
    if not block_m:
        m_c = np.array([float((diag_A[g] + s_A[g]).sum()) for g in groups], dtype=np.float64)

    rows = np.repeat(np.arange(nc, dtype=np.int32), np.diff(Ac.indptr))
    cols = Ac.indices
    w = -Ac.data
    mask = (rows != cols) & (w > 0.0)
    r, c, wm = rows[mask], cols[mask], w[mask]
    if len(r) > 0:
        di, dj = row_sum_c[r], row_sum_c[c]
        d_harm = np.where((di > 1e-30) & (dj > 1e-30), (di * dj) / np.maximum(di + dj, 1e-30), 0.0)
        den = wm + d_harm
        if block_m:
            ei = np.maximum(0.0, diag_c[r] + s_c[r] - 2.0 * wm)
            ej = np.maximum(0.0, diag_c[c] + s_c[c] - 2.0 * wm)
            e_harm = np.where((ei > 1e-30) & (ej > 1e-30), (ei * ej) / np.maximum(ei + ej, 1e-30), 0.0)
            num = wm + e_harm
        else:
            mi, mj = m_c[r], m_c[c]
            num = (mi * mj) / np.maximum(mi + mj, 1e-30)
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
            if _check_mu_le_kbar(A_ptr, A_idx, A_dat, diag_A, s_A, gu + groups[v], kbar, block_m=block_m):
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
    block_m: bool,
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
        groups, diag_A, row_sum_A, s_A = _nn_pairwise_initial(A, cur_kbar, cmk, block_m=block_m)
        P = _groups_to_P(n, groups)
        Ac = _canon_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        for _s in range(2, npass + 1):
            if Ac.nnz <= A.nnz / tau or Ac.shape[0] <= n_stop:
                break
            groups = _nn_further_pass(
                A, diag_A, row_sum_A, s_A, groups, Ac, cur_kbar, block_m=block_m, max_agg_size=max_agg_size
            )
            P = _groups_to_P(n, groups)
            Ac = _canon_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
        if Ac.shape[0] < int(0.95 * n) or Ac.shape[0] <= n_stop:
            return P, Ac
        cur_kbar *= 2.0

    # Last-resort pairwise fallback to guarantee termination
    agg = np.arange(n, dtype=np.int32) // 2
    nc = int(agg.max()) + 1
    P = _canon_csr(sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int32), agg)), shape=(n, nc)))
    Ac = _canon_csr(0.5 * ((P.T @ A @ P) + (P.T @ A @ P).T))
    return P, Ac


def build_nn_hierarchy(
    A0: sp.csr_matrix,
    n_coarse_max: int,
    gamma_max: float,
    cfg: NNConfig,
) -> dict[str, Any]:
    """Build Napov & Notay (2012) strict Galerkin AMG + AMLI hierarchy within exact cycle-work budget."""
    n_stop = min(int(cfg.n_stop), int(n_coarse_max))
    block_m = (cfg.smoother == 'ssor')

    def _build_levels(extra_lv0_pass: int = 0) -> tuple[list[sp.csr_matrix], list[sp.csr_matrix]]:
        A = _canon_csr(A0)
        A_list = [A]
        P_list: list[sp.csr_matrix] = []
        lv = 0
        while A.shape[0] > n_stop and len(P_list) < 25:
            np_lv = cfg.npass + (extra_lv0_pass if lv == 0 else 0)
            tau_lv = cfg.tau * (2.0 if (lv == 0 and extra_lv0_pass > 0) else 1.0)
            P, Ac = _nn_multi_pairwise(
                A,
                kbar=cfg.kbar,
                npass=np_lv,
                tau=tau_lv,
                n_stop=n_stop,
                first_level=(lv == 0),
                block_m=block_m,
                max_agg_size=cfg.max_agg_size,
            )
            P_list.append(P)
            A_list.append(Ac)
            A = Ac
            lv += 1
        return A_list, P_list

    A_list, P_list = _build_levels(extra_lv0_pass=0)
    L = len(P_list)

    def _work_ratio(Al: list[sp.csr_matrix], Pl: list[sp.csr_matrix], eff_sweeps: list[int], gammas: list[int]) -> float:
        nl = len(Pl)
        w = float(Al[nl].shape[0] ** 2)
        for lv in range(nl - 1, -1, -1):
            w = (2.0 * float(eff_sweeps[lv]) + 1.0) * float(Al[lv].nnz) + 2.0 * float(Pl[lv].nnz) + float(gammas[lv]) * w
        return w / float(Al[0].nnz)

    base_deg = [cfg.cheb_deg if cfg.smoother == 'chebyshev' else 1 for _ in range(L)]
    nus = [1] * L
    gammas = [1] * L

    # Ensure base V-cycle fits budget (if Chebyshev k=2 is tight on lean, reduce lv0 deg to 1; or extra pass at lv0)
    if _work_ratio(A_list, P_list, [nus[l] * base_deg[l] for l in range(L)], gammas) > gamma_max - 1e-9:
        if cfg.smoother == 'chebyshev':
            for l in range(L):
                base_deg[l] = 1
                if _work_ratio(A_list, P_list, [nus[i] * base_deg[i] for i in range(L)], gammas) <= gamma_max - 1e-9:
                    break
        if _work_ratio(A_list, P_list, [nus[l] * base_deg[l] for l in range(L)], gammas) > gamma_max - 1e-9:
            A_list, P_list = _build_levels(extra_lv0_pass=1)
            L = len(P_list)
            base_deg = [1] * L
            nus = [1] * L
            gammas = [1] * L

    # Step 1: Allocate AMLI degree gamma_l <= gamma_target on internal levels (lv < L-1) within budget
    eff_base = [nus[l] * base_deg[l] for l in range(L)]
    if L >= 2 and cfg.gamma_target >= 2:
        placed_uniform = False
        for g in range(cfg.gamma_target, 1, -1):
            cand = [g if l < L - 1 else 1 for l in range(L)]
            if _work_ratio(A_list, P_list, eff_base, cand) <= gamma_max - 1e-9:
                gammas = cand
                placed_uniform = True
                break
        if not placed_uniform:
            for l in range(L - 2, -1, -1):
                for g in range(cfg.gamma_target, 1, -1):
                    cand = gammas.copy()
                    cand[l] = g
                    if _work_ratio(A_list, P_list, eff_base, cand) <= gamma_max - 1e-9:
                        gammas = cand
                        break

    # Step 2: Spend any remaining budget on extra pre/post smoother sweeps up to nu_max (fine-to-coarse round robin)
    if cfg.nu_max > 1 and cfg.smoother != 'chebyshev':
        for _round in range(cfg.nu_max - 1):
            progressed = False
            for l in range(L):
                if nus[l] >= cfg.nu_max:
                    continue
                cand_nu = nus.copy()
                cand_nu[l] += 1
                if _work_ratio(A_list, P_list, [cand_nu[i] * base_deg[i] for i in range(L)], gammas) <= gamma_max - 1e-9:
                    nus = cand_nu
                    progressed = True
            if not progressed:
                break

    # Step 3: Compute per-level AMLI polynomials bottom-up (Napov & Notay 2012 Eqs. 4.3-4.5)
    polys: list[list[float]] = [[1.0]] * L
    k_base = max(1.05, cfg.kbar * cfg.k_poly_scale)
    k_cur = k_base
    for l in range(L - 1, -1, -1):
        g = gammas[l]
        if l == L - 1 or g == 1:
            polys[l] = [1.0]
            k_cur = k_base
        elif cfg.poly_mode == 'stationary':
            polys[l] = _stationary_poly(g)
        else:
            p_coeffs, p_min = _amli_cheb_poly(k_cur, g)
            polys[l] = p_coeffs
            k_cur = min(1e4, k_base / max(p_min, 1e-6))

    # Step 4: Build smoother metadata and optional permutations
    meta_levels: list[dict[str, Any]] = []
    perms: list[np.ndarray | None] = []
    for l in range(L):
        Al = A_list[l]
        if cfg.smoother == 'l1_jacobi':
            meta_levels.append({'smoother': 'l1_jacobi', 'nu': int(nus[l]), 'gamma': int(gammas[l]), 'poly': polys[l]})
            perms.append(None)
        elif cfg.smoother == 'ssor':
            rcm = csgraph.reverse_cuthill_mckee(Al, symmetric_mode=True).astype(np.int32)
            perm = rcm[::-1].copy() if cfg.ordering == 'cmk' else rcm
            meta_levels.append({
                'smoother': 'ssor',
                'nu': int(nus[l]),
                'omega': float(cfg.omega),
                'gamma': int(gammas[l]),
                'poly': polys[l],
            })
            perms.append(perm)
        elif cfg.smoother == 'chebyshev':
            lmax = _est_lmax_dinv_a(Al, n_steps=25)
            meta_levels.append({
                'smoother': 'chebyshev',
                'degree': int(base_deg[l]),
                'nu': int(nus[l]),
                'lmin': float(0.10 * lmax),
                'lmax': float(1.08 * lmax),
                'gamma': int(gammas[l]),
                'poly': polys[l],
            })
            perms.append(None)
        elif cfg.smoother == 'jacobi':
            lmax = _est_lmax_dinv_a(Al, n_steps=25)
            om = min(0.67, 1.85 / (1.08 * lmax))
            meta_levels.append({
                'smoother': 'jacobi',
                'nu': int(nus[l]),
                'omega': float(om),
                'gamma': int(gammas[l]),
                'poly': polys[l],
            })
            perms.append(None)
        else:
            raise ValueError(cfg.smoother)

    out: dict[str, Any] = {
        'num_levels': np.int64(L),
        'meta_json': np.array(json.dumps({'levels': meta_levels}, separators=(',', ':'))),
    }
    for l, P in enumerate(P_list):
        out[f'P_{l}_data'] = P.data
        out[f'P_{l}_indices'] = P.indices
        out[f'P_{l}_indptr'] = P.indptr
        out[f'P_{l}_shape'] = np.asarray(P.shape, dtype=np.int64)
        if perms[l] is not None:
            out[f'perm_{l}'] = np.ascontiguousarray(perms[l], dtype=np.int32)
    return out


# ============================================================================
# Exact 24 Pre-Registered Configurations (matching SELECTION.md Section 2)
# ============================================================================

GRID: list[NNConfig] = [
    # Group A: l1_jacobi (6)
    NNConfig('NN_l1_k11.5_p3_t8_g4_nu1',        'l1_jacobi', 11.5, 3, 8.0, 4, 'amli_nn',    1.0, 1, 24),
    NNConfig('NN_l1_k11.5_p5_t8_g4_nu1',        'l1_jacobi', 11.5, 5, 8.0, 4, 'amli_nn',    1.0, 1, 24),
    NNConfig('NN_l1_k14.0_p5_t8_g4_nu1',        'l1_jacobi', 14.0, 5, 8.0, 4, 'amli_nn',    1.0, 1, 24),
    NNConfig('NN_l1_k8.0_p3_t6_g3_nu2',         'l1_jacobi',  8.0, 3, 6.0, 3, 'amli_nn',    1.0, 2, 24),
    NNConfig('NN_l1_k11.5_p5_t8_g4_nu2_s16',    'l1_jacobi', 11.5, 5, 8.0, 4, 'amli_nn',    1.0, 2, 16),
    NNConfig('NN_l1_k11.5_p3_t8_g4_stat',       'l1_jacobi', 11.5, 3, 8.0, 4, 'stationary', 1.0, 1, 24),
    # Group B: ssor (14)
    NNConfig('NN_ssor_k8_p2_t4_g2_w100_cmk_nu1',    'ssor',  8.0, 2, 4.0, 2, 'amli_nn',    1.0, 1, 24, omega=1.00, ordering='cmk'),
    NNConfig('NN_ssor_k8_p2_t4_g3_w100_rcm_nu1',    'ssor',  8.0, 2, 4.0, 3, 'amli_nn',    1.0, 1, 24, omega=1.00, ordering='rcm'),
    NNConfig('NN_ssor_k8_p2_t4_g3_w100_rcm_nu3',    'ssor',  8.0, 2, 4.0, 3, 'amli_nn',    1.0, 3, 24, omega=1.00, ordering='rcm'),
    NNConfig('NN_ssor_k8_p2_t4_g3_w115_rcm_nu3',    'ssor',  8.0, 2, 4.0, 3, 'amli_nn',    1.0, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_a05','ssor',  8.0, 2, 4.0, 3, 'amli_nn',    0.5, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k6_p2_t4_g3_w115_rcm_nu3',    'ssor',  6.0, 2, 4.0, 3, 'amli_nn',    1.0, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k6_p2_t4_g2_w115_rcm_nu3',    'ssor',  6.0, 2, 4.0, 2, 'amli_nn',    1.0, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k11.5_p3_t8_g4_w100_rcm_nu2', 'ssor', 11.5, 3, 8.0, 4, 'amli_nn',    1.0, 2, 24, omega=1.00, ordering='rcm'),
    NNConfig('NN_ssor_k11.5_p5_t8_g4_w115_rcm_nu3', 'ssor', 11.5, 5, 8.0, 4, 'amli_nn',    1.0, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k11.5_p5_t8_g4_w115_rcm_nu3_a05','ssor',11.5,5,8.0, 4, 'amli_nn',    0.5, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k8_p3_t6_g3_w115_rcm_nu3',    'ssor',  8.0, 3, 6.0, 3, 'amli_nn',    1.0, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k8_p3_t6_g3_w115_rcm_nu3_s16','ssor',  8.0, 3, 6.0, 3, 'amli_nn',    1.0, 3, 16, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k8_p2_t4_g3_w115_rcm_nu3_stat','ssor', 8.0, 2, 4.0, 3, 'stationary', 1.0, 3, 24, omega=1.15, ordering='rcm'),
    NNConfig('NN_ssor_k8_p2_t4_g4_w115_rcm_nu3_a05','ssor',  8.0, 2, 4.0, 4, 'amli_nn',    0.5, 3, 16, omega=1.15, ordering='rcm'),
    # Group C: chebyshev & jacobi (4)
    NNConfig('NN_cheb2_k11.5_p5_t8_g4_nu1',     'chebyshev', 11.5, 5, 8.0, 4, 'amli_nn',   1.0, 1, 24, cheb_deg=2),
    NNConfig('NN_cheb2_k8_p3_t6_g3_nu1',        'chebyshev',  8.0, 3, 6.0, 3, 'amli_nn',   1.0, 1, 24, cheb_deg=2),
    NNConfig('NN_jac_k11.5_p5_t8_g4_nu2',       'jacobi',    11.5, 5, 8.0, 4, 'amli_nn',   1.0, 2, 24),
    NNConfig('NN_jac_k8_p3_t6_g3_nu2',          'jacobi',     8.0, 3, 6.0, 3, 'amli_nn',   1.0, 2, 24),
]


def _eval_config_on_cases(args: tuple[NNConfig, list[dict[str, Any]]]) -> dict[str, Any]:
    cfg, cases = args
    rows = []
    max_solve_s = 0.0
    for sp_case in cases:
        A = core.generate_instance(sp_case)
        t0 = time.monotonic()
        try:
            out = build_nn_hierarchy(A, int(sp_case['n_coarse_max']), float(sp_case['gamma_max']), cfg)
            solve_s = time.monotonic() - t0
            ev = core.evaluate_hierarchy(
                A, out, n_coarse_max=int(sp_case['n_coarse_max']), gamma_max=float(sp_case['gamma_max'])
            )
        except Exception as exc:
            solve_s = time.monotonic() - t0
            ev = {
                'ok': False, 'reason': str(exc), 'lmin': None, 'lmax': None, 'kappa': None,
                'log10_kappa': float(core.ERROR_CAP), 'cycle_complexity': None, 'op_complexity': None,
                'work_units': None, 'num_levels': None, 'n_coarse': None,
            }
        max_solve_s = max(max_solve_s, solve_s)
        rows.append({
            'id': sp_case['id'], 'split': sp_case['split'], 'family': sp_case['family'],
            'regime': sp_case['regime'], 'solve_s': round(solve_s, 4), **ev,
        })

    agg_all = core.aggregate(rows)
    agg_sam = core.aggregate([r for r in rows if r['split'] == 'samples'])
    agg_pub = core.aggregate([r for r in rows if r['split'] == 'public'])
    agg_lean = float(np.mean([f['regimes']['lean'] for f in agg_all['families'].values()]))
    agg_std = float(np.mean([f['regimes']['standard'] for f in agg_all['families'].values()]))
    fails = sum(not r['ok'] for r in rows)
    return {
        'name': cfg.name,
        'config': asdict(cfg),
        'E60': agg_all['raw_error'],
        'E_samples': agg_sam['raw_error'],
        'E_public': agg_pub['raw_error'],
        'E_lean': agg_lean,
        'E_standard': agg_std,
        'failures': fails,
        'max_solve_s': round(max_solve_s, 4),
        'eligible': (fails == 0) and (max_solve_s <= 15.0),
        'families': agg_all['families'],
        'rows': rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'sweep_results_public.json')
    args = ap.parse_args()

    sam = json.loads((V3_DIR / 'data/samples/instances.json').read_text())['instances']
    pub = json.loads((V3_DIR / 'data/public/instances.json').read_text())['instances']
    cases = sam + pub
    assert len(cases) == 60, f'expected 60 public cases, got {len(cases)}'

    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_eval_config_on_cases, [(cfg, cases) for cfg in GRID]))

    results.sort(key=lambda r: (not r['eligible'], r['E60'], r['max_solve_s']))
    args.out.write_text(json.dumps({
        'task': 'galerkin-amg-v3',
        'count_cases': len(cases),
        'count_configs': len(results),
        'elapsed_s': round(time.monotonic() - t0, 1),
        'results': results,
    }, indent=1) + '\n')

    print(f"\nSweep complete ({len(results)} configs x {len(cases)} public cases) in {time.monotonic() - t0:.1f}s\n")
    print(f"{'#':>2s} {'config':38s} {'E60':>7s} {'sam':>7s} {'pub':>7s} {'lean':>7s} {'std':>7s} {'fail':>4s} {'max_s':>6s}")
    print('-' * 92)
    for i, r in enumerate(results, 1):
        print(
            f"{i:2d} {r['name']:38s} {r['E60']:7.4f} {r['E_samples']:7.4f} {r['E_public']:7.4f} "
            f"{r['E_lean']:7.4f} {r['E_standard']:7.4f} {r['failures']:4d} {r['max_solve_s']:6.2f}"
        )


if __name__ == '__main__':
    main()
