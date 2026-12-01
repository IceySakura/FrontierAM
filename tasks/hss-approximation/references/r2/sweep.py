"""Pre-registered 96-configuration public sweep for hss-approximation v1 r2 strong reference.

Strictly follows tasks/hss-approximation/references/r2/SELECTION.md:
  - Uses ONLY published human NLA methods (Levitt-Martinsson SISC 2024, Amsel et al. SIMAX 2026,
    Martinsson SIMAX 2011 / SISC 2016, Martinsson-Tropp Acta Numerica 2020,
    Halikias-Townsend NLAA 2024, Xia et al. NLAA 2010, Paige-Saunders TOMS 1982).
  - Tunes ONLY on samples (12) + public (24) = 36 instances (NEVER touches data/private).
  - Averages raw metric E over 3 fixed random seeds per instance.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tasks/hss-approximation/versions/v1/generation'))
from hss_core import HSSFactors, expand_hss, explicit_greedy_hss, log10_excess, make_matrix  # noqa: E402


# --- Core linear-algebra primitives (published human literature) ---------------------------------------


def nullspace_basis(M: np.ndarray) -> np.ndarray:
    r, s = M.shape
    if s <= r:
        return np.zeros((s, 0), dtype=np.float64)
    _, _, vt = np.linalg.svd(M, full_matrices=True)
    return vt[r:, :].T


def svd_basis(M: np.ndarray, r: int) -> np.ndarray:
    m, n = M.shape
    if r >= m:
        return np.eye(m, dtype=np.float64)
    if n == 0:
        return np.eye(m, r, dtype=np.float64)
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    if U.shape[1] >= r:
        return U[:, :r]
    Q_full, _ = np.linalg.qr(np.hstack([U, np.eye(m, dtype=np.float64)]))
    return Q_full[:, :r]


def make_test_matrix(N: int, s: int, leaf_size: int, mode: str, rng: np.random.Generator) -> np.ndarray:
    G = rng.standard_normal((N, s))
    if mode == 'gaussian':
        return G
    if mode == 'block_orth':
        # Leaf-block Haar row-orthonormalized Gaussian (Martinsson-Tropp 2020; LM 2024 Remark 4.2)
        if s < leaf_size:
            return G
        nb = N // leaf_size
        out = np.empty_like(G)
        scale = math.sqrt(s / leaf_size)
        for i in range(nb):
            a0, a1 = i * leaf_size, (i + 1) * leaf_size
            Q, _ = np.linalg.qr(G[a0:a1].T, mode='reduced')  # (s, leaf_size)
            out[a0:a1] = Q.T * scale
        return out
    raise ValueError(mode)


def choose_internal_rank(k: int, s: int, oversamp: str) -> int:
    if oversamp == 'p0':
        return k
    if oversamp == 'p_half':
        r_cap = k + (k + 1) // 2
        q_min = k
    elif oversamp == 'p_full':
        r_cap = 2 * k
        q_min = k
    elif oversamp == 'p_max':
        r_cap = 2 * k
        q_min = 4
    else:
        raise ValueError(oversamp)
    r_avail = (s - q_min) // 2
    return int(max(k, min(r_cap, 2 * k, r_avail)))


def _proj_gauge(D_ell: np.ndarray, U_ell: np.ndarray, V_ell: np.ndarray, is_sym: bool) -> np.ndarray:
    """Orthogonal projection of D_ell onto {X : U^T X V = 0} (and symmetric if is_sym)."""
    core = np.einsum('iak,iab,ibl->ikl', U_ell, D_ell, V_ell, optimize=True)
    out = D_ell - np.einsum('iak,ikl,ibl->iab', U_ell, core, V_ell, optimize=True)
    if is_sym:
        out = 0.5 * (out + np.swapaxes(out, 1, 2))
    return out


def _apply_hss_gen(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    D_map: dict[int, np.ndarray], D0: np.ndarray,
    x_down: dict[int, np.ndarray], transpose: bool = False,
) -> np.ndarray:
    """Apply generalized-rank (leaf 2k, internal rank r) HSS matrix to pre-compressed inputs."""
    if not transpose:
        W = D0 @ x_down[1]
        for ell in range(1, L + 1):
            nb = 1 << ell
            m = 2 * k if ell == L else 2 * r
            W_b = W.reshape(nb, r, -1)
            X_b = x_down[ell + 1].reshape(nb, m, -1)
            W = (
                np.einsum('iar,irc->iac', U_map[ell], W_b, optimize=True)
                + np.einsum('iab,ibc->iac', D_map[ell], X_b, optimize=True)
            ).reshape(nb * m, -1)
        return W
    else:
        W = D0.T @ x_down[1]
        for ell in range(1, L + 1):
            nb = 1 << ell
            m = 2 * k if ell == L else 2 * r
            W_b = W.reshape(nb, r, -1)
            X_b = x_down[ell + 1].reshape(nb, m, -1)
            W = (
                np.einsum('iar,irc->iac', V_map[ell], W_b, optimize=True)
                + np.einsum('iba,ibc->iac', D_map[ell], X_b, optimize=True)
            ).reshape(nb * m, -1)
        return W


def _adjoint_hss_gen(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    om_down: dict[int, np.ndarray], ps_down: dict[int, np.ndarray],
    Ry: np.ndarray, Rz: np.ndarray | None, is_sym: bool,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Exact Frobenius adjoint of D -> (B(D) Om, B(D)^T Ps) on the gauge subspace."""
    gD: dict[int, np.ndarray] = {}
    Gy = Ry
    for ell in range(L, 0, -1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        Gy_b = Gy.reshape(nb, m, -1)
        Om_b = om_down[ell + 1].reshape(nb, m, -1)
        gD[ell] = np.einsum('iac,ibc->iab', Gy_b, Om_b, optimize=True)
        Gy = np.einsum('iar,iac->irc', U_map[ell], Gy_b, optimize=True).reshape(nb * r, -1)
    gD0 = Gy @ om_down[1].T

    if not is_sym and Rz is not None:
        Gz = Rz
        for ell in range(L, 0, -1):
            nb = 1 << ell
            m = 2 * k if ell == L else 2 * r
            Gz_b = Gz.reshape(nb, m, -1)
            Ps_b = ps_down[ell + 1].reshape(nb, m, -1)
            gD[ell] = gD[ell] + np.einsum('iac,ibc->iab', Ps_b, Gz_b, optimize=True)
            Gz = np.einsum('iar,iac->irc', V_map[ell], Gz_b, optimize=True).reshape(nb * r, -1)
        gD0 = gD0 + ps_down[1] @ Gz.T

    if is_sym:
        gD0 = 0.5 * (gD0 + gD0.T)
    for ell in range(1, L + 1):
        gD[ell] = _proj_gauge(gD[ell], U_map[ell], V_map[ell], is_sym)
    return gD0, gD


def _ht_cgls_refine(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    D_init: dict[int, np.ndarray], D0_init: np.ndarray,
    Om: np.ndarray, Y: np.ndarray, Ps: np.ndarray, Z: np.ndarray,
    is_sym: bool, iters: int, lam: float,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Halikias-Townsend (NLAA 2024 Sec 3) linear least-squares recovery via CGLS (Paige-Saunders 1982)."""
    om_down = {L + 1: Om}
    ps_down = {L + 1: Ps}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        om_down[ell] = np.einsum(
            'iar,iac->irc', V_map[ell], om_down[ell + 1].reshape(nb, m, -1), optimize=True
        ).reshape(nb * r, -1)
        if is_sym:
            ps_down[ell] = om_down[ell]
        else:
            ps_down[ell] = np.einsum(
                'iar,iac->irc', U_map[ell], ps_down[ell + 1].reshape(nb, m, -1), optimize=True
            ).reshape(nb * r, -1)

    D0 = 0.5 * (D0_init + D0_init.T) if is_sym else D0_init.copy()
    D = {ell: _proj_gauge(D_init[ell], U_map[ell], V_map[ell], is_sym) for ell in range(1, L + 1)}

    def dot_params(a0, aD, b0, bD) -> float:
        s_val = float(np.sum(a0 * b0))
        for ell in range(1, L + 1):
            s_val += float(np.sum(aD[ell] * bD[ell]))
        return s_val

    Ry = Y - _apply_hss_gen(L, k, r, U_map, V_map, D, D0, om_down, transpose=False)
    Rz = None if is_sym else (Z - _apply_hss_gen(L, k, r, U_map, V_map, D, D0, ps_down, transpose=True))
    g0, gD = _adjoint_hss_gen(L, k, r, U_map, V_map, om_down, ps_down, Ry, Rz, is_sym)
    if lam > 0.0:
        g0 = g0 - lam * D0
        for ell in range(1, L + 1):
            gD[ell] = gD[ell] - lam * D[ell]

    p0 = g0.copy()
    pD = {ell: gD[ell].copy() for ell in range(1, L + 1)}
    gamma = dot_params(g0, gD, g0, gD)
    if gamma < 1e-30:
        return D0, D

    for _ in range(iters):
        qy = _apply_hss_gen(L, k, r, U_map, V_map, pD, p0, om_down, transpose=False)
        denom = float(np.sum(qy * qy))
        if not is_sym:
            qz = _apply_hss_gen(L, k, r, U_map, V_map, pD, p0, ps_down, transpose=True)
            denom += float(np.sum(qz * qz))
        else:
            qz = None
        if lam > 0.0:
            denom += lam * dot_params(p0, pD, p0, pD)
        if denom <= 1e-30:
            break
        alpha = gamma / denom
        D0 = D0 + alpha * p0
        for ell in range(1, L + 1):
            D[ell] = D[ell] + alpha * pD[ell]
        Ry = Ry - alpha * qy
        if not is_sym and Rz is not None and qz is not None:
            Rz = Rz - alpha * qz
        g0, gD = _adjoint_hss_gen(L, k, r, U_map, V_map, om_down, ps_down, Ry, Rz, is_sym)
        if lam > 0.0:
            g0 = g0 - lam * D0
            for ell in range(1, L + 1):
                gD[ell] = gD[ell] - lam * D[ell]
        gamma_new = dot_params(g0, gD, g0, gD)
        if gamma_new < 1e-30:
            break
        beta = gamma_new / gamma
        p0 = g0 + beta * p0
        for ell in range(1, L + 1):
            pD[ell] = gD[ell] + beta * pD[ell]
        gamma = gamma_new

    return D0, D


def expand_hss_gen(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    D_map: dict[int, np.ndarray], D0: np.ndarray,
) -> np.ndarray:
    B = D0.copy()
    for ell in range(1, L + 1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        B4 = B.reshape(nb, r, nb, r)
        tmp = np.einsum('iap,ipjq->iajq', U_map[ell], B4, optimize=True)
        B_next = np.einsum('iajq,jbq->iajb', tmp, V_map[ell], optimize=True).reshape(nb * m, nb * m)
        idx = np.arange(nb)
        B_next.reshape(nb, m, nb, m)[idx, :, idx, :] += D_map[ell]
        B = B_next
    return B


def recompress_explicit_alg1(B: np.ndarray, L: int, k: int, is_sym: bool) -> HSSFactors:
    """Exact bottom-up SVD HSS recompression (Xia et al. 2010; Amsel et al. SIMAX 2026 Alg. 1)."""
    if is_sym:
        A_cur = 0.5 * (B + B.T)
    else:
        A_cur = B.copy()
    U_map, V_map, D_map = {}, {}, {}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        n = nb * 2 * k
        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        blocks = A_cur.reshape(nb, 2 * k, nb, 2 * k)
        for i in range(nb):
            D_ell[i] = blocks[i, :, i, :]
            row_blks = np.concatenate([blocks[i, :, :i, :], blocks[i, :, i + 1:, :]], axis=1).reshape(2 * k, n - 2 * k)
            U_i, _, _ = np.linalg.svd(row_blks, full_matrices=False)
            U_ell[i] = U_i[:, :k]
            if is_sym:
                V_ell[i] = U_ell[i]
            else:
                col_blks = np.concatenate([blocks[:i, :, i, :], blocks[i + 1:, :, i, :]], axis=0).reshape(n - 2 * k, 2 * k)
                _, _, Vt_i = np.linalg.svd(col_blks, full_matrices=False)
                V_ell[i] = Vt_i[:k, :].T
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        idx = np.arange(nb)
        A_off = blocks.copy()
        A_off[idx, :, idx, :] = 0.0
        tmp = np.einsum('iak,iajb->ikjb', U_ell, A_off, optimize=True)
        A_cur = np.einsum('ikjb,jbl->ikjl', tmp, V_ell, optimize=True).reshape(nb * k, nb * k)
        if is_sym:
            A_cur = 0.5 * (A_cur + A_cur.T)
    return HSSFactors(L=L, k=k, D0=A_cur, U=U_map, V=V_map, D=D_map)


def run_config(
    A: np.ndarray, L: int, k: int, budget: int, cfg: dict, seed: int,
) -> HSSFactors:
    N = A.shape[0]
    rng = np.random.default_rng(seed)

    if cfg['sym']:
        # Randomized 1-vector symmetry check (reused as column 0 -> 0 wasted queries)
        v0 = rng.standard_normal((N, 1))
        y0 = A @ v0
        z0 = A.T @ v0
        is_sym = float(np.linalg.norm(y0 - z0)) / max(float(np.linalg.norm(y0)), 1e-30) < 1e-10
        rem = budget - 2
        if is_sym:
            s = rem + 1
            if cfg['sketch'] == 'block_orth' and s >= 2 * k:
                # Re-use v0 only for gaussian; for block_orth, build s-1 orthonormal columns cleanly on the remaining queries
                Om = make_test_matrix(N, rem, 2 * k, 'block_orth', rng)
                Y = A @ Om
                Om = np.hstack([v0, Om])
                Y = np.hstack([y0, Y])
            else:
                Om_ex = make_test_matrix(N, rem, 2 * k, cfg['sketch'], rng)
                Y_ex = A @ Om_ex
                Om = np.hstack([v0, Om_ex])
                Y = np.hstack([y0, Y_ex])
            Ps, Z = Om, Y
        else:
            s_ex = rem // 2
            Om_ex = make_test_matrix(N, s_ex, 2 * k, cfg['sketch'], rng)
            Ps_ex = make_test_matrix(N, s_ex, 2 * k, cfg['sketch'], rng)
            Y_ex = A @ Om_ex
            Z_ex = A.T @ Ps_ex
            Om = np.hstack([v0, Om_ex])
            Y = np.hstack([y0, Y_ex])
            Ps = np.hstack([v0, Ps_ex])
            Z = np.hstack([z0, Z_ex])
            s = Om.shape[1]
    else:
        is_sym = False
        s = budget // 2
        Om = make_test_matrix(N, s, 2 * k, cfg['sketch'], rng)
        Ps = make_test_matrix(N, s, 2 * k, cfg['sketch'], rng)
        Y = A @ Om
        Z = A.T @ Ps

    r = choose_internal_rank(k, s, cfg['oversamp'])

    # Levitt-Martinsson (SISC 2024) block nullification + Amsel et al. (SIMAX 2026) SVD bases
    U_map, V_map, D_map = {}, {}, {}
    Om_c, Ps_c, Y_c, Z_c = Om, Ps, Y, Z

    for ell in range(L, 0, -1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        U_ell = np.zeros((nb, m, r))
        V_ell = np.zeros((nb, m, r))
        D_ell = np.zeros((nb, m, m))
        for i in range(nb):
            a0, a1 = i * m, (i + 1) * m
            if r >= m:
                U_i = np.eye(m, dtype=np.float64)
                V_i = U_i
                D_ell[i] = 0.0
            else:
                P_i = nullspace_basis(Om_c[a0:a1])
                U_i = svd_basis(Y_c[a0:a1] @ P_i, r)
                if is_sym:
                    V_i = U_i
                else:
                    Q_i = nullspace_basis(Ps_c[a0:a1])
                    V_i = svd_basis(Z_c[a0:a1] @ Q_i, r)
                proj_u = np.eye(m) - U_i @ U_i.T
                proj_v = np.eye(m) - V_i @ V_i.T
                om_pinv = np.linalg.pinv(Om_c[a0:a1])
                term1 = proj_u @ (Y_c[a0:a1] @ om_pinv)
                if is_sym:
                    term2 = (U_i @ U_i.T) @ term1.T
                    Di = term1 + term2
                    D_ell[i] = 0.5 * (Di + Di.T)
                else:
                    ps_pinv = np.linalg.pinv(Ps_c[a0:a1])
                    term2 = (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ ps_pinv)).T
                    D_ell[i] = term1 + term2
            U_ell[i], V_ell[i] = U_i, V_i
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        Om_b = Om_c.reshape(nb, m, s)
        Ps_b = Ps_c.reshape(nb, m, s)
        Y_b = Y_c.reshape(nb, m, s)
        Z_b = Z_c.reshape(nb, m, s)
        Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
        Y_c = np.einsum('iar,iac->irc', U_ell, Y_sub, optimize=True).reshape(nb * r, s)
        Om_c = np.einsum('iar,iac->irc', V_ell, Om_b, optimize=True).reshape(nb * r, s)
        if is_sym:
            Z_c, Ps_c = Y_c, Om_c
        else:
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Z_c = np.einsum('iar,iac->irc', V_ell, Z_sub, optimize=True).reshape(nb * r, s)
            Ps_c = np.einsum('iar,iac->irc', U_ell, Ps_b, optimize=True).reshape(nb * r, s)

    if is_sym:
        D0_r = Y_c @ np.linalg.pinv(Om_c)
        D0 = 0.5 * (D0_r + D0_r.T)
    else:
        D0 = 0.5 * (Y_c @ np.linalg.pinv(Om_c) + (Z_c @ np.linalg.pinv(Ps_c)).T)

    if cfg['core'] != 'lm_seq':
        iters, lam = cfg['core']
        D0, D_map = _ht_cgls_refine(
            L, k, r, U_map, V_map, D_map, D0, Om, Y, Ps, Z, is_sym, iters=iters, lam=lam
        )

    if r == k:
        return HSSFactors(L=L, k=k, D0=D0, U=U_map, V=V_map, D=D_map)
    B_r = expand_hss_gen(L, k, r, U_map, V_map, D_map, D0)
    return recompress_explicit_alg1(B_r, L, k, is_sym=is_sym)


def verify_adjoint() -> None:
    """Verify <L(D), R> == <D, L*(R)> to machine precision for both sym and nonsym, r=k and r>k."""
    rng = np.random.default_rng(42)
    for is_sym in (False, True):
        for (L, k, r) in ((3, 2, 2), (3, 2, 3), (3, 2, 4)):
            N = (1 << (L + 1)) * k
            s = 12
            U_map, V_map, D_map = {}, {}, {}
            for ell in range(1, L + 1):
                nb = 1 << ell
                m = 2 * k if ell == L else 2 * r
                U_ell = np.zeros((nb, m, r))
                V_ell = np.zeros((nb, m, r))
                D_ell = rng.standard_normal((nb, m, m))
                for i in range(nb):
                    U_ell[i], _ = np.linalg.qr(rng.standard_normal((m, r)))
                    V_ell[i] = U_ell[i] if is_sym else np.linalg.qr(rng.standard_normal((m, r)))[0]
                U_map[ell], V_map[ell] = U_ell, V_ell
                D_map[ell] = _proj_gauge(D_ell, U_ell, V_ell, is_sym)
            D0 = rng.standard_normal((2 * r, 2 * r))
            if is_sym:
                D0 = 0.5 * (D0 + D0.T)
            Om = rng.standard_normal((N, s))
            Ps = Om if is_sym else rng.standard_normal((N, s))
            om_down, ps_down = {L + 1: Om}, {L + 1: Ps}
            for ell in range(L, 0, -1):
                nb = 1 << ell
                m = 2 * k if ell == L else 2 * r
                om_down[ell] = np.einsum('iar,iac->irc', V_map[ell], om_down[ell + 1].reshape(nb, m, -1)).reshape(nb * r, -1)
                ps_down[ell] = om_down[ell] if is_sym else np.einsum('iar,iac->irc', U_map[ell], ps_down[ell + 1].reshape(nb, m, -1)).reshape(nb * r, -1)
            Ry = rng.standard_normal((N, s))
            Rz = None if is_sym else rng.standard_normal((N, s))
            Ly = _apply_hss_gen(L, k, r, U_map, V_map, D_map, D0, om_down, transpose=False)
            lhs = float(np.sum(Ly * Ry))
            if not is_sym and Rz is not None:
                Lz = _apply_hss_gen(L, k, r, U_map, V_map, D_map, D0, ps_down, transpose=True)
                lhs += float(np.sum(Lz * Rz))
            g0, gD = _adjoint_hss_gen(L, k, r, U_map, V_map, om_down, ps_down, Ry, Rz, is_sym)
            rhs = float(np.sum(D0 * g0)) + sum(float(np.sum(D_map[ell] * gD[ell])) for ell in range(1, L + 1))
            rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
            assert rel < 1e-12, f'adjoint mismatch sym={is_sym} {(L,k,r)}: {lhs} vs {rhs} (rel={rel})'
    print('Adjoint verification passed (< 1e-12) for all cases.', flush=True)


# --- Worker for parallel 96-config sweep on 36 public instances ----------------------------------------

_INSTANCES: list[tuple[dict, np.ndarray]] = []


def _init_worker(specs: list[dict]) -> None:
    global _INSTANCES
    _INSTANCES = [(sp, make_matrix(sp)) for sp in specs]


def _eval_one_cfg(cfg: dict) -> dict:
    t0 = time.perf_counter()
    cell_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    pub_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    max_case_s = 0.0
    for sp, A in _INSTANCES:
        L, k, budget, lb = int(sp['L']), int(sp['k']), int(sp['budget']), float(sp['lb_frob2'])
        N = A.shape[0]
        errs = []
        for off in (0, 1, 2):
            ts = time.perf_counter()
            fac = run_config(A, L, k, budget, cfg, seed=20261201 + N * 17 + k * 13 + budget + off * 1009)
            dt = time.perf_counter() - ts
            if dt > max_case_s:
                max_case_s = dt
            B = expand_hss(fac)
            err = float(np.sum((A - B) ** 2))
            errs.append(log10_excess(err, lb))
        m_err = float(np.mean(errs))
        cell_vals[(sp['family'], sp['regime'])].append(m_err)
        if sp['split'] == 'public':
            pub_vals[(sp['family'], sp['regime'])].append(m_err)
    fams = sorted({sp['family'] for sp, _ in _INSTANCES})
    fam_means = {}
    for f in fams:
        rt = float(np.mean(cell_vals[(f, 'tight')]))
        rm = float(np.mean(cell_vals[(f, 'moderate')]))
        fam_means[f] = {'tight': rt, 'moderate': rm, 'mean': 0.5 * (rt + rm)}
    raw_all = float(np.mean([fam_means[f]['mean'] for f in fams]))
    raw_pub = float(np.mean([0.5 * (np.mean(pub_vals[(f, 'tight')]) + np.mean(pub_vals[(f, 'moderate')])) for f in fams]))
    return {
        'cfg': cfg,
        'E_36': raw_all,
        'E_pub24': raw_pub,
        'tight': float(np.mean([fam_means[f]['tight'] for f in fams])),
        'moderate': float(np.mean([fam_means[f]['moderate'] for f in fams])),
        'families': fam_means,
        'max_case_s': round(max_case_s, 3),
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    verify_adjoint()
    data_dir = ROOT / 'tasks/hss-approximation/versions/v1/data'
    samples = json.loads((data_dir / 'samples/instances.json').read_text())['instances']
    public = json.loads((data_dir / 'public/instances.json').read_text())['instances']
    specs = samples + public
    assert len(specs) == 36, len(specs)

    cores = ['lm_seq', (20, 0.0), (20, 1e-4), (40, 0.0), (40, 1e-4), (40, 1e-2)]
    grid = []
    for sym in (False, True):
        for sketch in ('gaussian', 'block_orth'):
            for oversamp in ('p0', 'p_half', 'p_full', 'p_max'):
                for core in cores:
                    grid.append({'sym': sym, 'sketch': sketch, 'oversamp': oversamp, 'core': core})
    assert len(grid) == 96, len(grid)
    print(f'Running {len(grid)} configs x {len(specs)} public instances x 3 seeds...', flush=True)

    t0 = time.perf_counter()
    workers = int(os.environ.get('SWEEP_WORKERS', '4'))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(specs,)) as pool:
        results = list(pool.map(_eval_one_cfg, grid))
    results.sort(key=lambda r: r['E_36'])

    r1 = next(r for r in results if r['cfg'] == {'sym': False, 'sketch': 'gaussian', 'oversamp': 'p0', 'core': 'lm_seq'})
    print(f'\nDone in {time.perf_counter() - t0:.1f}s.')
    print(f"r1 baseline (36 public, 3-seed avg): E_36={r1['E_36']:.4f} (pub24={r1['E_pub24']:.4f}, tight={r1['tight']:.4f}, mod={r1['moderate']:.4f}, max={r1['max_case_s']}s)")
    print('\nTop 15 configurations:')
    for idx, r in enumerate(results[:15], 1):
        c = r['cfg']
        print(f"  {idx:2d}. E_36={r['E_36']:.4f} (pub24={r['E_pub24']:.4f}, tight={r['tight']:.4f}, mod={r['moderate']:.4f}, max={r['max_case_s']}s) | "
              f"sym={str(c['sym']):5s} sketch={c['sketch']:10s} ov={c['oversamp']:6s} core={c['core']}")

    out_path = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out_path.write_text(json.dumps({'r1': r1, 'ranked': results}, indent=1) + '\n')
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
