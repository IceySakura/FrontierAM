"""Strong human reference r2 (50-point anchor) for hss-approximation-v1.

Published human literature components (pre-registered & tuned on public 36 cases in ../SELECTION.md):
  1. Levitt & Martinsson (SISC 46(3), 2024, Alg. 3.1): block nullification with cross-level sketch reuse
     and §4 oversampled internal rank r = k + p (selected: p_half, r = min(k + ceil(k/2), max(k, floor((s-k)/2)))).
  2. Amsel et al. (SIMAX 47(2), 2026, §5 & Alg. 1): truncated-SVD local bases and bottom-up exact-SVD
     HSS recompression from rank r back to target rank k (also Xia et al., NLAA 2010; Massei et al., SISC 2020).
  3. Martinsson (SIMAX 2011 §3.1; SISC 2016 §4) & Halikias & Townsend (NLAA 2024 §3.3): 1-vector randomized
     symmetry check (reused as column 0) with one-sided sketching (s = Q - 1, V = U) on symmetric inputs.
  4. Martinsson & Tropp (Acta Numerica 2020 §10.2) & Levitt & Martinsson (2024 Remark 4.2): leaf-block
     Haar row-orthonormalized Gaussian test matrices (kappa = 1 at leaves).
  5. Halikias & Townsend (NLAA 31, 2024, §3.1 & §3.3, eq. (5)-(6)) + Paige & Saunders (ACM TOMS 1982):
     fixed-basis global linear least-squares recovery of diagonal and coupling blocks via 40 iterations of CGLS.
"""
from __future__ import annotations

import base64
import json
import math
import sys

import numpy as np


def enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def dec(b64: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode('ascii')), dtype='<f8').reshape(shape).copy()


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


def make_block_orth(N: int, s: int, leaf_size: int, rng: np.random.Generator) -> np.ndarray:
    G = rng.standard_normal((N, s))
    if s < leaf_size:
        return G
    nb = N // leaf_size
    out = np.empty_like(G)
    scale = math.sqrt(s / leaf_size)
    for i in range(nb):
        a0, a1 = i * leaf_size, (i + 1) * leaf_size
        Q, _ = np.linalg.qr(G[a0:a1].T, mode='reduced')
        out[a0:a1] = Q.T * scale
    return out


def proj_gauge(D_ell: np.ndarray, U_ell: np.ndarray, V_ell: np.ndarray, is_sym: bool) -> np.ndarray:
    core = np.einsum('iak,iab,ibl->ikl', U_ell, D_ell, V_ell, optimize=True)
    out = D_ell - np.einsum('iak,ikl,ibl->iab', U_ell, core, V_ell, optimize=True)
    if is_sym:
        out = 0.5 * (out + np.swapaxes(out, 1, 2))
    return out


def apply_hss_gen(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    D_map: dict[int, np.ndarray], D0: np.ndarray,
    x_down: dict[int, np.ndarray], transpose: bool = False,
) -> np.ndarray:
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


def adjoint_hss_gen(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    om_down: dict[int, np.ndarray], ps_down: dict[int, np.ndarray],
    Ry: np.ndarray, Rz: np.ndarray | None, is_sym: bool,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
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
        gD[ell] = proj_gauge(gD[ell], U_map[ell], V_map[ell], is_sym)
    return gD0, gD


def ht_cgls_refine(
    L: int, k: int, r: int,
    U_map: dict[int, np.ndarray], V_map: dict[int, np.ndarray],
    D_init: dict[int, np.ndarray], D0_init: np.ndarray,
    Om: np.ndarray, Y: np.ndarray, Ps: np.ndarray, Z: np.ndarray,
    is_sym: bool, iters: int = 40,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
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
    D = {ell: proj_gauge(D_init[ell], U_map[ell], V_map[ell], is_sym) for ell in range(1, L + 1)}

    def dot_params(a0, aD, b0, bD) -> float:
        val = float(np.sum(a0 * b0))
        for ell in range(1, L + 1):
            val += float(np.sum(aD[ell] * bD[ell]))
        return val

    Ry = Y - apply_hss_gen(L, k, r, U_map, V_map, D, D0, om_down, transpose=False)
    Rz = None if is_sym else (Z - apply_hss_gen(L, k, r, U_map, V_map, D, D0, ps_down, transpose=True))
    g0, gD = adjoint_hss_gen(L, k, r, U_map, V_map, om_down, ps_down, Ry, Rz, is_sym)
    p0 = g0.copy()
    pD = {ell: gD[ell].copy() for ell in range(1, L + 1)}
    gamma = dot_params(g0, gD, g0, gD)
    if gamma < 1e-30:
        return D0, D

    for _ in range(iters):
        qy = apply_hss_gen(L, k, r, U_map, V_map, pD, p0, om_down, transpose=False)
        denom = float(np.sum(qy * qy))
        if not is_sym:
            qz = apply_hss_gen(L, k, r, U_map, V_map, pD, p0, ps_down, transpose=True)
            denom += float(np.sum(qz * qz))
        else:
            qz = None
        if denom <= 1e-30:
            break
        alpha = gamma / denom
        D0 = D0 + alpha * p0
        for ell in range(1, L + 1):
            D[ell] = D[ell] + alpha * pD[ell]
        Ry = Ry - alpha * qy
        if not is_sym and Rz is not None and qz is not None:
            Rz = Rz - alpha * qz
        g0, gD = adjoint_hss_gen(L, k, r, U_map, V_map, om_down, ps_down, Ry, Rz, is_sym)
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


def recompress_alg1(
    B: np.ndarray, L: int, k: int, is_sym: bool,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    A_cur = 0.5 * (B + B.T) if is_sym else B.copy()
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
    return A_cur, U_map, V_map, D_map


def main() -> None:
    init = json.loads(sys.stdin.readline())
    N, L, k, budget = int(init['N']), int(init['L']), int(init['k']), int(init['budget'])

    def query(op: str, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        cols = X.shape[1]
        sys.stdout.write(json.dumps({'op': op, 'cols': cols, 'data_b64': enc(X)}) + '\n')
        sys.stdout.flush()
        rep = json.loads(sys.stdin.readline())
        if 'error' in rep:
            raise RuntimeError(rep['error'])
        return dec(rep['data_b64'], (N, cols))

    rng = np.random.default_rng(20261201 + N * 17 + k * 13 + budget)

    # 1. 1-vector randomized symmetry check (reused as column 0)
    v0 = rng.standard_normal((N, 1))
    y0 = query('matvec', v0)
    z0 = query('rmatvec', v0)
    is_sym = float(np.linalg.norm(y0 - z0)) / max(float(np.linalg.norm(y0)), 1e-30) < 1e-10
    rem = budget - 2
    if is_sym:
        Om_ex = make_block_orth(N, rem, 2 * k, rng)
        Y_ex = query('matvec', Om_ex)
        Om = np.hstack([v0, Om_ex])
        Y = np.hstack([y0, Y_ex])
        Ps, Z = Om, Y
    else:
        s_ex = rem // 2
        Om_ex = make_block_orth(N, s_ex, 2 * k, rng)
        Ps_ex = make_block_orth(N, s_ex, 2 * k, rng)
        Y_ex = query('matvec', Om_ex)
        Z_ex = query('rmatvec', Ps_ex)
        Om = np.hstack([v0, Om_ex])
        Y = np.hstack([y0, Y_ex])
        Ps = np.hstack([v0, Ps_ex])
        Z = np.hstack([z0, Z_ex])
    s = Om.shape[1]

    # 2. Internal oversampled rank (p_half, Levitt-Martinsson SISC 2024 §4)
    r = int(max(k, min(k + (k + 1) // 2, 2 * k, (s - k) // 2)))

    # 3. Levitt-Martinsson block nullification + Amsel et al. SVD local bases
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
                term1 = proj_u @ (Y_c[a0:a1] @ np.linalg.pinv(Om_c[a0:a1]))
                if is_sym:
                    term2 = (U_i @ U_i.T) @ term1.T
                    Di = term1 + term2
                    D_ell[i] = 0.5 * (Di + Di.T)
                else:
                    term2 = (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ np.linalg.pinv(Ps_c[a0:a1]))).T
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

    # 4. Halikias-Townsend (NLAA 2024 §3) global linear least-squares recovery via CGLS (40 iters)
    D0, D_map = ht_cgls_refine(L, k, r, U_map, V_map, D_map, D0, Om, Y, Ps, Z, is_sym, iters=40)

    # 5. Recompress oversampled rank-r HSS to target rank k (Amsel et al. Alg. 1 / Xia et al. 2010)
    if r > k:
        B_r = expand_hss_gen(L, k, r, U_map, V_map, D_map, D0)
        D0, U_map, V_map, D_map = recompress_alg1(B_r, L, k, is_sym=is_sym)

    payload = {
        'op': 'result',
        'D0': enc(D0),
        'U': [enc(U_map[ell]) for ell in range(1, L + 1)],
        'V': [enc(V_map[ell]) for ell in range(1, L + 1)],
        'D': [enc(D_map[ell]) for ell in range(1, L + 1)],
    }
    sys.stdout.write(json.dumps(payload) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
