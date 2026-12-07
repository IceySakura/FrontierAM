"""Strong human reference r3 (50-point anchor) for hss-approximation-v5.

Reference paper:
  N. Amsel, T. Chen, F. Duman Keles, D. Halikias, C. Musco, C. Musco & D. Persson,
  "Quasi-optimal Hierarchically Semi-separable Matrix Approximation",
  SIAM J. Matrix Anal. Appl. (SIMAX) 47(2) (2026) 586-621 (arXiv:2505.16937),
  Algorithm 2 & Theorem 13 (with Algorithm 1 from the same paper for rank recompression).

Frozen configuration selected by the pre-registered 42-configuration public-only sweep
in ../SELECTION.md: `A2_6k_unif_os_exact`:
  - Pure i.i.d. standard Gaussian two-sided sketching (no symmetry test, no block-orth, no CGLS).
  - Target per-level sketch width s_target = 6k, determining R = max(1, min(L, floor(Q_side / (6k))))
    evenly spaced refreshed levels (R in {2, 3} fresh levels via eq. (4.3) recursion on moderate
    budgets; R = 1 with §4.4 telescoping propagation when tight O(k) budget < 4 * s_target; R = L
    literal Algorithm 2 when Q >= 12 k L).
  - Uniform column allocation across the R refreshed levels; shared basis/diagonal sketch; exact
    Moore-Penrose pseudoinverse (rcond = 1e-12); sketched root block D^(0).
  - Internal oversampling rank r = min(k + ceil(k/2), 2k - 1) when every refreshed level satisfies
    s_ell >= 3r + 2, followed by exact bottom-up truncated-SVD recompression (Algorithm 1 of the
    same paper) back to target rank k.

Self-contained (NumPy + stdlib only, no repository imports).
"""
from __future__ import annotations

import base64
import json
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
    B: np.ndarray, L: int, k: int,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Exact bottom-up truncated-SVD HSS compression (Amsel et al. SIMAX 2026 Algorithm 1)."""
    A_cur = B.copy()
    U_map, V_map, D_map = {}, {}, {}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        n = nb * 2 * k
        U_ell = np.zeros((nb, 2 * k, k), dtype=np.float64)
        V_ell = np.zeros((nb, 2 * k, k), dtype=np.float64)
        D_ell = np.zeros((nb, 2 * k, 2 * k), dtype=np.float64)
        blocks = A_cur.reshape(nb, 2 * k, nb, 2 * k)
        for i in range(nb):
            D_ell[i] = blocks[i, :, i, :]
            row_blks = np.concatenate([blocks[i, :, :i, :], blocks[i, :, i + 1:, :]], axis=1).reshape(2 * k, n - 2 * k)
            U_i, _, _ = np.linalg.svd(row_blks, full_matrices=False)
            U_ell[i] = U_i[:, :k]
            col_blks = np.concatenate([blocks[:i, :, i, :], blocks[i + 1:, :, i, :]], axis=0).reshape(n - 2 * k, 2 * k)
            _, _, Vt_i = np.linalg.svd(col_blks, full_matrices=False)
            V_ell[i] = Vt_i[:k, :].T
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        idx = np.arange(nb)
        A_off = blocks.copy()
        A_off[idx, :, idx, :] = 0.0
        tmp = np.einsum('iak,iajb->ikjb', U_ell, A_off, optimize=True)
        A_cur = np.einsum('ikjb,jbl->ikjl', tmp, V_ell, optimize=True).reshape(nb * k, nb * k)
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

    rng = np.random.default_rng(20261207 + N * 17 + k * 13 + budget)

    # Frozen configuration: s_target = 6k, uniform allocation across R refreshed levels, oversamp = half, pinv = exact
    s_target = 6 * k
    per_side = budget // 2
    R = max(1, min(L, per_side // s_target))
    refresh_list = sorted({L - (j * L) // R for j in range(R)}, reverse=True)
    R = len(refresh_list)
    base = per_side // R
    extra = per_side - base * R
    widths = [base + (1 if j < extra else 0) for j in range(R)]
    s_for = dict(zip(refresh_list, widths))

    r = k
    cand_r = min(k + (k + 1) // 2, 2 * k - 1)
    if cand_r > k and min(widths) >= 3 * cand_r + 2:
        r = cand_r

    U_map: dict[int, np.ndarray] = {}
    V_map: dict[int, np.ndarray] = {}
    D_map: dict[int, np.ndarray] = {}

    def apply_level(ell_cur: int, X: np.ndarray, transpose: bool) -> np.ndarray:
        """Exact recursion eq. (4.3) of Amsel et al. (SIMAX 2026) to apply A^(ell_cur+1) or its transpose."""
        xs = {ell_cur + 1: X}
        cols = X.shape[1]
        for lv in range(ell_cur + 1, L + 1):
            nb = 1 << lv
            m_lv = 2 * k if lv == L else 2 * r
            W = U_map[lv] if transpose else V_map[lv]
            xs[lv + 1] = np.einsum('iar,irc->iac', W, xs[lv].reshape(nb, r, cols), optimize=True).reshape(nb * m_lv, cols)
        Y = query('rmatvec' if transpose else 'matvec', xs[L + 1])
        for lv in range(L, ell_cur, -1):
            nb = 1 << lv
            m_lv = 2 * k if lv == L else 2 * r
            Y_b = Y.reshape(nb, m_lv, cols)
            X_b = xs[lv + 1].reshape(nb, m_lv, cols)
            D_lv = np.swapaxes(D_map[lv], -1, -2) if transpose else D_map[lv]
            W_out = V_map[lv] if transpose else U_map[lv]
            Y_sub = Y_b - np.einsum('iab,ibc->iac', D_lv, X_b, optimize=True)
            Y = np.einsum('iar,iac->irc', W_out, Y_sub, optimize=True).reshape(nb * r, cols)
        return Y

    Om_c = Ps_c = Y_c = Z_c = None

    for ell in range(L, 0, -1):
        nb = 1 << ell
        m = 2 * k if ell == L else 2 * r
        n_cur = nb * m
        if ell in s_for:
            s_tot = s_for[ell]
            Om_c = rng.standard_normal((n_cur, s_tot))
            Ps_c = rng.standard_normal((n_cur, s_tot))
            Y_c = apply_level(ell, Om_c, transpose=False)
            Z_c = apply_level(ell, Ps_c, transpose=True)

        U_ell = np.zeros((nb, m, r), dtype=np.float64)
        V_ell = np.zeros((nb, m, r), dtype=np.float64)
        D_ell = np.zeros((nb, m, m), dtype=np.float64)
        for i in range(nb):
            a0, a1 = i * m, (i + 1) * m
            P_i = nullspace_basis(Om_c[a0:a1])
            Q_i = nullspace_basis(Ps_c[a0:a1])
            U_i = svd_basis(Y_c[a0:a1] @ P_i, r)
            V_i = svd_basis(Z_c[a0:a1] @ Q_i, r)
            U_ell[i], V_ell[i] = U_i, V_i
            proj_u = np.eye(m) - U_i @ U_i.T
            proj_v = np.eye(m) - V_i @ V_i.T
            t1 = proj_u @ (Y_c[a0:a1] @ np.linalg.pinv(Om_c[a0:a1], rcond=1e-12))
            t2 = (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ np.linalg.pinv(Ps_c[a0:a1], rcond=1e-12))).T
            D_ell[i] = t1 + t2
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        if ell == 1 or (ell - 1) not in s_for:
            s_cur = Om_c.shape[1]
            Om_b = Om_c.reshape(nb, m, s_cur)
            Ps_b = Ps_c.reshape(nb, m, s_cur)
            Y_b = Y_c.reshape(nb, m, s_cur)
            Z_b = Z_c.reshape(nb, m, s_cur)
            Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
            Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
            Y_c = np.einsum('iar,iac->irc', U_ell, Y_sub, optimize=True).reshape(nb * r, s_cur)
            Z_c = np.einsum('iar,iac->irc', V_ell, Z_sub, optimize=True).reshape(nb * r, s_cur)
            Om_c = np.einsum('iar,iac->irc', V_ell, Om_b, optimize=True).reshape(nb * r, s_cur)
            Ps_c = np.einsum('iar,iac->irc', U_ell, Ps_b, optimize=True).reshape(nb * r, s_cur)

    D0 = 0.5 * (
        Y_c @ np.linalg.pinv(Om_c, rcond=1e-12)
        + (Z_c @ np.linalg.pinv(Ps_c, rcond=1e-12)).T
    )

    if r > k:
        B_r = expand_hss_gen(L, k, r, U_map, V_map, D_map, D0)
        D0, U_map, V_map, D_map = recompress_alg1(B_r, L, k)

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
