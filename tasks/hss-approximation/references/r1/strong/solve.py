"""Strong reference (50-point anchor): Levitt-Martinsson (SISC 2024) + SVD basis (Amsel et al. SIMAX 2026 Sec 5)."""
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


def svd_basis(M: np.ndarray, k: int) -> np.ndarray:
    m, n = M.shape
    if n == 0:
        return np.eye(m, k, dtype=np.float64)
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    if U.shape[1] >= k:
        return U[:, :k]
    Q_full, _ = np.linalg.qr(np.hstack([U, np.eye(m, dtype=np.float64)]))
    return Q_full[:, :k]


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
    s = budget // 2
    Omega = rng.standard_normal((N, s))
    Psi = rng.standard_normal((N, s))
    Y = query('matvec', Omega)
    Z = query('rmatvec', Psi)

    U_map, V_map, D_map = {}, {}, {}
    Om_c, Ps_c, Y_c, Z_c = Omega, Psi, Y, Z

    for ell in range(L, 0, -1):
        nb = 1 << ell
        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            P_i = nullspace_basis(Om_c[a0:a1])
            Q_i = nullspace_basis(Ps_c[a0:a1])
            U_i = svd_basis(Y_c[a0:a1] @ P_i, k)
            V_i = svd_basis(Z_c[a0:a1] @ Q_i, k)
            U_ell[i], V_ell[i] = U_i, V_i
            proj_u = np.eye(2 * k) - U_i @ U_i.T
            proj_v = np.eye(2 * k) - V_i @ V_i.T
            term1 = proj_u @ (Y_c[a0:a1] @ np.linalg.pinv(Om_c[a0:a1]))
            term2 = (U_i @ U_i.T) @ (proj_v @ (Z_c[a0:a1] @ np.linalg.pinv(Ps_c[a0:a1]))).T
            D_ell[i] = term1 + term2
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell

        Om_b = Om_c.reshape(nb, 2 * k, s)
        Ps_b = Ps_c.reshape(nb, 2 * k, s)
        Y_b = Y_c.reshape(nb, 2 * k, s)
        Z_b = Z_c.reshape(nb, 2 * k, s)
        Y_sub = Y_b - np.einsum('iab,ibc->iac', D_ell, Om_b, optimize=True)
        Z_sub = Z_b - np.einsum('iba,ibc->iac', D_ell, Ps_b, optimize=True)
        Y_c = np.einsum('iak,iac->ikc', U_ell, Y_sub, optimize=True).reshape(nb * k, s)
        Z_c = np.einsum('iak,iac->ikc', V_ell, Z_sub, optimize=True).reshape(nb * k, s)
        Om_c = np.einsum('iak,iac->ikc', V_ell, Om_b, optimize=True).reshape(nb * k, s)
        Ps_c = np.einsum('iak,iac->ikc', U_ell, Ps_b, optimize=True).reshape(nb * k, s)

    D0 = 0.5 * (Y_c @ np.linalg.pinv(Om_c) + (Z_c @ np.linalg.pinv(Ps_c)).T)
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
