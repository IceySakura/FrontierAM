"""Weak reference (0-point anchor): global rank-k randomized SVD + coarse leaf diagonal estimate."""
from __future__ import annotations

import base64
import json
import sys

import numpy as np


def enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def dec(b64: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode('ascii')), dtype='<f8').reshape(shape).copy()


def main() -> None:
    init = json.loads(sys.stdin.readline())
    N, L, k, budget = int(init['N']), int(init['L']), int(init['k']), int(init['budget'])
    used = 0

    def query(op: str, X: np.ndarray) -> np.ndarray:
        nonlocal used
        X = np.asarray(X, dtype=np.float64)
        cols = X.shape[1]
        sys.stdout.write(json.dumps({'op': op, 'cols': cols, 'data_b64': enc(X)}) + '\n')
        sys.stdout.flush()
        rep = json.loads(sys.stdin.readline())
        if 'error' in rep:
            raise RuntimeError(rep['error'])
        used += cols
        return dec(rep['data_b64'], (N, cols))

    rng = np.random.default_rng(12345 + N * 31 + k * 7 + budget)
    s_lr = max(k, min(2 * k, budget // 3))
    Omega = rng.standard_normal((N, s_lr))
    Y = query('matvec', Omega)
    Q, _ = np.linalg.qr(Y, mode='reduced')
    Q = Q[:, :k]
    Z = query('rmatvec', Q)

    U_list, V_list, D_list = [], [], []
    Q_cur, Z_cur = Q.copy(), Z.copy()
    U_map, V_map, D_map = {}, {}, {}
    for ell in range(L, 0, -1):
        nb = 1 << ell
        U_ell = np.zeros((nb, 2 * k, k))
        V_ell = np.zeros((nb, 2 * k, k))
        D_ell = np.zeros((nb, 2 * k, 2 * k))
        Q_next = np.zeros((nb * k, k))
        Z_next = np.zeros((nb * k, k))
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            u_i, r_u = np.linalg.qr(Q_cur[a0:a1], mode='reduced')
            v_i, r_v = np.linalg.qr(Z_cur[a0:a1], mode='reduced')
            U_ell[i] = u_i
            V_ell[i] = v_i
            Q_next[i * k:(i + 1) * k] = r_u
            Z_next[i * k:(i + 1) * k] = r_v
        U_map[ell], V_map[ell], D_map[ell] = U_ell, V_ell, D_ell
        Q_cur, Z_cur = Q_next, Z_next
    D0 = Q_cur @ Z_cur.T

    rem = budget - used
    if rem >= 2 * k + 1:
        s_d = min(rem, 3 * k)
        Om_d = rng.standard_normal((N, s_d))
        Y_d = query('matvec', Om_d) - Q @ (Z.T @ Om_d)
        nb = 1 << L
        for i in range(nb):
            a0, a1 = i * 2 * k, (i + 1) * 2 * k
            D_map[L][i] = Y_d[a0:a1] @ np.linalg.pinv(Om_d[a0:a1])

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
