"""Entry point: JSON-lines protocol on stdin/stdout (see README.md)."""
from __future__ import annotations

import base64
import json
import sys

import numpy as np

from hss_solver import solve


def _enc(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype='<f8').tobytes()).decode('ascii')


def _dec(b64: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64.encode('ascii')), dtype='<f8').reshape(shape).copy()


def main() -> None:
    init = json.loads(sys.stdin.readline())
    N, L, k, budget = int(init['N']), int(init['L']), int(init['k']), int(init['budget'])
    used = 0

    def query(op: str, X: np.ndarray) -> np.ndarray:
        nonlocal used
        X = np.ascontiguousarray(X, dtype=np.float64)
        cols = X.shape[1]
        if cols == 0:
            return np.zeros((N, 0))
        if used + cols > budget:
            raise RuntimeError('query budget exceeded')
        sys.stdout.write(json.dumps({'op': op, 'cols': cols, 'data_b64': _enc(X)}) + '\n')
        sys.stdout.flush()
        rep = json.loads(sys.stdin.readline())
        if 'error' in rep:
            raise RuntimeError(rep['error'])
        used += cols
        return _dec(rep['data_b64'], (N, cols))

    seed = 20261201  # fixed seed: runs are deterministic
    D0, U, V, D, info = solve(N, L, k, budget,
                              lambda X: query('matvec', X), lambda X: query('rmatvec', X), seed=seed)
    payload = {
        'op': 'result',
        'D0': _enc(D0),
        'U': [_enc(U[ell]) for ell in range(L)],
        'V': [_enc(V[ell]) for ell in range(L)],
        'D': [_enc(D[ell]) for ell in range(L)],
    }
    sys.stdout.write(json.dumps(payload) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
