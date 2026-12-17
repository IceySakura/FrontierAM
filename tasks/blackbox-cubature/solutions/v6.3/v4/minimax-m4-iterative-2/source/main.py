#!/usr/bin/env python3
"""Black-box cubature under a fixed evaluation budget (JSON Lines protocol)."""
import json
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cub import Budget, solve_2d          # noqa: E402
from qmcpoly import solve_nd              # noqa: E402

MAXB = 512


class Protocol:
    def __init__(self):
        init = json.loads(sys.stdin.readline())
        self.d = int(init['dimension']); self.budget = int(init['budget']); self.seed = int(init.get('seed', 0))
        self.used = 0

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        X = np.clip(X, 0.0, 1.0)
        X = np.nan_to_num(X, nan=0.5, posinf=1.0, neginf=0.0)
        n = len(X)
        assert self.used + n <= self.budget, 'budget exceeded'
        out = []
        for start in range(0, n, MAXB):
            chunk = X[start:start + MAXB]
            print(json.dumps({'type': 'query', 'points': chunk.tolist()}), flush=True)
            msg = json.loads(sys.stdin.readline())
            out.extend(msg['values'])
        self.used += n
        fallback_values.extend(out)
        return np.asarray(out, dtype=float)

    @property
    def left(self):
        return self.budget - self.used


def main():
    f = Protocol()
    try:
        if f.d == 2:
            est, plain, lines = solve_2d(f, budget=f.budget)
        else:
            est, plain = solve_nd(f, f.d, budget=f.budget, seed=f.seed % (2 ** 31))
        if not np.isfinite(est):
            est = plain
        if not np.isfinite(est):
            est = 0.0
    except Exception as exc:                       # never fail: fall back to the plain sample mean
        sys.stderr.write(f'fallback after {type(exc).__name__}: {exc}\n')
        try:
            est = float(np.mean(fallback_values)) if fallback_values else 0.0
        except Exception:
            est = 0.0
    print(json.dumps({'type': 'result', 'estimate': float(est)}), flush=True)


fallback_values = []

if __name__ == '__main__':
    main()
