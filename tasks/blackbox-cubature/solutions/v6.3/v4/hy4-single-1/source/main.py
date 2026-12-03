#!/usr/bin/env python3
"""JSON Lines protocol driver for the cubature solver."""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from solver import solve


class Protocol:
    def __init__(self, d, budget, bounds=None):
        self.d = d
        self.budget = budget
        self.used = 0
        self.last = 0.0
        if bounds is None:
            bounds = [[0.0, 1.0]] * d
        b = np.asarray(bounds, dtype=float)
        self.lo = b[:, 0]
        self.hi = b[:, 1]
        self.volume = float(np.prod(self.hi - self.lo))

    def __call__(self, points):
        P = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
        assert P.ndim == 2 and P.shape[1] == self.d
        n = len(P)
        assert 0 < n <= 512 and self.used + n <= self.budget
        assert np.all(np.isfinite(P)) and P.min() >= 0.0 and P.max() <= 1.0
        self.used += n
        Q = self.lo + P * (self.hi - self.lo)
        print(json.dumps({'type': 'query', 'points': Q.tolist()}), flush=True)
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError('stdin closed')
        msg = json.loads(line)
        vals = np.asarray(msg['values'], dtype=float)
        assert len(vals) == n
        vals = np.where(np.isfinite(vals), vals, 0.0)
        self.last = float(np.mean(vals))
        return vals


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init['dimension'])
    budget = int(init['budget'])
    seed = int(init.get('seed', 0))
    q = Protocol(d, budget, init.get('bounds'))
    try:
        est = solve(q, d, budget, seed) * q.volume
    except Exception:
        est = q.last * q.volume
    if not np.isfinite(est):
        est = q.last
    if not np.isfinite(est):
        est = 0.0
    print(json.dumps({'type': 'result', 'estimate': float(est)}), flush=True)


if __name__ == '__main__':
    main()
