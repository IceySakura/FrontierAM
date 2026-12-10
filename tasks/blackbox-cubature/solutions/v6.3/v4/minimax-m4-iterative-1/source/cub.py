#!/usr/bin/env python3
"""Black-box cubature on [0,1]^d with a fixed evaluation budget (JSON Lines protocol)."""
import json
import sys
import time

import numpy as np

T_START = time.time()


class Oracle:
    """Batched query interface enforcing the protocol limits."""

    MAX_BATCH = 512

    def __init__(self, dimension, budget):
        self.d = int(dimension)
        self.budget = int(budget)
        self.used = 0

    def left(self):
        return self.budget - self.used

    def query(self, points):
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if pts.shape[1] != self.d:
            raise ValueError('bad dimension')
        pts = np.clip(pts, 0.0, 1.0)
        n = len(pts)
        if n == 0:
            return np.zeros(0)
        if n > self.left():
            pts = pts[:self.left()]
            n = len(pts)
        out = np.empty(n)
        for s in range(0, n, self.MAX_BATCH):
            chunk = pts[s:s + self.MAX_BATCH]
            sys.stdout.write(json.dumps({"type": "query", "points": chunk.tolist()}) + "\n")
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                raise RuntimeError('no reply')
            vals = json.loads(line)["values"]
            out[s:s + len(chunk)] = np.asarray(vals, dtype=float)
            self.used += len(chunk)
        return out


def main():
    line = sys.stdin.readline()
    if not line:
        return
    init = json.loads(line)
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init.get("seed", 0))
    orc = Oracle(d, budget)
    from solver import solve
    try:
        est = solve(d, budget, seed, orc.query, deadline=T_START + 24.0)
    except Exception as exc:  # pragma: no cover - safety net: never fail the protocol
        sys.stderr.write(f'solver failed: {type(exc).__name__}: {exc}\n')
        est = float('nan')
    if not np.isfinite(est):
        est = 0.0
    sys.stdout.write(json.dumps({"type": "result", "estimate": float(est)}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
