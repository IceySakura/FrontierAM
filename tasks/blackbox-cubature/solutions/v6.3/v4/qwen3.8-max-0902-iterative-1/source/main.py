"""Entry point: read the init message, run the cubature solver, emit the result."""
import json
import math
import sys


def read_init():
    line = sys.stdin.buffer.readline()
    if not line:
        raise RuntimeError('no init message')
    return json.loads(line)


def main():
    init = read_init()
    d = int(init['dimension'])
    budget = int(init['budget'])
    seed = int(init.get('seed', 0) or 0)

    import numpy as np

    import proto
    import solver

    bounds = init.get('bounds')
    lo = np.zeros(d)
    hi = np.ones(d)
    if bounds is not None:
        try:
            b = np.asarray(bounds, dtype=float)
            if b.shape == (d, 2):
                lo, hi = b[:, 0].copy(), b[:, 1].copy()
        except Exception:
            pass

    ch = proto.Channel(budget)
    est = None
    try:
        est = solver.solve(ch, d, budget, seed, lo, hi)
    except Exception:
        est = None
    if est is None or not np.isfinite(est):
        est = solver.BEST if np.isfinite(solver.BEST) else None
    if est is None:
        try:
            left = ch.left
            if left > 0:
                u = np.random.default_rng(seed).random((min(left, 512), d))
                est = float(np.mean(ch.query(lo + u * (hi - lo)))) * float(np.prod(hi - lo))
            else:
                est = 0.0
        except Exception:
            est = 0.0
    if not math.isfinite(est):
        est = 0.0
    ch.result(est)


if __name__ == '__main__':
    main()
