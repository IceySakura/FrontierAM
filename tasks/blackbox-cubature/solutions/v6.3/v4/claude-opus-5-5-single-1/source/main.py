"""JSON Lines driver: black-box cubature on [0,1]^d within a fixed evaluation budget."""
import json
import math
import sys

import numpy as np


class Budget(Exception):
    pass


class Evaluator:
    def __init__(self, d, budget, lo, hi):
        self.d, self.budget, self.used = d, budget, 0
        self.lo, self.hi = lo, hi
        self.X, self.Y = [], []

    def left(self):
        return self.budget - self.used

    def __call__(self, pts):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        if pts.shape[0] > self.left():
            raise Budget()
        pts = np.clip(np.nan_to_num(pts, nan=0.5), 0.0, 1.0)
        out = []
        for s in range(0, pts.shape[0], 512):
            chunk = pts[s:s + 512]
            phys = self.lo + chunk * (self.hi - self.lo)
            phys = np.minimum(np.maximum(phys, self.lo), self.hi)
            sys.stdout.write(json.dumps({"type": "query", "points": phys.tolist()}) + "\n")
            sys.stdout.flush()
            line = sys.stdin.readline()
            while line and not line.strip():
                line = sys.stdin.readline()
            msg = json.loads(line)
            v = np.asarray(msg["values"], dtype=float).ravel()
            if v.shape[0] != chunk.shape[0]:
                v = np.resize(v, chunk.shape[0]) if v.size else np.zeros(chunk.shape[0])
            self.used += chunk.shape[0]
            out.append(v)
        y = np.concatenate(out)
        self.X.append(pts)
        self.Y.append(y)
        return y


def main():
    line = sys.stdin.readline()
    while line and not line.strip():
        line = sys.stdin.readline()
    init = json.loads(line)
    d = int(init["dimension"])
    budget = int(init.get("budget", 2048))
    seed = int(init.get("seed", 0)) % (2 ** 32)
    bounds = np.asarray(init.get("bounds", [[0, 1]] * d), dtype=float).reshape(d, 2)
    lo, hi = bounds[:, 0], bounds[:, 1]
    vol = float(np.prod(hi - lo))
    ev = Evaluator(d, budget, lo, hi)
    est = None
    try:
        from method import integrate
        est = integrate(ev, d, budget, seed)
    except Exception as exc:  # fall back to whatever has been evaluated
        sys.stderr.write(f"method failed: {type(exc).__name__}: {exc}\n")
        est = None
    if est is None or not math.isfinite(est):
        ys = np.concatenate(ev.Y) if ev.Y else np.zeros(0)
        ys = ys[np.isfinite(ys)]
        if ys.size == 0 and ev.left() > 0:
            try:
                n = min(ev.left(), 256)
                ys = ev(np.random.default_rng(seed).random((n, d)))
                ys = ys[np.isfinite(ys)]
            except Exception:
                ys = np.zeros(0)
        est = float(np.mean(ys)) if ys.size else 0.0
        if not math.isfinite(est):
            est = 0.0
    est *= vol
    if not math.isfinite(est):
        est = 0.0
    sys.stdout.write(json.dumps({"type": "result", "estimate": float(est)}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
