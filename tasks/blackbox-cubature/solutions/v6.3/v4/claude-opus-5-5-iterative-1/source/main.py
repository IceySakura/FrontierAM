"""Black-box cubature on [0,1]^d through the JSON Lines query protocol.

Strategy (see solver.py): probe lines along the axes locate kinks / jumps; axis-aligned ones and oblique ridge
hyperplanes (and their parallel families) become features.  d = 2: composite tensor Gauss-Legendre split at the
axis-aligned breaks plus an exact correction for oblique ridge features.  d >= 3: Bayesian quadrature with a
product-ANOVA Matern kernel carrying the axis features and a GLS mean carrying the oblique features."""
import json
import math
import os
import signal
import sys
import time

T0 = time.monotonic()
HARD_LIMIT = 26.5  # seconds after start: emit the best estimate available and exit

import warnings
warnings.simplefilter("ignore")
import numpy as np

STATE = {'best': None, 'in_io': False, 'pending': False, 'done': False}


def emit(est):
    if STATE['done']:
        return
    STATE['done'] = True
    if est is None or not math.isfinite(est):
        est = 0.0
    sys.stdout.write(json.dumps({"type": "result", "estimate": float(est)}) + "\n")
    sys.stdout.flush()


def fallback_estimate(oracle):
    if STATE['best'] is not None and math.isfinite(STATE['best']):
        return STATE['best']
    ys = np.concatenate(oracle.Y) if oracle.Y else np.zeros(0)
    ys = ys[np.isfinite(ys)]
    return float(np.mean(ys)) if len(ys) else 0.0


ORACLE = None


def on_alarm(signum, frame):
    if STATE['in_io']:
        STATE['pending'] = True
        return
    emit(fallback_estimate(ORACLE))
    os._exit(0)


class Oracle:
    def __init__(self, d, budget, fin, fout):
        self.d, self.budget, self.used = d, budget, 0
        self.fin, self.fout = fin, fout
        self.X, self.Y = [], []

    def left(self):
        return self.budget - self.used

    def __call__(self, pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, self.d)
        pts = np.where(np.isfinite(pts), pts, 0.5)
        pts = np.clip(pts, 0.0, 1.0)
        n = min(len(pts), self.left())
        pts = pts[:n]
        out = np.empty(n)
        for s in range(0, n, 512):
            chunk = pts[s:s + 512]
            STATE['in_io'] = True
            self.fout.write(json.dumps({"type": "query", "points": chunk.tolist()}) + "\n")
            self.fout.flush()
            line = self.fin.readline()
            while line and not line.strip():
                line = self.fin.readline()
            STATE['in_io'] = False
            if not line:
                raise EOFError('evaluator closed stdin')
            msg = json.loads(line)
            vals = np.asarray(msg["values"], dtype=float).reshape(-1)[:len(chunk)]
            if len(vals) < len(chunk):
                vals = np.concatenate([vals, np.full(len(chunk) - len(vals), np.nan)])
            out[s:s + len(chunk)] = vals
            self.used += len(chunk)
            if STATE['pending']:
                self.X.append(pts[:s + len(chunk)])
                self.Y.append(out[:s + len(chunk)])
                emit(fallback_estimate(self))
                os._exit(0)
        bad = ~np.isfinite(out)
        if bad.any():  # never let a non-finite value poison the estimate
            good = out[~bad]
            out[bad] = float(np.mean(good)) if len(good) else 0.0
        self.X.append(pts)
        self.Y.append(out)
        return out


def main():
    global ORACLE
    fin, fout = sys.stdin, sys.stdout
    line = fin.readline()
    while line and not line.strip():
        line = fin.readline()
    init = json.loads(line)
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init.get("seed", 0)) % (2 ** 32)
    oracle = Oracle(d, budget, fin, fout)
    ORACLE = oracle
    try:
        signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(1.0, HARD_LIMIT - (time.monotonic() - T0)))
    except Exception:
        pass
    est = None
    try:
        import solver
        est = solver.solve(oracle, d, budget, seed, T0, STATE)
    except Exception as exc:
        sys.stderr.write(f"solver error: {exc!r}\n")
        try:  # spend what is left on a plain QMC average
            if oracle.left() > 0 and STATE['best'] is None:
                from scipy.stats import qmc
                pts = qmc.Sobol(d, scramble=True, seed=seed).random(oracle.left())
                est = float(np.mean(oracle(pts)))
        except Exception as exc2:
            sys.stderr.write(f"fallback error: {exc2!r}\n")
    if est is None or not math.isfinite(est):
        est = fallback_estimate(oracle)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0)
    except Exception:
        pass
    emit(est)


if __name__ == "__main__":
    main()
