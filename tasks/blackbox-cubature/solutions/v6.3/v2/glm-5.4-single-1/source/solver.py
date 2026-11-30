#!/usr/bin/env python3
"""Black-box cubature on [0,1]^d under a hard function-evaluation budget.

Strategy
--------
1. A scrambled-Sobol pilot gives a robust QMC estimate and locates the
   region where the integrand is largest.
2. A degree<=3 polynomial least-squares model is accepted only when it fits
   the pilot essentially exactly (this nails polynomial integrands).
3. A coordinate-profiling pass measures the integrand along coordinate lines
   through the pilot optimum.  For any product separable integrand the
   identity  I = prod_j integral(v_j) / f(x0)^(d-1)  is exact, where v_j is
   the line profile.  This resolves narrow axis-aligned peaks that QMC
   misses entirely.
4. The remaining budget samples from the fitted product proposal.  The
   ratios f/p validate the model (small spread => trustworthy) and provide a
   correction factor.  Otherwise the QMC estimate is used.
Everything is computed from oracle values only; no case knowledge is used.
"""
import json
import math
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import qmc


# ---------------------------------------------------------------- oracle I/O
class Oracle:
    def __init__(self, budget, chunk=512):
        self.budget = int(budget)
        self.used = 0
        self.chunk = chunk
        self.all_vals = []

    def remaining(self):
        return self.budget - self.used

    def __call__(self, pts):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim != 2:
            pts = pts.reshape(-1, 1)
        n = len(pts)
        if n == 0:
            return np.zeros(0)
        if self.used + n > self.budget:
            raise RuntimeError("budget exceeded")
        out = np.empty(n)
        pos = 0
        while pos < n:
            k = min(self.chunk, n - pos)
            msg = {"type": "query", "points": pts[pos:pos + k].tolist()}
            sys.stdout.write(json.dumps(msg) + "\n")
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                raise RuntimeError("oracle closed")
            ans = json.loads(line)
            vals = np.asarray(ans.get("values", []), dtype=float)
            if vals.size != k or not np.all(np.isfinite(vals)):
                raise RuntimeError("bad oracle reply")
            out[pos:pos + k] = vals
            pos += k
            self.used += k
            self.all_vals.append(vals.copy())
        return out


# ------------------------------------------------------------------- quadrature
_GL = {}


def gl(n):
    if n not in _GL:
        _GL[n] = leggauss(n)
    return _GL[n]


def line_nodes(x0j, w, n_fine, n_side):
    """Nodes/weights for integral over [0,1]: fine GL block around x0j."""
    a = max(0.0, x0j - w)
    b = min(1.0, x0j + w)
    nodes = []
    weights = []
    for lo, hi, n in ((0.0, a, n_side), (a, b, n_fine), (b, 1.0, n_side)):
        if hi - lo > 1e-12:
            z, wg = gl(n)
            nodes.append(0.5 * (hi - lo) * z + 0.5 * (lo + hi))
            weights.append(0.5 * (hi - lo) * wg)
    nodes = np.concatenate(nodes)
    weights = np.concatenate(weights)
    order = np.argsort(nodes)
    return nodes[order], weights[order]


def coord_search(oracle, x0, m=16, sweeps=2):
    d = len(x0)
    x0 = np.asarray(x0, dtype=float).copy()
    for _ in range(sweeps):
        for j in range(d):
            g = (np.arange(m) + 0.5) / m
            P = np.tile(x0, (m, 1))
            P[:, j] = g
            v = oracle(P)
            x0 = P[int(np.argmax(v))].copy()
    return x0


def profile(oracle, x0, w=0.22, n_fine=20, n_side=12):
    d = len(x0)
    shapes = []
    integ = []
    for j in range(d):
        t, wg = line_nodes(x0[j], w, n_fine, n_side)
        P = np.tile(x0, (len(t), 1))
        P[:, j] = t
        v = oracle(P)
        shapes.append((t, v))
        integ.append(float(np.dot(wg, v)))
    fx0 = float(oracle(x0[None, :])[0])
    if fx0 == 0.0 or not math.isfinite(fx0):
        return None, fx0, shapes, integ
    I = float(np.prod(integ)) / (fx0 ** (d - 1))
    return I, fx0, shapes, integ


def sample_shapes(shapes, n, rng):
    d = len(shapes)
    X = np.empty((n, d))
    for j, (t, h) in enumerate(shapes):
        hh = np.maximum(h, 0.0)
        c = np.concatenate([[0.0], np.cumsum((hh[1:] + hh[:-1]) * 0.5 * np.diff(t))])
        if not np.isfinite(c[-1]) or c[-1] <= 0:
            X[:, j] = rng.random(n)
            continue
        c = c / c[-1]
        X[:, j] = np.interp(rng.random(n), c, t)
    return X


# ------------------------------------------------------------------ polynomial
def poly_fit(X, y, deg):
    """Least squares fit with a tensor Legendre basis; returns (integral, relres)."""
    n, d = X.shape
    Z = 2.0 * X - 1.0
    V = [leggauss_vander(Z[:, j], deg) for j in range(d)]
    idx = []

    def rec(j, rem, cur):
        if j == d:
            idx.append(tuple(cur))
            return
        for a in range(rem + 1):
            rec(j + 1, rem - a, cur + [a])

    rec(0, deg, [])
    p = len(idx)
    if p >= n // 2:
        return None
    F = np.ones((n, p))
    for k, ix in enumerate(idx):
        for j in range(d):
            if ix[j]:
                F[:, k] *= V[j][:, ix[j]]
    # orthogonal-ish scaling
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Fs = (F - mu) / sd
    Am = Fs.mean(0)
    ym = y.mean()
    Ac = Fs - Am
    yc = y - ym
    G = Ac.T @ Ac
    G.flat[:: p + 1] += 1e-9 * n + 1e-12
    try:
        c = np.linalg.solve(G, Ac.T @ yc)
    except np.linalg.LinAlgError:
        return None
    raw = np.zeros(p)
    raw[0] = 1.0
    int_Fs = (raw - mu) / sd
    integ = float(c @ int_Fs + ym)
    pred = Fs @ c + ym
    rel = float(np.sqrt(np.mean((y - pred) ** 2)) / max(np.sqrt(np.mean(y ** 2)), 1e-300))
    return integ, rel


def leggauss_vander(x, deg):
    v = np.polynomial.legendre.legvander(x, deg)
    return v


# ----------------------------------------------------------------------- solve
def solve(d, budget, seed, oracle, log=None):
    rng = np.random.default_rng(seed + 987654321)
    n1 = min(512, max(64, budget // 4))
    X1 = qmc.Sobol(d=d, scramble=True, seed=seed).random(n1)
    y1 = oracle(X1)
    qmc_est = float(np.mean(y1))

    # --- polynomial model (exact for polynomial integrands) ---
    try:
        best_poly = None
        for deg in (2, 3):
            out = poly_fit(X1, y1, deg)
            if out is None:
                continue
            integ, rel = out
            if best_poly is None or rel < best_poly[1]:
                best_poly = (integ, rel)
        if best_poly is not None and best_poly[1] < 1e-9:
            return best_poly[0]
    except Exception:
        pass

    # --- product / coordinate-profile model ---
    try:
        x0 = X1[int(np.argmax(np.abs(y1)))].copy()
        x0 = coord_search(oracle, x0, 16, 2)
        if d <= 3:
            w, n_fine, n_side = 0.22, 24, 16
        else:
            w, n_fine, n_side = 0.22, 16, 10
        I_prod, fx0, shapes, integ = profile(oracle, x0, w, n_fine, n_side)
    except Exception:
        return qmc_est

    used = oracle.used
    left = oracle.remaining()
    if I_prod is None or not math.isfinite(I_prod) or left < 64:
        return qmc_est

    # --- validation from the fitted product proposal ---
    try:
        if any(np.min(h) < 0 for _, h in shapes):
            return qmc_est
        M = max(32, int(left * 0.7))
        Xs = sample_shapes(shapes, M, rng)
        vs = oracle(Xs)
        p = np.full(M, fx0 ** (1 - d))
        for j in range(d):
            p *= np.interp(Xs[:, j], shapes[j][0], shapes[j][1])
        good = np.isfinite(p) & (np.abs(p) > 0) & np.isfinite(vs)
        if good.sum() < 16:
            return qmc_est
        r = vs[good] / p[good]
        r = r[np.isfinite(r)]
        if len(r) < 16:
            return qmc_est
        mean_r = float(np.mean(r))
        spread = float(np.std(r) / max(abs(mean_r), 1e-300))
        if not math.isfinite(spread) or not math.isfinite(mean_r):
            return qmc_est
        if spread < 0.20 and abs(mean_r - 1.0) < 0.20:
            if math.isfinite(I_prod):
                return float(I_prod)
    except Exception:
        pass

    # --- fallback: spend what is left on more Sobol points ---
    try:
        left = oracle.remaining()
        if left >= 32:
            n2 = min(left, 1024)
            X2 = qmc.Sobol(d=d, scramble=True, seed=seed + 777).random(n2)
            y2 = oracle(X2)
            return float((y1.sum() + y2.sum()) / (len(y1) + len(y2)))
    except Exception:
        pass
    return qmc_est


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init["dimension"])
    budget = int(init["budget"])
    seed = int(init.get("seed", 0))
    oracle = Oracle(budget)
    est = 0.0
    try:
        est = solve(d, budget, seed, oracle)
    except Exception:
        vals = [v for chunk in oracle.all_vals for v in np.asarray(chunk).ravel()]
        est = float(np.mean(vals)) if vals else 0.0
    if not math.isfinite(est):
        vals = [v for chunk in oracle.all_vals for v in np.asarray(chunk).ravel()]
        est = float(np.mean(vals)) if vals else 0.0
    sys.stdout.write(json.dumps({"type": "result", "estimate": float(est)}) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
