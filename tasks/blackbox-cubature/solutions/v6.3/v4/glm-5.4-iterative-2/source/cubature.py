"""Hybrid cubature, v3.

d = 2   : composite Gauss-Legendre, 2x2 panels x 22 nodes (1936 points).
d >= 3  : Bayesian cubature with a product Matern-2.5 kernel on a single 2048-point
          scrambled Sobol set.  Hyperparameters (rho, lam) selected by agreement
          between two disjoint balanced prefixes, then the estimate is the median
          of the top candidates plus the plain Sobol mean (robust aggregation).
"""
import json
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import qmc
from scipy.linalg import cho_factor, cho_solve

_XG, _WG = leggauss(48)
XG = 0.5 * (_XG + 1)
WG = 0.5 * _WG


def k1(t):
    r = np.sqrt(5.0) * np.abs(t)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


class Kernel:
    """Product Matern-2.5 kernel with ARD lengthscales 1/rho_j, for a fixed point set."""

    def __init__(self, X):
        self.X = np.ascontiguousarray(X, dtype=float)
        self.n, self.d = self.X.shape
        self.D = [np.abs(self.X[:, j][:, None] - self.X[:, j][None, :])
                  for j in range(self.d)]
        self._prep = {}

    def prep(self, rho):
        key = tuple(np.round(np.asarray(rho, float), 12))
        if key not in self._prep:
            K = np.ones((self.n, self.n))
            z = np.ones(self.n)
            for j in range(self.d):
                K *= k1(self.D[j] * rho[j])
                z *= k1(XG[None, :] * rho[j] - (self.X[:, j] * rho[j])[:, None]) @ WG
            self._prep[key] = (K, z - K.mean(axis=1))
        return self._prep[key]


def bc_integrals(fac, y, pairs):
    """Control-variate Bayesian-cubature integrals: mean(y) + (z-Kbar) . (K+lam I)^-1 yc."""
    n = len(y)
    ym = float(np.mean(y))
    yc = y - ym
    out = np.empty(len(pairs))
    for i, (rho, lam) in enumerate(pairs):
        K, zc = fac.prep(rho)
        A = K + lam * np.eye(n)
        try:
            c, low = cho_factor(A, lower=True, check_finite=False)
            alpha = cho_solve((c, low), yc, check_finite=False)
        except Exception:
            alpha = np.linalg.lstsq(A, yc, rcond=None)[0]
        out[i] = ym + zc @ alpha
    return out


def comp_gl(d, npan, m):
    x, w = leggauss(m)
    x = 0.5 * (x + 1)
    w = 0.5 * w
    edges = np.linspace(0.0, 1.0, npan + 1)
    h = edges[1] - edges[0]
    nodes = np.concatenate([edges[a] + h * x for a in range(npan)])
    ws = np.concatenate([w * h for _ in range(npan)])
    grids = np.meshgrid(*([nodes] * d), indexing='ij')
    P = np.stack(grids, -1).reshape(-1, d)
    W = ws
    for _ in range(d - 1):
        W = np.outer(W, ws).ravel()
    return P, W


def cubature_dN(X, y, d):
    rhos = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    lams = (1e-8, 1e-5, 1e-2)
    nsub = min(512, len(y) // 4)
    i1, i2 = slice(0, nsub), slice(nsub, 2 * nsub)
    pairs = [(np.full(d, float(r)), lam) for r in rhos for lam in lams]
    A = bc_integrals(Kernel(X[i1]), y[i1], pairs)
    B = bc_integrals(Kernel(X[i2]), y[i2], pairs)
    idx = np.argsort(np.abs(A - B))[:3]
    fac = Kernel(X)
    vals = [bc_integrals(fac, y, [pairs[i]])[0] for i in idx]
    vals.append(float(np.mean(y)))
    vals = np.array(vals)
    med = np.median(vals)
    keep = np.abs(vals - med) <= 3.0 * np.median(np.abs(vals - med)) + 1e-30
    return float(vals[keep].mean())


def main():
    init = json.loads(sys.stdin.readline())
    d = int(init['dimension'])
    budget = int(init['budget'])
    seed = int(init['seed'])
    used = [0]
    out = sys.stdout
    y_holder = [None]

    def query(P):
        P = np.asarray(P, dtype=float)
        vals = []
        for s in range(0, len(P), 512):
            chunk = P[s:s + 512]
            room = budget - used[0]
            if len(chunk) > room:
                chunk = chunk[:room]
            if len(chunk) == 0:
                break
            out.write(json.dumps({'type': 'query', 'points': chunk.tolist()}) + '\n')
            out.flush()
            reply = json.loads(sys.stdin.readline())
            vals.extend(reply['values'])
            used[0] += len(chunk)
        return np.asarray(vals, dtype=float)

    est = 0.0
    if d == 2:
        P, W = comp_gl(2, 2, 22)
        v = query(P)
        est = float(np.dot(v, W[:len(v)]))
    else:
        n = min(budget, 2048)
        while n > 0 and (n & (n - 1)) != 0:      # largest power of two <= n
            n &= n - 1
        X = qmc.Sobol(d, scramble=True, seed=seed).random(n)
        y = query(X)
        y_holder[0] = y
        try:
            est = cubature_dN(X, y, d)
        except Exception:
            est = float(np.mean(y)) if len(y) else 0.0
    if not np.isfinite(est):
        est = float(np.mean(y_holder[0])) if y_holder[0] is not None and len(y_holder[0]) else 0.0
    if not np.isfinite(est):
        est = 0.0
    out.write(json.dumps({'type': 'result', 'estimate': float(est)}) + '\n')
    out.flush()


if __name__ == '__main__':
    main()
