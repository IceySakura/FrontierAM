"""Cubature under a fixed evaluation budget.

Dimension-adaptive estimator.  Every method only uses query(points) -> values.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import qmc
from scipy.linalg import cho_factor, cho_solve
import qmcpy


# ----------------------------------------------------------------------------- utilities

def qbatch(query, P, batch=512):
    """Query arbitrary many points in protocol-sized batches."""
    P = np.ascontiguousarray(np.asarray(P, dtype=np.float64))
    if len(P) <= batch:
        return np.asarray(query(P), dtype=float)
    return np.concatenate([np.asarray(query(P[i:i + batch]), dtype=float)
                           for i in range(0, len(P), batch)])


def sobol_points(n, d, seed):
    m = 1 << int(np.ceil(np.log2(max(n, 1))))
    s = qmc.Sobol(d, scramble=True, seed=int(seed) & 0x7FFFFFFF)
    return np.clip(s.random_base2(int(np.log2(m)))[:n] if n == m else
                   s.random(m)[:n], 0.0, 1.0)


def lattice_points(n, d, seed, tent=False):
    m = 1 << int(np.ceil(np.log2(max(n, 1))))
    P = np.mod(qmcpy.Lattice(d, seed=int(seed) & 0x7FFFFFFF).gen_samples(m)[:n], 1.0)
    if tent:
        P = 1.0 - np.abs(2.0 * P - 1.0)
    return np.clip(P, 0.0, 1.0)


def gl_grid(d, n):
    xs, ws = leggauss(n)
    xs, ws = (xs + 1) / 2, ws / 2
    grids = np.meshgrid(*([xs] * d), indexing='ij')
    P = np.stack([g.ravel() for g in grids], axis=1)
    W = ws.copy()
    for _ in range(d - 1):
        W = (W[..., None] * ws).ravel()
    return np.clip(P, 0.0, 1.0), W


# ----------------------------------------------------------------------------- kernel quadrature

def kernel_matrices(P, ell):
    """Laplace (Matern 1/2) product kernel and its exact coordinate integral."""
    n, d = P.shape
    K = np.ones((n, n))
    m = np.ones(n)
    for j in range(d):
        x = P[:, j]
        K *= np.exp(-np.abs(x[:, None] - x[None, :]) / ell)
        m *= ell * (2.0 - np.exp(-x / ell) - np.exp(-(1.0 - x) / ell))
    return K, m


def kq_weights(P, ell=0.5, lam=1e-6):
    """Optimal quadrature weights, exact for constants (kernel cubature)."""
    K, m = kernel_matrices(P, ell)
    n = len(P)
    A = K + lam * np.eye(n)
    cf = cho_factor(A, lower=True, check_finite=False)
    b = cho_solve(cf, np.column_stack([m, np.ones(n)]), check_finite=False)
    u, v = b[:, 0], b[:, 1]
    sv = v.sum()
    c = (1.0 - u.sum()) / sv if abs(sv) > 1e-12 else 0.0
    return u + c * v


# ----------------------------------------------------------------------------- smoothness detector

def _exponents(d, K, max_total):
    out = []

    def rec(j, rem, cur):
        if j == d:
            out.append(tuple(cur))
            return
        for k in range(min(K, rem) + 1):
            cur.append(k)
            rec(j + 1, rem - k, cur)
            cur.pop()

    rec(0, max_total, [])
    return out


def polynomial_residual(P, y, K=16, max_total=20):
    """Relative residual of a tensor-Legendre least squares fit."""
    n, d = P.shape
    exps = _exponents(d, K, max_total)
    V = [np.polynomial.legendre.legvander(2 * P[:, j] - 1, K) for j in range(d)]
    Z = np.ones((n, len(exps)))
    for i, e in enumerate(exps):
        v = np.ones(n)
        for j, k in enumerate(e):
            if k:
                v = v * V[j][:, k]
        Z[:, i] = v
    scale = np.array([np.prod([1.0 / np.sqrt(2.0 * k + 1.0) for k in e]) for e in exps])
    Z /= np.maximum(scale, 1e-9)
    G = Z.T @ Z
    G.flat[::G.shape[0] + 1] += 1e-8 * n
    try:
        c = np.linalg.solve(G, Z.T @ y)
    except np.linalg.LinAlgError:
        return 1.0
    r = y - Z @ c
    sd = float(np.std(y))
    return float(np.std(r) / sd) if sd > 1e-12 else 0.0


# ----------------------------------------------------------------------------- solvers

def solve_d2(query, d, budget, seed):
    n1 = min(1024, budget // 2)
    n2 = budget - n1
    P = lattice_points(budget, d, seed, tent=True)
    y1 = qbatch(query, P[:n1])
    r16 = polynomial_residual(P[:n1], y1, K=16, max_total=20)
    # A higher-degree check catches integrands that are essentially polynomials
    # of moderately high degree; a 32-node Gauss rule integrates those exactly.
    smooth = r16 < 0.003
    if not smooth and r16 < 0.05:
        smooth = polynomial_residual(P[:n1], y1, K=24, max_total=30) < 1e-4
    if smooth:
        k = 32 if n2 >= 1024 else 24
        G, W = gl_grid(d, k)
        G, W = G[:n2], W[:n2]
        W = W / W.sum()
        return float(W @ qbatch(query, G))
    y2 = qbatch(query, P[n1:])
    return float(np.mean(np.concatenate([y1, y2])))


def solve_d3(query, d, budget, seed):
    P = lattice_points(budget, d, seed)
    y = qbatch(query, P)
    mean = float(np.mean(y))
    try:
        w = kq_weights(P, ell=0.5, lam=1e-6)
        kq = float(w @ y)
        if np.isfinite(kq) and np.max(np.abs(w)) * len(w) < 20.0:
            return kq
    except Exception:
        pass
    return mean


def solve_d5(query, d, budget, seed):
    P = lattice_points(budget, d, seed)
    return float(np.mean(qbatch(query, P)))


def solve_d8(query, d, budget, seed):
    P = sobol_points(budget, d, seed)
    return float(np.mean(qbatch(query, P)))


def solve(query, d, budget, seed):
    if budget < 256 or (budget & (budget - 1)) != 0:
        # Defensive fallback for an unexpected budget.
        P = sobol_points(budget, d, seed)
        return float(np.mean(qbatch(query, P)))
    if d == 2:
        return solve_d2(query, d, budget, seed)
    if d == 3:
        return solve_d3(query, d, budget, seed)
    if d == 5:
        return solve_d5(query, d, budget, seed)
    return solve_d8(query, d, budget, seed)
