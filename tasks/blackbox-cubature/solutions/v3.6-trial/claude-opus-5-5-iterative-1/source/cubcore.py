"""Core numerical tools: budgeted evaluator, Sobol' normal points, Gauss rules, batched line integration."""
from __future__ import annotations

import math
import sys

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

BOUND = 40.0
SQRT2PI = math.sqrt(2.0 * math.pi)


def log(*args):
    print(*args, file=sys.stderr, flush=True)


class BudgetError(RuntimeError):
    pass


class Evaluator:
    """Wraps a session (query(points) -> values) and enforces the point budget and the coordinate bound."""

    def __init__(self, query, d: int, budget: int):
        self.query, self.d, self.budget, self.used = query, d, budget, 0

    @property
    def left(self) -> int:
        return self.budget - self.used

    def __call__(self, P) -> np.ndarray:
        P = np.asarray(P, dtype=float).reshape(-1, self.d)
        if len(P) == 0:
            return np.zeros(0)
        if len(P) > self.left:
            raise BudgetError(f'budget exceeded: {len(P)} > {self.left}')
        P = np.clip(np.nan_to_num(P, nan=0.0, posinf=BOUND, neginf=-BOUND), -BOUND, BOUND)
        v = np.asarray(self.query(P), dtype=float).reshape(-1)
        self.used += len(P)
        if v.shape[0] != len(P):
            raise RuntimeError(f'oracle returned {v.shape[0]} values for {len(P)} points')
        if not np.all(np.isfinite(v)):
            log(f'warning: {np.sum(~np.isfinite(v))} non-finite values replaced by 0')
            v = np.where(np.isfinite(v), v, 0.0)
        return v


def sobol_uniform(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """n scrambled Sobol' points in [0,1)^dim (n a power of two for the net property)."""
    s = qmc.Sobol(dim, scramble=True, seed=rng)
    m = int(math.ceil(math.log2(max(n, 2))))
    U = s.random_base2(m)[:n]
    return U


def sobol_normal(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    U = sobol_uniform(n, dim, rng)
    U = np.clip(U, 1e-15, 1 - 1e-15)
    return ndtri(U)


def phi(t):
    return np.exp(-0.5 * t * t) / SQRT2PI


_GL = {}


def gauss_legendre(n: int):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


_GH = {}


def gauss_hermite_prob(n: int):
    """Nodes/weights for integral g(t) phi(t) dt (probabilists' Hermite, weights sum to 1)."""
    if n not in _GH:
        x, w = np.polynomial.hermite_e.hermegauss(n)
        _GH[n] = (x, w / math.sqrt(2 * math.pi))
    return _GH[n]


def orth_complement(u: np.ndarray) -> np.ndarray:
    """d x (d-1) orthonormal basis of the orthogonal complement of the unit vector u."""
    d = len(u)
    M = np.eye(d)
    k = int(np.argmax(np.abs(u)))
    M[:, [0, k]] = M[:, [k, 0]]
    M[:, 0] = u
    q, _ = np.linalg.qr(M)
    B = q[:, 1:]
    B = B - np.outer(u, u @ B)
    q2, _ = np.linalg.qr(B)
    return q2


def gl_interval_integral(ev, Y, u, A, Bv, ngl):
    """For each line i and interval [A[i], Bv[i]] (A < B), Gauss-Legendre (ngl nodes) of g(t) phi(t)."""
    x, w = gauss_legendre(ngl)
    half = 0.5 * (Bv - A)
    mid = 0.5 * (Bv + A)
    T = mid[:, None] + half[:, None] * x[None, :]
    P = Y[:, None, :] + T[:, :, None] * u[None, None, :]
    V = ev(P.reshape(-1, Y.shape[1])).reshape(T.shape)
    return half * np.sum(w[None, :] * V * phi(T), axis=1), T, V


def truncated_gauss_rules(a, b, n, m=160):
    """Vectorised Gauss rules for the weight phi(t) on [a_i, b_i] (b may be +inf, a may be -inf).
    Discretised Stieltjes procedure on an m-point Gauss-Legendre discretisation of the measure (on the finite part
    of the interval, clipped to |t| <= 12), then Golub-Welsch. Returns nodes (k x n), weights (k x n) whose sum is
    Phi(b) - Phi(a) (to the precision of the discretisation)."""
    a = np.maximum(np.asarray(a, float), -12.0)
    b = np.minimum(np.asarray(b, float), 12.0)
    k = len(a)
    x, w = gauss_legendre(m)
    # discretise in the variable s = Phi(t) would be smoother for wide intervals; use t but with a split at the
    # truncated-normal bulk: map [a,b] linearly
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    T = mid[:, None] + half[:, None] * x[None, :]
    W = half[:, None] * w[None, :] * phi(T)
    # Stieltjes
    alpha = np.zeros((k, n))
    beta = np.zeros((k, n))
    p_prev = np.zeros_like(T)
    p = np.ones_like(T)
    norm_prev = np.ones(k)
    norm = np.sum(W, axis=1)
    norm_safe = np.where(norm > 0, norm, 1.0)
    for j in range(n):
        alpha[:, j] = np.sum(W * T * p * p, axis=1) / np.maximum(np.sum(W * p * p, axis=1), 1e-300)
        if j > 0:
            beta[:, j] = np.sum(W * p * p, axis=1) / np.maximum(norm_prev, 1e-300)
        p_next = (T - alpha[:, j][:, None]) * p - (beta[:, j][:, None] * p_prev if j > 0 else 0.0)
        norm_prev = np.sum(W * p * p, axis=1)
        p_prev, p = p, p_next
    J = np.zeros((k, n, n))
    idx = np.arange(n)
    J[:, idx, idx] = alpha
    off = np.sqrt(np.maximum(beta[:, 1:], 0.0))
    J[:, idx[:-1], idx[1:]] = off
    J[:, idx[1:], idx[:-1]] = off
    evals, evecs = np.linalg.eigh(J)
    nodes = evals
    weights = norm_safe[:, None] * evecs[:, 0, :] ** 2
    weights[norm <= 0] = 0.0
    return nodes, weights
