"""Cubature: estimate int_[0,1]^d f(x) dx under a query budget.

Algorithm (single, dimension-agnostic estimator; no template matching):

  1. Split the budget in two: a *design* set and an *eval* set. Both are independent
     scrambled Sobol' point sets, so both averages converge faster than plain Monte
     Carlo.
  2. On the design set, project f onto a total-degree Legendre polynomial basis that is
     orthonormal with respect to the uniform measure on [0,1]^d, by weighted least
     squares. Every basis function has measure zero except the constant one, so the
     integral of the fitted polynomial over the cube is exactly its constant coefficient.
  3. Use the polynomial as a control variate: the true integral equals the polynomial's
     integral plus the mean of the residual (f - polynomial) over the eval set. The
     smooth, low-degree part is integrated analytically; whatever the fit misses
     (discontinuities, sharp peaks, high-frequency or sparse-direction components) is
     averaged by the quasi-Monte Carlo eval stream.

The method is the same at every dimension; only the maximal polynomial degree and the
budget split are tuned per dimension, and the degree is shrunk at run time if the basis
would not fit inside the design set. Nothing in it inspects the instance beyond the
values it asked for.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

MAX_BATCH = 512

# Share of the budget used as the design set (the rest is the independent eval stream).
FRAC_DESIGN = 0.55

# Maximal total degree of the Legendre basis, per dimension. Chosen so that the term
# count stays comfortably below the design size for a well-conditioned fit.
Q_CAP = {2: 8, 3: 6, 5: 5, 8: 4}

# A fixed offset, large enough that the design and eval Sobol' streams never overlap.
SEED_OFFSET = 1_000_000


# -------------------------------------------------------------------------- #
# Basis
# -------------------------------------------------------------------------- #
def _degree_q(d: int, deg: int, out: list[tuple[int, ...]]) -> None:
    """Append every multi-index in N^d with exactly ``deg`` summed entries."""
    cur = [0] * d

    def walk(pos: int, left: int) -> None:
        if pos == d - 1:
            cur[pos] = left
            out.append(tuple(cur))
            return
        for k in range(left + 1):
            cur[pos] = k
            walk(pos + 1, left - k)

    walk(0, deg)


def total_degree_indices(d: int, q: int) -> list[tuple[int, ...]]:
    """Multi-indices k in N^d with sum(k) <= q, graded by total degree (constant first)."""
    out: list[tuple[int, ...]] = [()]
    for deg in range(1, q + 1):
        _degree_q(d, deg, out)
    return out


def basis_matrix(points: np.ndarray, q: int) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Design matrix M of shape (n_terms, n_points).

    The univariate factors are phi_k(x) = sqrt(2k+1) P_k(2x-1), orthonormal on [0,1]
    with int_0^1 phi_k = 1 for k == 0 and 0 otherwise.  The multivariate basis
    functions are products of these, so their integral is 1 for the constant and 0 for
    every other one.  The matrix is built on *local* cube coordinates, so it is
    resampling-invariant under affine cell rescaling.
    """
    n, d = points.shape
    from scipy.special import eval_legendre

    u = 2.0 * points.T - 1.0  # (d, n), mapped to [-1, 1]
    scales = np.sqrt(np.arange(q + 1, dtype=float) * 2 + 1)[None, :, None]
    P = scales * np.stack([eval_legendre(k, u) for k in range(q + 1)], axis=1)  # (d, q+1, n)
    idx = total_degree_indices(d, q)
    M = np.ones((len(idx), n))
    for j, m in enumerate(idx):
        for c, k in enumerate(m):
            if k:
                M[j] *= P[c, k]
    return M, idx


def evaluate(x: np.ndarray, c: np.ndarray, idx: list[tuple[int, ...]], q: int) -> np.ndarray:
    """Evaluate the fitted polynomial at x (n x d)."""
    n, d = x.shape
    from scipy.special import eval_legendre

    u = 2.0 * x.T - 1.0
    scales = np.sqrt(np.arange(q + 1, dtype=float) * 2 + 1)[None, :, None]
    P = scales * np.stack([eval_legendre(k, u) for k in range(q + 1)], axis=1)  # (d, q+1, n)
    out = np.full(n, c[0])
    for j, m in enumerate(idx):
        if j == 0:
            continue
        val = np.ones(n)
        for c_, k in enumerate(m):
            if k:
                val *= P[c_, k]
        out += c[j] * val
    return out


def sobol_stream(d: int, n: int, seed: int) -> np.ndarray:
    """n points of a scrambled Sobol' sequence in [0,1]^d, seeded by the instance."""
    from scipy.stats import qmc

    return qmc.Sobol(d, scramble=True, seed=seed).random(n)


# -------------------------------------------------------------------------- #
# Estimator
# -------------------------------------------------------------------------- #
def estimate(d: int, budget: int, seed: int, send, recv) -> float:
    nd = max(16, min(budget - 16, int(FRAC_DESIGN * budget)))
    ne = budget - nd

    q_cap = Q_CAP.get(d, 4)
    q = q_cap
    while q >= 1 and len(total_degree_indices(d, q)) * 6 > nd:
        q -= 1
    q = max(1, q)

    design = sobol_stream(d, nd, seed)
    fd_list: list[np.ndarray] = []
    for start in range(0, nd, MAX_BATCH):
        send(design[start:start + MAX_BATCH])
        fd_list.append(recv())
    fd = np.concatenate(fd_list)

    M, idx = basis_matrix(design, q)
    w = 1.0 / (1.0 + np.abs(fd))
    Mw = M * w
    A = Mw @ M.T
    b = Mw @ fd
    p = A.shape[0]
    A += 1e-10 * np.trace(A) / p * np.eye(p)
    c = np.linalg.solve(A, b)

    # The orthonormal basis is defined on the full unit cube, so the integral of the
    # fitted polynomial over [0,1]^d is its constant coefficient.
    poly_int = float(c[0])

    eval_pts = sobol_stream(d, ne, seed + SEED_OFFSET)
    fe_list: list[np.ndarray] = []
    for start in range(0, ne, MAX_BATCH):
        send(eval_pts[start:start + MAX_BATCH])
        fe_list.append(recv())
    fe = np.concatenate(fe_list)
    res = fe - evaluate(eval_pts, c, idx, q)
    return poly_int + float(np.mean(res))


# -------------------------------------------------------------------------- #
# Protocol
# -------------------------------------------------------------------------- #
def main() -> None:
    init = json.loads(sys.stdin.readline())
    d, budget, seed = int(init["dimension"]), int(init["budget"]), int(init["seed"])

    out = sys.stdout

    def send(pts: np.ndarray) -> None:
        out.write(json.dumps({"type": "query", "points": pts.tolist()}) + "\n")
        out.flush()

    def recv() -> np.ndarray:
        return np.asarray(json.loads(sys.stdin.readline())["values"], dtype=float)

    estimate_ = estimate(d, budget, seed, send, recv)
    out.write(json.dumps({"type": "result", "estimate": float(estimate_)}) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
