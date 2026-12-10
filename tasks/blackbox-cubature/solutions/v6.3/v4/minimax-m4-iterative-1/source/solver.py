"""Cubature algorithms: low-rank cross / graded tensor rules (d=2) and kernel quadrature (d>=3)."""
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve


# ---------------------------------------------------------------- utilities
def gl_rule(n):
    x, w = leggauss(n)
    return (x + 1.0) / 2.0, w / 2.0


def composite_gl(panels, n, edges=None):
    """Composite Gauss-Legendre on [0,1]; `edges` are the panel boundaries (len panels+1)."""
    x, w = gl_rule(n)
    if edges is None:
        edges = np.linspace(0.0, 1.0, panels + 1)
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        xs.append(a + (b - a) * x)
        ws.append((b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


# ---------------------------------------------------------------- d = 2
def solve2(query, budget, seed, deadline=None):
    rng = np.random.default_rng(seed)
    # --- pilot: tensor GL grid to test the separability (matrix rank) of f
    if budget < 64:
        x, w = gl_rule(max(2, int(budget)))
        X, Y = np.meshgrid(x, x, indexing='ij')
        val = query(np.stack([X.ravel(), Y.ravel()], 1))
        return float(np.dot(np.outer(w, w).ravel(), val))
    np_ = 14 if budget >= 400 else 6
    px, pw = gl_rule(np_)
    X, Y = np.meshgrid(px, px, indexing='ij')
    P = np.stack([X.ravel(), Y.ravel()], 1)
    V = query(P).reshape(np_, np_)
    left = budget - len(P)
    s = np.linalg.svd(V, compute_uv=False)
    tol = 1e-11 * max(s[0], 1e-300)
    rank = int(np.sum(s > tol))
    if rank <= 4 and rank >= 1 and left > 200:
        return cross2(query, V, px, rank, left, rng)
    return graded2(query, V, px, pw, left, rng)


def cross2(query, V, px, rank, left, rng):
    """f(x,y) = sum_k a_k(x) b_k(y): integrate via R rows + R columns on a fine 1D grid."""
    np_ = len(px)
    # maxvol-style selection of pivot rows/columns from the pilot matrix
    rows = _maxvol_rows(V.T, rank)        # columns of V  -> y pivots
    cols = _maxvol_rows(V, rank)          # rows of V     -> x pivots
    n_line = left // (2 * rank)
    if n_line < 8:
        return graded2(query, V, px, pw, left, rng)
    panels = max(1, n_line // 5)
    npt = 5
    n_line = panels * npt
    x, w = composite_gl(panels, npt)
    P = V[np.ix_(cols, rows)]                      # R x R pivot matrix  (rows of V <-> x)
    A = np.zeros((rank, n_line))                   # A[r, i] = f(x_i, y_rows[r])
    for r in range(rank):
        A[r] = query(np.stack([x, np.full(n_line, px[rows[r]])], 1))
    B = np.zeros((n_line, rank))                   # B[j, s] = f(x_cols[s], y_j)
    for c in range(rank):
        B[:, c] = query(np.stack([np.full(n_line, px[cols[c]]), x], 1))
    ra = A @ w
    cb = B.T @ w
    try:
        est = float(ra @ np.linalg.solve(P, cb))
    except np.linalg.LinAlgError:
        est = float(ra @ np.linalg.lstsq(P, cb, rcond=None)[0])
    return est


def _maxvol_rows(M, r):
    """Greedy (pivoted QR) selection of r rows of M that are well conditioned."""
    n = M.shape[0]
    if r >= n:
        return np.arange(n)
    Q = M.copy()
    idx = []
    for _ in range(r):
        norms = np.sum(Q * Q, axis=1)
        norms[idx] = -1.0
        i = int(np.argmax(norms))
        idx.append(i)
        v = Q[i] / max(np.linalg.norm(Q[i]), 1e-300)
        Q = Q - np.outer(Q @ v, v)
    return np.array(idx)


def graded2(query, V, px, pw, left, rng):
    """Composite tensor Gauss-Legendre: 2 panels x 21 nodes per axis (robust to kinks)."""
    npt = 21
    x, w = composite_gl(2, npt)
    while len(x) ** 2 > left and npt > 4:
        npt -= 1
        x, w = composite_gl(2, npt)
    X, Y = np.meshgrid(x, x, indexing='ij')
    val = query(np.stack([X.ravel(), Y.ravel()], 1))
    return float(np.dot(np.outer(w, w).ravel(), val))


# ---------------------------------------------------------------- d >= 3
def poly_basis(X, deg=2):
    """Monomials of degree <= deg and their integrals over the unit cube."""
    n, d = X.shape
    cols = [np.ones(n)]
    ints = [1.0]
    if deg >= 1:
        for i in range(d):
            cols.append(X[:, i]); ints.append(0.5)
    if deg >= 2:
        for i in range(d):
            for j in range(i, d):
                cols.append(X[:, i] * X[:, j]); ints.append(1.0 / 3.0 if i == j else 0.25)
    return np.array(cols).T, np.array(ints)


def kern1d(a, b, ell, kind):
    r = np.abs(a[:, None] - b[None, :]) / ell
    if kind == 'gauss':
        return np.exp(-0.5 * r * r)
    return (1 + np.sqrt(5) * r + 5.0 / 3.0 * r * r) * np.exp(-np.sqrt(5) * r)


def kern1d_mu(a, ell, kind):
    g = (np.arange(128) + 0.5) / 128.0
    return kern1d(a, g, ell, kind).mean(1)


def solve_bq(query, d, budget, seed, deadline=None):
    import warnings
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = qmc.Sobol(d, scramble=True, seed=seed).random(budget)
    y = query(X)
    n = len(y)
    mu = float(np.mean(y))
    yc = y - mu
    # --- hyper-parameters on a subsample (leave-one-out score)
    ns = min(n, 448)
    sub = np.arange(0, n, max(1, n // ns))[:ns]
    Xs = X[sub]; ys = yc[sub]
    ells = (0.08, 0.15, 0.3, 0.6, 1.2)
    sigs = (0.5, 3.0, 20.0)
    noises = (1e-9, 1e-3)
    kinds = ('m52', 'gauss')
    vs = float(np.var(ys))
    Phi_s, _ = poly_basis(Xs, 2)
    PP_s = Phi_s @ Phi_s.T
    ones = np.ones((ns, ns))
    eye = np.eye(ns)
    best = None
    for kind in kinds:
        for ell in ells:
            if deadline is not None and time.time() > deadline - 8.0:
                break
            base = [kern1d(Xs[:, j], Xs[:, j], ell, kind) for j in range(d)]
            for sig in sigs:
                Ks = ones.copy()
                for j in range(d):
                    Ks *= (1.0 + sig * base[j])
                Ks += 1.0 + vs * PP_s
                for noise in noises:
                    K2 = Ks.copy()
                    K2[np.diag_indices(ns)] += noise
                    try:
                        c = cho_factor(K2)
                    except Exception:
                        continue
                    Ki = cho_solve(c, eye)
                    loo = (Ki @ ys) / np.diag(Ki)
                    cv = float(np.mean(loo * loo))
                    if best is None or cv < best[0]:
                        best = (cv, kind, ell, sig, noise)
    if best is None:
        best = (0.0, 'm52', 0.3, 3.0, 1e-9)
    _, kind, ell, sig, noise = best
    K = np.ones((n, n)); km = np.ones(n)
    for j in range(d):
        K *= (1.0 + sig * kern1d(X[:, j], X[:, j], ell, kind))
        km *= (1.0 + sig * kern1d_mu(X[:, j], ell, kind))
    K += 1.0; km += 1.0
    # vague quadratic trend (Bayesian polynomial mean)
    Phi, ints = poly_basis(X, 2)
    v = float(np.var(yc))
    K += v * (Phi @ Phi.T)
    km += v * (Phi @ ints)
    K[np.diag_indices(n)] += noise
    c = cho_factor(K)
    w = cho_solve(c, km)
    return mu + float(w @ yc)


# ---------------------------------------------------------------- d = 1
def solve1(query, budget, seed, deadline=None):
    n = max(1, int(budget))
    x, w = gl_rule(min(n, 64))
    return float(np.dot(w, query(x[:, None])))


# ---------------------------------------------------------------- entry
def solve(d, budget, seed, query, deadline=None):
    seen = []

    def q(points):
        vals = query(points)
        seen.extend(np.asarray(vals, dtype=float).ravel().tolist())
        return vals

    try:
        if d <= 1:
            est = solve1(q, budget, seed, deadline)
        elif d == 2:
            est = solve2(q, budget, seed, deadline)
        else:
            est = solve_bq(q, d, budget, seed, deadline)
    except Exception:
        est = float('nan')
    if not np.isfinite(est):
        est = float(np.mean(seen)) if seen else 0.0
    return float(est)
