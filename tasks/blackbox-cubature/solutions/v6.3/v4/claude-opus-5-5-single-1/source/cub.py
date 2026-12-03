"""Cubature methods on [0,1]^d driven by a black-box batch evaluator f(points)->values."""
import itertools
import math
import numpy as np


def gl_nodes(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def gl_tensor(f, ns):
    nodes = [gl_nodes(n) for n in ns]
    grids = np.meshgrid(*[x for x, _ in nodes], indexing='ij')
    wts = np.meshgrid(*[w for _, w in nodes], indexing='ij')
    pts = np.stack([g.ravel() for g in grids], axis=1)
    w = np.prod(np.stack([g.ravel() for g in wts], axis=1), axis=1)
    y = f(pts)
    return float(np.dot(w, y)), pts, y, w


def legendre_table(x, pmax):
    """Orthonormal shifted Legendre polynomials on [0,1]: returns (n, pmax+1)."""
    t = 2.0 * x - 1.0
    L = np.empty((x.shape[0], pmax + 1))
    L[:, 0] = 1.0
    if pmax >= 1:
        L[:, 1] = t
    for k in range(1, pmax):
        L[:, k + 1] = ((2 * k + 1) * t * L[:, k] - k * L[:, k - 1]) / (k + 1)
    L *= np.sqrt(2 * np.arange(pmax + 1) + 1.0)
    return L


def index_set(d, pk):
    """Multi-indices alpha with nnz(alpha)=k and |alpha|_1 <= pk[k] (pk[0] ignored; pk has length kmax+1)."""
    out = [np.zeros(d, dtype=int)]
    for k in range(1, len(pk)):
        p = pk[k]
        if p < k:
            continue
        # compositions of total s (k<=s<=p) into k positive parts
        comps = []
        for s in range(k, p + 1):
            for cuts in itertools.combinations(range(1, s), k - 1):
                parts = np.diff((0,) + cuts + (s,))
                comps.append(parts)
        if not comps:
            continue
        comps = np.array(comps)
        for supp in itertools.combinations(range(d), k):
            a = np.zeros((len(comps), d), dtype=int)
            a[:, list(supp)] = comps
            out.extend(a)
    return np.array(out)


def design(X, A, tables=None):
    pmax = int(A.max())
    if tables is None:
        tables = [legendre_table(X[:, j], pmax) for j in range(X.shape[1])]
    Phi = np.ones((X.shape[0], A.shape[0]))
    for j in range(X.shape[1]):
        col = A[:, j]
        if np.any(col):
            Phi *= tables[j][:, col]
    return Phi


def ls_fit(Phi, y):
    Q, R = np.linalg.qr(Phi)
    c = np.linalg.solve(R, Q.T @ y) if np.all(np.abs(np.diag(R)) > 1e-12 * np.abs(R[0, 0])) else np.linalg.lstsq(Phi, y, rcond=None)[0]
    r = y - Phi @ c
    h = np.einsum('ij,ij->i', Q, Q)
    h = np.minimum(h, 1 - 1e-10)
    loo = float(np.mean((r / (1 - h)) ** 2))
    return c, r, loo
