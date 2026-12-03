"""Candidate matrix proxies with simple local support, learned from sketches."""

import numpy as np
from scipy.linalg import solve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from hss import sq


def measurements(A, views):
    return sum(sq((A.T if rev else A) @ x - y) for x, y, rev in views)


def strip_fit(x, y, width, symmetric, ridge, across=0):
    """Fit a cyclic strip; use symmetry to average the two estimates of each edge."""
    n, s = x.shape
    z = np.arange(n)
    offsets = np.arange(-width, width + 1)
    idx = (z[:, None] + offsets) % n
    xloc = x[idx]
    if across:
        mask = (idx // across) != (z // across)[:, None]
        xloc *= mask[..., None]
    a = xloc @ xloc.transpose(0, 2, 1)
    reg = ridge * np.mean(np.diagonal(a, axis1=-2, axis2=-1), axis=1)
    diag = np.arange(len(offsets))
    a[:, diag, diag] += np.maximum(reg[:, None], 1e-300)
    rhs = (xloc @ y[..., None])[..., 0]
    d = solve(a, rhs[..., None], assume_a='pos')[..., 0]
    if symmetric:
        d = (d + d[idx, (width - offsets)[None, :]]) * 0.5
    return idx, d


def to_sparse(idx, weights):
    n = len(idx)
    row = np.broadcast_to(np.arange(n)[:, None], idx.shape)
    return coo_matrix((weights.ravel(), (row.ravel(), idx.ravel())), shape=(n, n)).tocsc()


def structured_candidates(x, y, w, z, valid, k, symmetric, moderate):
    n, s = x.shape
    if symmetric:
        dviews = [(x, y, False)]
        fviews = valid
    else:
        dviews = [(x, y, False), (w, z, True)]
        fviews = valid
    typical = sum(sq(b) for _, b, _ in fviews)
    scores = []
    for width in (k, 2 * k) if moderate else (k, max(k + 1, (3 * k) // 2)):
        if 2 * width + 1 >= s - 2:
            continue
        for inverse in ((False, True) if symmetric else (False,)):
            try:
                a, b = (y, x) if inverse else (x, y)
                idx, weights = strip_fit(a, b, width, symmetric, 1e-10)
                matrix = to_sparse(idx, weights)
                if not symmetric:
                    _, d = strip_fit(w, z, width, False, 1e-10)
                    matrix = (matrix + to_sparse(idx, d).T) * 0.5
                if inverse:
                    lu = splu(matrix)
                    res = sum(sq(lu.solve(a) - b) for a, b, _ in fviews)
                else:
                    res = measurements(matrix, fviews)
                if np.isfinite(res) and res < 0.05 * typical:
                    scores.append((res, matrix, lu if inverse else None))
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError):
                continue
    scores.sort(key=lambda t: t[0])
    for val, m, inv in scores[:2]:
        a = m.toarray() if inv is None else inv.solve(np.eye(n))
        if symmetric:
            a = (a + a.T) * 0.5
        yield a, val


def sparse_correction(views, U, V, C, k, symmetric, leaf, width):
    """Jacobi fit of a boundary strip, using the HSS estimate as a control variate."""
    from hss import act, up, flip

    estimates = []
    for x, y, rev in views:
        e = y - (act(V, flip(C), up(U, x)) if rev else act(U, C, up(V, x)))
        idx, d = strip_fit(x, e, width, symmetric, 0.09, across=leaf)
        mat = to_sparse(idx, d)
        estimates.append(mat.T if rev else mat)
    out = estimates[0]
    for m in estimates[1:]:
        out = out + m
    return out * (1.0 / len(estimates))


def sparse_fit_symmetric(x, y, i, j, start, iters=24):
    """CGLS in the upper triangle of a learned symmetric support."""
    n = x.shape[0]
    different = i != j
    lower = np.flatnonzero(different)
    ii = np.r_[i, j[lower]]
    jj = np.r_[j, i[lower]]

    def mat(v):
        return coo_matrix((np.r_[v, v[lower]], (ii, jj)), shape=(n, n)).tocsr()

    xr, xl = np.ascontiguousarray(x[j]), np.ascontiguousarray(x[i[lower]])
    var = np.einsum("ij,ij->i", xr, xr)
    var[lower] += np.einsum("ij,ij->i", xl, xl)
    scale = 1 / np.sqrt(np.maximum(var, 1e-15 * max(np.max(var), 1e-100)))

    def adj(r):
        d = np.einsum("ij,ij->i", xr, r[i])
        d[lower] += np.einsum("ij,ij->i", xl, r[j[lower]])
        return d * scale

    sol = start / scale
    residual = y - mat(start) @ x
    g = adj(residual)
    delta = sq(g)
    reference = max(1e-300, delta)
    d = g.copy()
    for z in range(iters):
        if delta < 1e-12 * reference:
            break
        p = mat(d * scale) @ x
        den = sq(p)
        if den <= 1e-300:
            break
        u = delta / den
        sol += u * d
        residual -= u * p
        g = adj(residual)
        dd = sq(g)
        d = g + (dd / delta) * d
        delta = dd
    return mat(sol * scale), residual


def sparse_discover(x, y, valid, k, baseline, deadline):
    """Local graph plus a few residual-selected edges, evaluated as a predictor."""
    n, s = x.shape
    if n < 8 or s < 2 * k + 2:
        return
    vs, vy, _ = valid[0]
    score = lambda A: sq(A @ vs - vy)
    best = baseline
    dense = None
    for inv in (False, True):
        if deadline():
            break
        a, b = (y, x) if inv else (x, y)
        width = min(k, (s - 3) // 2)
        idx, d = strip_fit(a, b, width, True, 1e-12)
        mat = to_sparse(idx, d).tocsr()
        # This route is useful for sparse numerical models, not dense backgrounds.
        if sq(mat @ a - b) > 0.07 * sq(b):
            continue
        norm = np.sqrt(np.sum(a * a, axis=1))
        xn = (a / np.maximum(norm[:, None], 1e-14 * max(norm.max(), 1e-100))).T.copy()
        rows = np.arange(n)[:, None]
        ids = np.union1d((np.minimum(rows, idx) * n + np.maximum(rows, idx)).ravel(),
                         np.arange(n) * (n + 1))
        for count in (2, 2, 2, 2):
            if deadline():
                break
            r = b - mat @ a
            covariance = np.abs(r @ xn)
            i, j = ids // n, ids % n
            covariance[i, j] = 0.
            covariance[j, i] = 0.
            bestj = np.argpartition(covariance, -count, axis=1)[:, -count:]
            bestcov = covariance[rows, bestj]
            onset = np.sqrt(np.sum(r * r, axis=1))[:, None]
            keep = bestcov > 0.27 * onset
            cand = (np.minimum(rows, bestj) * n + np.maximum(rows, bestj))[keep]
            fresh = np.union1d(ids, cand)
            if len(fresh) == len(ids):
                break
            ids = fresh
            i, j = ids // n, ids % n
            values = np.asarray(mat[i, j]).reshape(-1)
            mat, _ = sparse_fit_symmetric(a, b, i, j, values, 17)
            try:
                if inv:
                    err_pre = sq(mat @ vy - vs)
                    if err_pre > 0.20 * sq(vs):
                        continue
                    lu = splu(mat.tocsc())
                    loss = sq(lu.solve(vs) - vy)
                else:
                    loss = score(mat)
                if loss < best and not deadline():
                    best = loss
                    dense = lu.solve(np.eye(n)) if inv else mat.toarray()
            except (RuntimeError, ValueError):
                continue
    if dense is not None:
        yield 0.5 * (dense + dense.T)
