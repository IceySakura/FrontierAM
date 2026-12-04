"""Sparse orthogonal polynomial approximation."""
from itertools import combinations
import numpy as np
from scipy.linalg import solve_triangular


def indices(d, univariate=24, pair=12, total=5):
    result = []
    def positive_parts(n, k, prefix=()):
        if k == 1:
            yield prefix + (n,)
        else:
            for a in range(1, n - k + 2):
                yield from positive_parts(n - a, k - 1, prefix + (a,))
    for order in range(1, min(d, total) + 1):
        degree = univariate if order == 1 else pair if order == 2 else total
        for subset in combinations(range(d), order):
            for n in range(order, degree + 1):
                for powers in positive_parts(n, order):
                    ix = np.zeros(d, dtype=np.int16)
                    ix[list(subset)] = powers
                    result.append(ix)
    return np.asarray(result)


def features(x, index):
    n, d = x.shape
    p = int(index.max())
    polys = np.empty((d, p + 1, n))
    polys[:, 0] = 1
    xx = 2 * x.T - 1
    if p:
        polys[:, 1] = xx
    for k in range(1, p):
        polys[:, k + 1] = ((2 * k + 1) * xx * polys[:, k] - k * polys[:, k - 1]) / (k + 1)
    polys *= np.sqrt(2 * np.arange(p + 1) + 1)[None, :, None]
    a = np.ones((len(index), n))
    for j in range(d):
        a *= polys[j, index[:, j], :]
    return a.T


def sparse_fit(x, y, maxterms=200, univariate=24, pair=12, total=5, train=1024):
    ix = indices(x.shape[1], univariate, pair, total)
    a = features(x, ix)
    n = min(train, len(x) // 2)
    am = a[:n].mean(axis=0)
    scale = np.sqrt(np.mean((a[:n] - am) ** 2, axis=0))
    scale = np.maximum(scale, 1e-12)
    b = np.asfortranarray((a[:n] - am) / scale)
    bv = (a[n:] - am) / scale
    ym = y[:n].mean()
    yy = y[:n] - ym
    residual = yy.copy()
    selected = []
    chol = np.zeros((maxterms, maxterms))
    best = (float(np.mean((y[n:] - ym) ** 2)), 0, None)
    bad = 0
    history = []
    ycross = b.T @ yy
    for k in range(maxterms):
        cor = b.T @ residual
        if selected:
            cor[selected] = 0
        j = int(np.argmax(np.abs(cor)))
        v = b[:, j]
        if k:
            cross = b[:, selected].T @ v
            h = solve_triangular(chol[:k, :k], cross, lower=True, check_finite=False)
            delta = float(v @ v - h @ h)
            if delta < 1e-8:
                break
            chol[k, :k] = h
        else:
            delta = float(v @ v)
        chol[k, k] = np.sqrt(delta)
        selected.append(j)
        coef = solve_triangular(chol[:k + 1, :k + 1], ycross[selected], lower=True, check_finite=False)
        coef = solve_triangular(chol[:k + 1, :k + 1].T, coef, lower=False, check_finite=False)
        residual = yy - b[:, selected] @ coef
        pred = ym + bv[:, selected] @ coef
        loss = float(np.mean((pred - y[n:]) ** 2))
        history.append(loss)
        if loss < best[0]:
            best = (loss, k + 1, coef.copy())
            bad = 0
        else:
            bad += 1
        if bad >= 35 or loss < 1e-25:
            break
    keep = selected[:best[1]]
    aa = np.column_stack((np.ones(len(y)), a[:, keep]))
    coef = np.linalg.lstsq(aa, y, rcond=1e-12)[0]
    estimate = float(coef[0])
    return estimate, {"mse": best[0], "terms": best[1], "history": history,
                      "index": ix[keep], "coef": coef, "features": aa}
