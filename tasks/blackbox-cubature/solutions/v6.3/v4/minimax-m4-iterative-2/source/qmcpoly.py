"""QMC (scrambled Sobol) with a greedy polynomial regression control variate."""
import numpy as np


def legendre_table(x, P):
    t = 2 * x - 1
    T = np.empty((len(x), P + 1))
    T[:, 0] = 1.0; T[:, 1] = t
    for m in range(1, P):
        T[:, m + 1] = ((2 * m + 1) * t * T[:, m] - m * T[:, m - 1]) / (m + 1)
    return T


def build_pool(d, P1=24, P2=6, P3=3):
    idx = []
    for j in range(d):
        for m in range(1, P1 + 1):
            idx.append(((j, m),))
    for a in range(d):
        for b in range(a + 1, d):
            for m in range(1, P2 + 1):
                for l in range(1, P2 + 1):
                    idx.append(((a, m), (b, l)))
    if d >= 4:
        for a in range(d):
            for b in range(a + 1, d):
                for c in range(b + 1, d):
                    for m in range(1, P3 + 1):
                        for l in range(1, P3 + 1):
                            for k in range(1, P3 + 1):
                                idx.append(((a, m), (b, l), (c, k)))
    return idx


def features(X, idx, P1=24):
    d = X.shape[1]
    T = [legendre_table(X[:, j], P1) for j in range(d)]
    F = np.empty((len(X), len(idx)))
    for c, terms in enumerate(idx):
        v = T[terms[0][0]][:, terms[0][1]]
        for (j, m) in terms[1:]:
            v = v * T[j][:, m]
        F[:, c] = v
    return F


def omp_path(F, y, Kmax, Fval=None, yval=None, time_limit=1e9):
    """Orthogonal matching pursuit. Returns selected indices, coefficients, validation MSE path."""
    import time as _time
    t0 = _time.monotonic()
    N, M = F.shape
    F = F / np.sqrt(np.mean(F ** 2, axis=0))
    r = y - y.mean()
    Q = np.empty((N, Kmax))
    R = np.zeros((Kmax, Kmax))
    sel = []
    a = []
    val = []
    if Fval is not None:
        Fval = Fval / np.sqrt(np.mean(F ** 2, axis=0)) if False else Fval
        V = np.empty((len(yval), Kmax))
        base = np.empty(Kmax); nrm = np.empty(Kmax)
    used = np.zeros(M, dtype=bool)
    for k in range(Kmax):
        if k % 20 == 19 and _time.monotonic() - t0 > time_limit:
            break
        c = F.T @ r
        c[used] = 0.0
        j = int(np.argmax(np.abs(c)))
        used[j] = True
        v = F[:, j].copy()
        if k:
            pr = Q[:, :k].T @ v
            v -= Q[:, :k] @ pr
            R[:k, k] = pr
        nv = np.linalg.norm(v)
        if nv < 1e-8 * np.sqrt(N):
            break
        v /= nv
        R[k, k] = nv
        Q[:, k] = v
        ak = float(v @ r)
        a.append(ak)
        r -= v * ak
        sel.append(j)
        if Fval is not None:
            w = Fval[:, j].copy()
            if k:
                w -= V[:, :k] @ pr
            w /= nv
            V[:, k] = w
            pred = V[:, :k + 1] @ np.array(a)
            val.append(float(np.mean((yval - y.mean() - pred) ** 2)))
    a = np.array(a)
    coef = np.linalg.solve(R[:len(sel), :len(sel)], a) if sel else np.zeros(0)
    return sel, coef, val, F


def solve_nd(func, d, budget=2048, seed=0, verbose=False):
    from scipy.stats import qmc
    X = qmc.Sobol(d, scramble=True, seed=seed).random_base2(int(np.log2(budget)))
    y = func(X)
    return poly_cv(X, y, verbose=verbose)


def poly_cv(X, y, verbose=False):
    N, d = X.shape
    idx = build_pool(d)
    F = features(X, idx)
    half = N // 2
    Kmax = min(600, half // 3)
    sel, coef, val, _ = omp_path(F[:half], y[:half], Kmax, F[half:], y[half:])
    kbest = int(np.argmin(val)) + 1 if val else len(sel)
    if verbose:
        print('  validation-optimal K', kbest, 'of', len(sel), 'val mse', val[kbest - 1] if val else None, 'var', y.var())
    Kf = int(min(max(kbest * 2, 20), 900, N // 3))
    sel, coef, _, Fn = omp_path(F, y, Kf, time_limit=9.0)
    meanF = Fn[:, sel].mean(axis=0)
    est = float(y.mean() - coef @ meanF)
    plain = float(y.mean())
    if verbose:
        print('  final K', len(sel), 'plain', plain, 'cv', est)
    return est, plain
