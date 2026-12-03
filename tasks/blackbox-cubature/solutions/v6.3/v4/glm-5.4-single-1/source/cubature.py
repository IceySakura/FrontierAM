"""Black-box cubature on [0,1]^d under a fixed function-evaluation budget.

Estimator: regularised least-squares surrogate m on a rich feature dictionary
(Legendre polynomials, pairwise interactions, axis-aligned hinge/step features),
used as a control variate over a scrambled Sobol' design:

    estimate = integral(m) + mean_i (f(x_i) - m(x_i))

Every feature has an exact integral over the cube, so integral(m) is exact; the
second term is a QMC estimate of the residual integral and keeps the estimator
consistent when the surrogate is poor.
"""
import json
import sys
import time

import numpy as np
from numpy.polynomial import legendre as L
from scipy.stats import qmc


def legv(x, k):
    return L.legvander(2.0 * x - 1.0, k - 1)


def int_abs(c):
    """integral_0^1 |x - c| dx"""
    return 0.5 * (c * c + (1.0 - c) ** 2)


def int_hinge(c):
    """integral_0^1 max(x - c, 0) dx"""
    return 0.5 * (1.0 - c) ** 2


def build_dictionary(P, d, k_add, k_pair, knots, with_pair, with_hinge, k_tot=0):
    """Return (features, integrals)."""
    n = len(P)
    cols = [np.ones((n, 1))]
    integ = [1.0]
    V = [legv(P[:, j], k_add) for j in range(d)]
    for j in range(d):
        cols.append(V[j][:, 1:])
        integ.extend([0.0] * (k_add - 1))
    if with_pair:
        for j in range(d):
            for l in range(j + 1, d):
                B = (V[j][:, :k_pair, None] * V[l][:, None, :k_pair]).reshape(n, -1)
                cols.append(B[:, 1:])
                integ.extend([0.0] * (B.shape[1] - 1))
    if k_tot:
        import itertools
        for deg in range(2, k_tot + 1):
            for idx in itertools.product(range(deg + 1), repeat=d):
                if sum(idx) != deg:
                    continue
                col = np.ones(n)
                for j in range(d):
                    col = col * V[j][:, idx[j]]
                cols.append(col[:, None])
                integ.append(0.0)
    if with_hinge:
        for j in range(d):
            for c in knots:
                t = P[:, j] - c
                cols.append(np.maximum(t, 0.0)[:, None])
                integ.append(int_hinge(c))
    return np.hstack(cols), np.array(integ)


def ridge_fit(A, y, lambdas):
    """Ridge with lambda chosen by leave-one-out prediction error (via SVD)."""
    s = np.sqrt(np.mean(A ** 2, axis=0))
    s[s <= 0] = 1.0
    As = A / s
    U, sv, Vt = np.linalg.svd(As, full_matrices=False)
    Uy = U.T @ y
    keep = sv > sv[0] * 1e-10
    U, sv, Uy, Vt = U[:, keep], sv[keep], Uy[keep], Vt[keep]
    m = len(sv)
    best = None
    for lam in lambdas:
        shrink = sv ** 2 / (sv ** 2 + lam * m)
        fitted = U @ (shrink * Uy)
        h = np.sum(U ** 2 * shrink, axis=1)
        loo = (y - fitted) / np.maximum(1.0 - h, 1e-8)
        err = float(np.mean(loo ** 2))
        if best is None or err < best[0]:
            best = (err, lam, shrink)
    err, lam, shrink = best
    coef = Vt.T @ (shrink * Uy) / s
    return coef, y - A @ coef, lam


class _OutOfTime(Exception):
    pass


def ridge_cv_integral(A, y, integ, w, lambdas, K=8, rng=None, deadline=None):
    """Ridge with lambda chosen by K-fold cross-validation *of the control-variate
    integral estimate*, i.e. the quantity whose error actually matters."""
    n = len(y)
    s = np.sqrt(np.mean(A ** 2, axis=0))
    s[s <= 0] = 1.0
    As = A / s
    rng = np.random.default_rng(0) if rng is None else rng
    folds = np.array_split(rng.permutation(n), K)
    G = As.T @ As
    b = As.T @ y
    best = None
    for lam in lambdas:
        if deadline is not None and time.monotonic() > deadline:
            if best is not None:
                break
            raise _OutOfTime()
        ests = []
        for k in range(K):
            te = folds[k]
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[te] = False
            Atr, ytr = As[tr_mask], y[tr_mask]
            c = np.linalg.solve(Atr.T @ Atr + lam * len(ytr) * np.eye(As.shape[1]), Atr.T @ ytr)
            cs = c / s
            ests.append(cs @ integ + np.mean(y[te] - A[te] @ cs))
        sd = float(np.std(ests) / np.sqrt(K))
        if best is None or sd < best[0]:
            best = (sd, lam)
    lam, sd = best[1], best[0]
    c = np.linalg.solve(G + lam * n * np.eye(As.shape[1]), b)
    coef = c / s
    return coef, y - A @ coef, lam, sd


def integrate_surrogate(coef, integ):
    return float(coef @ integ)


def ridge_directions(P, V, d, n_dir=2):
    """Directions along which the function varies most, estimated from a low-order
    fit: the top eigenvectors of the average outer product of the fitted gradient."""
    k = 3
    A, _ = build_dictionary(P, d, k, 2, (), False, False, 0)
    if A.shape[1] >= len(V):
        return []
    s = np.sqrt(np.mean(A ** 2, axis=0))
    s[s <= 0] = 1.0
    As = A / s
    lam = 1e-6 * len(V)
    try:
        c = np.linalg.solve(As.T @ As + lam * np.eye(As.shape[1]), As.T @ V)
    except np.linalg.LinAlgError:
        return []
    c = c / s
    # gradient of the fitted model at the design points
    G = np.zeros((len(P), d))
    col = 1
    for j in range(d):
        for p in range(1, k):
            dT = np.zeros(len(P))
            # derivative of Legendre T_p(2x-1) w.r.t. x
            if p == 1:
                dT = 2.0 * np.ones(len(P))
            elif p == 2:
                dT = 8.0 * (2.0 * P[:, j] - 1.0)
            G[:, j] += c[col] * dT
            col += 1
    M = G.T @ G / max(len(P), 1)
    try:
        w, U = np.linalg.eigh(M)
    except np.linalg.LinAlgError:
        return []
    order = np.argsort(w)[::-1]
    return [U[:, i] for i in order[:n_dir] if w[i] > 1e-12 * max(w[order[0]], 1e-300)]


def ridge_features(P, dirs, n_knot):
    """Hinge features along oblique directions, with integrals computed by QMC."""
    if not dirs:
        return None, None
    cols, integ = [], []
    Q = qmc.Sobol(P.shape[1], scramble=True, seed=999).random(4096)
    for a in dirs:
        u = P @ a
        qu = Q @ a
        lo, hi = min(u.min(), qu.min()), max(u.max(), qu.max())
        for c in np.linspace(lo, hi, n_knot):
            cols.append(np.maximum(u - c, 0.0)[:, None])
            integ.append(float(np.mean(np.maximum(qu - c, 0.0))))
    return np.hstack(cols), np.array(integ)


def _candidates(d, n):
    """Candidate (dictionary, regularisation) settings, most capable first."""
    if d <= 2:
        return [dict(k_add=10, k_pair=4, knots=(np.arange(9) + 0.5) / 9, with_pair=True,
                     with_hinge=True, k_tot=0),
                dict(k_add=16, k_pair=6, knots=(np.arange(17) + 0.5) / 17, with_pair=True,
                     with_hinge=True, k_tot=0),
                dict(k_add=8, k_pair=3, knots=(np.arange(5) + 0.5) / 5, with_pair=True,
                     with_hinge=False, k_tot=0)]
    if d == 3:
        return [dict(k_add=10, k_pair=4, knots=(np.arange(9) + 0.5) / 9, with_pair=True,
                     with_hinge=True, k_tot=0),
                dict(k_add=14, k_pair=5, knots=(np.arange(15) + 0.5) / 15, with_pair=True,
                     with_hinge=True, k_tot=0),
                dict(k_add=8, k_pair=3, knots=(np.arange(5) + 0.5) / 5, with_pair=True,
                     with_hinge=False, k_tot=0)]
    if d <= 6:
        return [dict(k_add=8, k_pair=3, knots=(np.arange(7) + 0.5) / 7, with_pair=True,
                     with_hinge=True, k_tot=4),
                dict(k_add=8, k_pair=3, knots=(np.arange(7) + 0.5) / 7, with_pair=True,
                     with_hinge=True, k_tot=0),
                dict(k_add=6, k_pair=2, knots=(np.arange(5) + 0.5) / 5, with_pair=True,
                     with_hinge=False, k_tot=0)]
    return [dict(k_add=6, k_pair=3, knots=(np.arange(5) + 0.5) / 5, with_pair=False,
                 with_hinge=True, k_tot=4),
            dict(k_add=6, k_pair=2, knots=(np.arange(5) + 0.5) / 5, with_pair=False,
                 with_hinge=True, k_tot=0),
            dict(k_add=5, k_pair=2, knots=(np.arange(4) + 0.5) / 4, with_pair=False,
                 with_hinge=False, k_tot=0)]


def solve(d, budget, seed, query, deadline=None):
    """Spend `budget` function evaluations and return an estimate of the integral."""
    import itertools
    if deadline is None:
        deadline = time.monotonic() + 20.0
    from numpy.polynomial.legendre import leggauss

    # --- design -------------------------------------------------------------
    if d == 2:
        n = int(np.floor(budget ** (1.0 / d)))
        x, w = leggauss(n)
        pts, wts = 0.5 * (x + 1.0), 0.5 * w
        P = np.array(list(itertools.product(pts, repeat=d)))
        W = np.array([np.prod([wts[c] for c in i])
                      for i in itertools.product(range(n), repeat=d)])
    else:
        n = budget
        P = qmc.Sobol(d, scramble=True, seed=seed).random(n)
        W = np.full(n, 1.0 / n)
    V = query(P)

    # --- surrogate with CV over the integral estimate ------------------------
    lambdas = np.logspace(-8, 3, 23)
    # fewer folds where a single solve is expensive, to keep well inside the time limit
    K = 8 if d <= 5 else 5
    rng = np.random.default_rng(seed)
    best = None
    for spec in _candidates(d, n):
        if spec["with_pair"] and spec["k_pair"] ** 2 * d * (d - 1) // 2 > 4 * n:
            continue
        extra = spec.get("_extra")
        A, integ = build_dictionary(P, d, spec["k_add"], spec["k_pair"], spec["knots"],
                                    spec["with_pair"], spec["with_hinge"], spec["k_tot"])
        if extra is not None:
            A = np.hstack([A, extra[0]])
            integ = np.concatenate([integ, extra[1]])
        if A.shape[1] >= n:
            continue
        try:
            coef, resid, lam, sd = ridge_cv_integral(A, V, integ, W, lambdas, rng=rng,
                                                     K=K, deadline=deadline)
        except np.linalg.LinAlgError:
            continue
        except _OutOfTime:
            break
        est = float(coef @ integ + np.sum(W * resid))
        if not np.isfinite(est):
            continue
        if best is None or sd < best[0]:
            best = (sd, est)
    est = best[1] if best is not None else float(np.sum(W * V))

    # safety net: the integral must lie inside (an inflated version of) the
    # observed range of the function
    lo, hi = float(np.min(V)), float(np.max(V))
    pad = 0.1 * (hi - lo) + 1e-12
    if not (lo - pad <= est <= hi + pad):
        est = float(np.sum(W * V))
    return est
