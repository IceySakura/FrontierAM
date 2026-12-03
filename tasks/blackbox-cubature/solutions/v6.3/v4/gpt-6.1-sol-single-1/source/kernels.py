import time
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf
from scipy.spatial.distance import cdist
from features import indices, features


def univariate(x, z, ell, kind="rbf"):
    delta = np.abs(x[:, None] - z[None, :])
    if kind == "rbf":
        k = np.exp(-0.5 * (delta / ell) ** 2)
        def mean(x):
            return ell * np.sqrt(np.pi / 2) * (
                erf(x / (np.sqrt(2) * ell))
                + erf((1 - x) / (np.sqrt(2) * ell)))
        mm = 2 * (ell * np.sqrt(np.pi / 2) * erf(1 / (np.sqrt(2) * ell))
                  - ell ** 2 * (1 - np.exp(-0.5 / ell ** 2)))
    else:
        a = np.sqrt(3) / ell
        dd = a * delta
        k = (1 + dd) * np.exp(-dd)
        def mean(x):
            return (4 - (a * x + 2) * np.exp(-a * x)
                    - (a * (1 - x) + 2) * np.exp(-a * (1 - x))) / a
        mm = 4 / a - 2 * (3 - (a + 3) * np.exp(-a)) / a ** 2
    k -= mean(x)[:, None]
    k -= mean(z)[None, :]
    k += mm
    return k / max(1e-12, 1 - mm)


def global_kernel(x, z, ell):
    d = x.shape[1]
    k = np.exp(-0.5 * cdist(x / ell, z / ell, "sqeuclidean"))
    def mean(x):
        return np.prod(ell * np.sqrt(np.pi / 2) * (
            erf(x / (np.sqrt(2) * ell))
            + erf((1 - x) / (np.sqrt(2) * ell))), axis=1)
    mm = (2 * (ell * np.sqrt(np.pi / 2) * erf(1 / (np.sqrt(2) * ell))
               - ell ** 2 * (1 - np.exp(-0.5 / ell ** 2)))) ** d
    k -= mean(x)[:, None]
    k -= mean(z)[None, :]
    k += mm
    return k / max(1e-12, 1 - mm)


def anova(x, ell, gamma=0.1):
    n, d = x.shape
    k = np.ones((n, n))
    for j in range(d):
        k *= 1 + gamma * univariate(x[:, j], x[:, j], ell)
    return (k - 1) / ((1 + gamma) ** d - 1)


def terms(d):
    out = []
    for j in range(d):
        for ell in [0.03, 0.1, 0.3, 0.8]:
            out.append(("rbf", ell, (j,)))
        out.append(("matern", 0.2, (j,)))
    for axes in combinations(range(d), 2):
        for ell in [0.1, 0.3, 0.8]:
            out.append(("rbf", ell, axes))
    if d <= 5:
        for axes in combinations(range(d), 3):
            out.append(("rbf", 0.3, axes))
    for ell in [0.15, 0.2, 0.3, 0.4, 0.8, 2.0]:
        out.append(("global", ell, ()))
    return out


def build(x, z, tt, weights=None):
    if weights is None:
        outputs = []
    else:
        output = np.zeros((len(x), len(z)))
    groups = {}
    cutoff = 1e-7 * max(weights) if weights is not None else 0
    for i, term in enumerate(tt):
        if weights is not None and weights[i] <= cutoff:
            continue
        groups.setdefault(term[:2], []).append((i, term[2]))
    for (kind, ell), group in groups.items():
        if kind == "global":
            k = global_kernel(x, z, ell)
            if weights is None:
                outputs.append((group[0][0], k))
            else:
                output += weights[group[0][0]] * k
            continue
        axes = sorted(set(j for _, js in group for j in js))
        cache = {j: univariate(x[:, j], z[:, j], ell, kind) for j in axes}
        for i, js in group:
            k = cache[js[0]].copy()
            for j in js[1:]:
                k *= cache[j]
            if weights is None:
                outputs.append((i, k))
            else:
                output += weights[i] * k
        del cache
    if weights is None:
        return np.stack([k for _, k in sorted(outputs, key=lambda a: a[0])])
    return output


def train_weights(x, y, tt, seconds=4.0):
    start = time.monotonic()
    n = len(x)
    yy = (y - y.mean()) / max(1e-100, y.std())
    p = features(x, indices(x.shape[1], 2))
    ks = build(x, x, tt)
    flat = ks.reshape(len(tt), -1)
    initial = np.full(len(tt) + 1, np.log(0.05 / x.shape[1]))
    initial[-1] = np.log(0.001)
    best = [np.inf, initial.copy()]

    class StopFit(Exception):
        pass

    def loss(log):
        if time.monotonic() - start > seconds and np.isfinite(best[0]):
            raise StopFit()
        weights = np.exp(log)
        k = (weights[:-1] @ flat).reshape(n, n)
        k.flat[::n + 1] += weights[-1] + 1e-10
        ch = cho_factor(k, check_finite=False)
        sol = cho_solve(ch, np.column_stack((yy, p, np.eye(n))), check_finite=False)
        ay = sol[:, 0]
        kp = sol[:, 1:1 + p.shape[1]]
        inv = sol[:, 1 + p.shape[1]:]
        cg = cho_factor(p.T @ kp, check_finite=False)
        coef = cho_solve(cg, p.T @ ay, check_finite=False)
        alpha = ay - kp @ coef
        val = 0.5 * (np.dot(yy, alpha)
                     + 2 * np.log(np.diag(ch[0])).sum()
                     + 2 * np.log(np.diag(cg[0])).sum())
        inv -= kp @ cho_solve(cg, kp.T, check_finite=False)
        inv -= np.outer(alpha, alpha)
        grad = np.empty(len(weights))
        grad[:-1] = 0.5 * weights[:-1] * (flat @ inv.ravel())
        grad[-1] = 0.5 * weights[-1] * np.trace(inv)
        if np.isfinite(val) and val < best[0]:
            best[:] = [val, log.copy()]
        return val, grad

    try:
        opt = minimize(loss, initial, jac=True, method="L-BFGS-B",
                       bounds=[(-16, 5)] * len(tt) + [(-20, 1)],
                       options={"maxiter": 60, "ftol": 1e-8, "gtol": 1e-4,
                                "maxcor": 10, "maxls": 20})
        if np.isfinite(opt.fun) and opt.fun < best[0]:
            best[:] = [opt.fun, opt.x.copy()]
    except (StopFit, np.linalg.LinAlgError, ValueError, FloatingPointError):
        pass
    return np.exp(best[1])


def kriging(k, p, y, nt, full=True):
    def solve(kk, pp, yy):
        ch = cho_factor(kk, check_finite=False)
        sol = cho_solve(ch, np.column_stack((yy, pp)), check_finite=False)
        kp = sol[:, 1:]
        cg = cho_factor(pp.T @ kp, check_finite=False)
        coef = cho_solve(cg, pp.T @ sol[:, 0], check_finite=False)
        alpha = sol[:, 0] - kp @ coef
        return coef, alpha
    coef, alpha = solve(k[:nt, :nt], p[:nt], y[:nt])
    prediction = p[nt:] @ coef + k[nt:, :nt] @ alpha
    if not full:
        return prediction
    coef, alpha = solve(k, p, y)
    return float(coef[0]), prediction
