import time
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq
from features import indices, features
from kernels import anova, terms, train_weights, build, kriging
from nonlinear import Network


def polynomial_models(x, y, nt):
    d = x.shape[1]
    configs = [("total", 2), ("total", 3), ("total", 4),
               ("hyper", 8), ("hyper", 12)]
    if d == 3:
        configs += [("total", 8), ("total", 12)]
    elif d == 5:
        configs += [("total", 5)]
    out = []
    for kind, degree in configs:
        ix = indices(d, degree, kind)
        if len(ix) > 700:
            continue
        a = features(x, ix)
        def fit(a, y):
            if kind == "total" and degree <= 5:
                return lstsq(a, y, cond=1e-12, lapack_driver="gelsy")[0]
            gram = a.T @ a
            ridge = np.full(len(gram), 1e-8 * len(a))
            ridge[0] = 1e-16
            gram.flat[::len(gram)+1] += ridge
            return cho_solve(cho_factor(gram, check_finite=False),
                             a.T @ y, check_finite=False)
        coef = fit(a[:nt], y[:nt])
        pred = a[nt:] @ coef
        coef = fit(a, y)
        out.append((float(coef[0]), pred))
    return out


def combine(models, truth, scale):
    models = [m for m in models if np.isfinite(m[0]) and np.all(np.isfinite(m[1]))]
    if not models:
        return None
    rmses = np.array([np.mean((m[1]-truth)**2) for m in models])
    best = max(1e-30 * scale**2, float(rmses.min()))
    models = [m for m, e in zip(models, rmses) if e <= 2.25*best]
    if len(models) == 1:
        return models[0][0]
    r = np.column_stack([m[1] for m in models]) - truth[:, None]
    cov = r.T @ r / len(truth)
    cov += np.diag(np.diag(cov)) * 0.05
    best_value, weights = np.inf, None
    count = len(models)
    for size in range(1, min(count, 4)+1):
        for subset in combinations(range(count), size):
            cc = cov[np.ix_(subset, subset)]
            try:
                v = np.linalg.solve(cc, np.ones(size))
                w = v / v.sum()
            except np.linalg.LinAlgError:
                continue
            if np.any(w < 0) or not np.all(np.isfinite(w)):
                continue
            value = float(w @ cc @ w)
            if value < best_value:
                best_value = value
                weights = np.zeros(count)
                weights[list(subset)] = w
    if weights is None:
        return models[0][0]
    return float(sum(w*m[0] for w, m in zip(weights, models)))


def solve(x, values, update, deadline):
    start = time.monotonic()
    center = float(np.mean(values))
    scale = float(np.std(values))
    if scale < 1e-14 * max(1.0, abs(center)):
        return center
    y = (values-center) / scale
    nt = min(1536, 3*len(y)//4)
    d = x.shape[1]
    models = polynomial_models(x, y, nt)
    models.sort(key=lambda m: np.mean((m[1]-y[nt:])**2))
    models = models[:2]
    if np.mean((models[0][1]-y[nt:])**2) < 1e-22:
        result = center+scale*models[0][0]
        update(result)
        return result

    def refresh():
        result = combine(models, y[nt:], 1.0)
        if result is not None and np.isfinite(result) and abs(result) < 0.5:
            update(center + scale*result)
        return result
    refresh()
    p = features(x, indices(d, 2))
    for ell in [0.1, 0.2, 0.4]:
        if time.monotonic() > deadline-10:
            break
        k = anova(x, ell)
        noises = [1e-8, 1e-3] if ell != 0.1 else [1e-8]
        for noise in noises:
            kk = k.copy()
            kk.flat[::len(x)+1] += noise
            try:
                est, pred = kriging(kk, p, y, nt)
                models.append((est, pred))
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                pass
        refresh()
    if time.monotonic() < deadline-7:
        try:
            tt = terms(d)
            seconds = min(4.0, max(1.0, deadline-time.monotonic()-6))
            weights = train_weights(x[:512], y[:512], tt, seconds=seconds)
            weights[:-1][weights[:-1] < 1e-6 * max(weights[:-1])] = 0
            k = build(x, x, tt, weights[:-1])
            k.flat[::len(x)+1] += weights[-1]+1e-10
            est, pred = kriging(k, p, y, nt)
            models.append((est, pred))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass
        refresh()
    for configuration in [(0, 32, 32), (24, 16, 16)]:
        if time.monotonic() >= deadline-2.5:
            break
        try:
            net = Network(d, *configuration)
            seconds = min(5.0, max(0.5, deadline-time.monotonic()-2.3))
            net.fit(x[:nt], y[:nt], iterations=2200, seconds=seconds)
            pred = net.predict(x[nt:])
            mse = np.mean((pred-y[nt:])**2)
            minimum = min(np.mean((m[1]-y[nt:])**2) for m in models)
            if mse < 3.0 * minimum and time.monotonic() < deadline-1:
                net.fit(x, y, iterations=700, warm=True,
                        seconds=min(1.8, max(0.3, deadline-time.monotonic()-0.7)))
                est = net.integrate()
                if np.isfinite(est) and abs(est) < 0.5:
                    models.append((est, pred))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass
        refresh()
    result = refresh()
    return center + scale*result if result is not None and abs(result) < 0.5 else center
