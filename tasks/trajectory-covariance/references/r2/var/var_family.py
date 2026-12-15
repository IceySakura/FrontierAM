"""VAR-family long-run covariance estimator, parameterised over the grid of references/r2/SELECTION.md.

The four dimensions are order selection (Den Haan & Levin 1997; Hurvich & Tsai 1989; Hannan & Quinn 1979), Pope (1990)
analytic bias correction with Kilian (1998) stationarity shrinkage, the residual covariance denominator
(Lutkepohl 2005 section 3.2.2) and a positive semidefinite projection (Vats, Flegal & Jones 2018). The configuration
chosen on the public data is frozen into fit.py; nothing here adapts to machine speed.

All orders share one cross-product matrix of the largest design, so the information criteria cost a single pass over
the trajectory: with the intercept first, the design of order p is the leading 1 + k*p columns.
"""

import numpy as np


def _cross(x: np.ndarray, pmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(U'U, U'V, V'V, rows) of the order-pmax design, intercept first then lag 1 .. lag pmax."""
    m, k = x.shape
    rows = m - pmax
    u = np.empty((rows, k * pmax + 1), dtype=float)
    u[:, 0] = 1.0
    for j in range(1, pmax + 1):
        u[:, 1 + (j - 1) * k:1 + j * k] = x[pmax - j:m - j]
    v = x[pmax:]
    return u.T @ u, u.T @ v, v.T @ v, rows


def _solve(gram: np.ndarray, cross: np.ndarray, columns: int) -> np.ndarray:
    g = gram[:columns, :columns]
    try:
        return np.linalg.solve(g, cross[:columns])
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(g, cross[:columns], rcond=None)[0]


def _order(x: np.ndarray, rule: str) -> int:
    """Lag order by an information criterion over 1 .. floor(M^(1/3)) on the common sample."""
    if rule == 'fixed1':
        return 1
    m, k = x.shape
    pmax = max(1, int(m ** (1.0 / 3.0)))
    gram, cross, vv, rows = _cross(x, pmax)
    best, best_value = 1, np.inf
    for p in range(1, pmax + 1):
        columns = 1 + k * p
        beta = _solve(gram, cross, columns)
        sigma = (vv - cross[:columns].T @ beta) / rows
        sigma = (sigma + sigma.T) / 2
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            continue
        free = k * k * p + k
        if rule == 'aic':
            value = logdet + 2.0 * free / rows
        elif rule == 'aicc':
            value = logdet + 2.0 * free / max(rows - free / k - k - 1, 1.0)
        elif rule == 'bic':
            value = logdet + np.log(rows) * free / rows
        elif rule == 'hq':
            value = logdet + 2.0 * np.log(np.log(max(rows, 3))) * free / rows
        else:
            raise ValueError(rule)
        if value < best_value:
            best, best_value = p, value
    return best


def _companion(lags: np.ndarray) -> np.ndarray:
    """Companion matrix of the coefficient blocks (k, k, p)."""
    k, _, p = lags.shape
    a = np.zeros((k * p, k * p))
    a[:k] = np.concatenate([lags[:, :, j] for j in range(p)], axis=1)
    if p > 1:
        a[k:, :-k] = np.eye(k * (p - 1))
    return a


def _lyapunov(a: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Stationary covariance solving X = A X A' + Q, by the squared Smith (doubling) iteration."""
    x, step = q.copy(), a.copy()
    for _ in range(64):
        update = step @ x @ step.T
        x = x + update
        if np.linalg.norm(update) <= 1e-14 * max(np.linalg.norm(x), 1.0):
            break
        step = step @ step
        if not np.isfinite(step).all():
            break
    return (x + x.T) / 2


def _pope(lags: np.ndarray, sigma: np.ndarray, rows: int) -> np.ndarray:
    """Pope (1990) analytic bias correction in companion form, with Kilian (1998) stationarity shrinkage."""
    k, _, p = lags.shape
    a = _companion(lags)
    if max(abs(np.linalg.eigvals(a))) >= 1.0:   # the formula assumes a stationary fit
        return lags
    kp = k * p
    q = np.zeros((kp, kp))
    q[:k, :k] = sigma
    gamma = _lyapunov(a, q)
    eye = np.eye(kp)
    try:
        total = np.linalg.inv(eye - a.T) + a.T @ np.linalg.inv(eye - a.T @ a.T)
        for value in np.linalg.eigvals(a):
            total = total + value * np.linalg.inv(eye - value * a.T)
        bias = np.real(q @ total @ np.linalg.inv(gamma))
    except np.linalg.LinAlgError:
        return lags
    if not np.isfinite(bias).all():
        return lags
    delta = 1.0
    while delta > 0.0 and max(abs(np.linalg.eigvals(a + delta * bias / rows))) >= 1.0:
        delta -= 0.01
    corrected = a + max(delta, 0.0) * bias / rows
    return np.stack([corrected[:k, j * k:(j + 1) * k] for j in range(p)], axis=2)


def estimate(x: np.ndarray, order: str = 'fixed1', bias: bool = False, dof: bool = False,
             project: bool = False) -> np.ndarray:
    """Long-run covariance of the trajectory x (rows are states) under one grid configuration."""
    x = np.asarray(x, dtype=float)
    k = x.shape[1]
    p = _order(x, order)
    gram, cross, vv, rows = _cross(x, p)
    columns = 1 + k * p
    beta = _solve(gram, cross, columns)
    lags = np.stack([beta[1 + j * k:1 + (j + 1) * k].T for j in range(p)], axis=2)
    denominator = max(rows - columns, 1) if dof else rows
    residual_cross = vv - cross.T @ beta - beta.T @ cross + beta.T @ gram @ beta
    sigma = (residual_cross + residual_cross.T) / (2 * denominator)
    if bias:
        lags = _pope(lags, sigma, rows)
        fitted = beta.copy()
        for j in range(p):
            fitted[1 + j * k:1 + (j + 1) * k] = lags[:, :, j].T
        residual_cross = vv - cross.T @ fitted - fitted.T @ cross + fitted.T @ gram @ fitted
        sigma = (residual_cross + residual_cross.T) / (2 * denominator)
    transfer = np.eye(k) - lags.sum(axis=2)
    long_run = np.linalg.solve(transfer, np.linalg.solve(transfer, sigma).T).T
    long_run = (long_run + long_run.T) / 2
    if project:
        w, vectors = np.linalg.eigh(long_run)
        long_run = vectors @ np.diag(np.maximum(w, 0.0)) @ vectors.T
    return np.ascontiguousarray(long_run, dtype='<f8')
