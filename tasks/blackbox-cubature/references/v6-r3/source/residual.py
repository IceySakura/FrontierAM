"""Two-scale smooth plus rough product kernel, fitted on OLS residuals.

K(x,z) = exp(-sum(q_j^2)/2) + a prod_j(1-p+p M32(t q_j))
where q_j = |x_j-z_j|/l_j. The second term expands into all ANOVA orders.
Its scale, interaction preference and length relative to the smooth part
are inferred, rather than chosen by a fit on labelled functions.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.special import erf, expit

from ridges import positive_solve


def decode(params):
    inv_l = np.exp(-params[:-4])
    t, a = np.exp(params[-4:-2])
    return inv_l, np.sqrt(3.) * t, a, expit(params[-2]), np.exp(params[-1])


def fit_hyper(x, response):
    n, d = x.shape
    dist = [pdist(x[:, j:j + 1], "cityblock") for j in range(d)]
    tri = np.triu_indices(n, 1)
    eye = np.eye(n)
    r = response - response.mean()
    r /= max(np.std(response), 1.e-15)

    def objective(z):
        inv_l, t, a, p, nugget = decode(z)
        sq, dr, m32 = [], [], []
        smooth = np.zeros_like(dist[0])
        short = np.full_like(dist[0], a)
        for dij, l in zip(dist, inv_l):
            q = dij * l
            q2 = q * q
            smooth += q2
            sq.append(q2)
            u = t * q
            ev = np.exp(-u)
            k = (1 + u) * ev
            fac = 1 - p + p * k
            short *= fac
            dr.append(p * u * u * ev / fac)
            m32.append((k - 1.) / fac)
        smooth = np.exp(-.5 * smooth)
        k = squareform(smooth + short)
        k.flat[::n + 1] = 1 + a + nugget
        try:
            factor = cho_factor(k, check_finite=False, overwrite_a=True)
        except np.linalg.LinAlgError:
            return 1.e30, np.zeros_like(z)
        alpha = cho_solve(factor, r, check_finite=False)
        var = max(float(alpha @ r) / n, 1.e-20)
        nll = .5 * n * np.log(var) + np.log(np.diag(factor[0])).sum()
        precision = cho_solve(factor, eye, check_finite=False)
        precision -= np.outer(alpha, alpha) / var
        i = .5 * np.trace(precision)
        s = precision[tri]
        weights = short * s
        tail = np.array([weights @ v for v in dr])
        grad = np.zeros_like(z)
        grad[:d] = tail + np.array([s @ (smooth * q) for q in sq])
        grad[-4] = -tail.sum()
        grad[-3] = weights.sum() + i * a
        grad[-2] = p * (1 - p) * (weights @ sum(m32))
        grad[-1] = i * nugget
        return nll, grad

    bounds = [(-4., 2.8)] * d + [(-1., 2.8), (-12., 3.), (-4., 5.), (-23., 0.)]
    seeds = [np.r_[np.full(d, np.log(l)), .65, -2., -.6, noise]
             for l, noise in ((.19, -10), (.5, -5.), (1., -8.))]
    start = min(seeds, key=lambda s: objective(s)[0])
    out = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                   options=dict(maxiter=20, maxls=8, ftol=1.e-6))
    return out.x


def covariance(x, params):
    inv_l, t, a, p, nugget = decode(params)
    n = len(x)
    smooth = np.zeros(n * (n - 1) // 2)
    short = np.full_like(smooth, a)
    mu, nu = np.ones(n), np.full(n, a)
    for j, l in enumerate(inv_l):
        q = pdist(x[:, j:j + 1], "cityblock") * l
        smooth += q * q
        q *= t
        short *= 1 - p + p * (1 + q) * np.exp(-q)
        lo, hi = l * (.5 + x[:, j]), l * (.5 - x[:, j])
        mu *= np.sqrt(np.pi / 2) / l * (erf(lo / np.sqrt(2)) + erf(hi / np.sqrt(2)))
        u, v = t * lo, t * hi
        nu *= 1 - p + p / (t * l) * (4 - (2 + u) * np.exp(-u) - (2 + v) * np.exp(-v))
    k = squareform(np.exp(-.5 * smooth) + short)
    k.flat[::n + 1] = 1 + a + nugget
    return k, mu + nu


def sidebands(fit):
    """Moment of X_j times a sine is minus the derivative of the sinc product."""
    cols, means = [], []
    for atom, col in zip(fit.atoms, fit.cols):
        if atom.kind != "wave":
            continue
        t = atom.par / 2
        s = np.sinc(t / np.pi)
        q = np.empty_like(t)
        small = np.abs(t) < .0001
        q[small] = t[small] / 6
        q[~small] = .5 * (s[~small] - np.cos(t[~small])) / t[~small]
        prod = np.prod(np.where(np.eye(len(t), dtype=bool), 1., s), axis=1)
        cols.extend((fit.x * col[:, :1], fit.x * col[:, 1:]))
        means.extend((np.zeros_like(t), q * prod))
    if not cols:
        return None, None
    return np.column_stack(cols), np.concatenate(means)


def modulate(fit, factor, mean, gram, precision_z, moments, gamma):
    """Ridge regression in the orthogonal complement of whitened fixed effects."""
    h, mu = sidebands(fit)
    if h is None:
        return 0.
    coeff = positive_solve(gram, precision_z.T @ h)
    a = h - fit.z @ coeff
    wa = cho_solve(factor, a, check_finite=False)
    r = fit.residual - fit.z @ gamma
    rhs = wa.T @ r
    mat = a.T @ wa
    s, u = np.linalg.eigh(.5 * (mat + mat.T))
    s = np.maximum(s, 0.)
    proj = u.T @ rhs
    # Include lambda=infinity, i.e. no modulation. Use a coarse log grid
    # to avoid extreme amplification near a spectral zero.
    penalties = np.r_[np.inf, max(s.max(), 1.e-12) * np.logspace(1., -5., 17)]
    inv = 1. / (s[:, None] + penalties)
    df = s @ inv
    rss = r @ cho_solve(factor, r, check_finite=False)
    rss = rss - proj**2 @ (2 * inv - s[:, None] * inv**2)
    gcv = rss / (len(r) - len(gamma) - df)**2
    shrink = inv[:, np.argmin(gcv)]
    remaining = mu - moments @ coeff - mean @ wa
    return float(remaining @ (u @ (proj * shrink)))


def posterior(x, r, base, joint=None):
    """Mean correction to a control, exact on a low-degree polynomial space."""
    if np.std(r) < 1.e-11:
        return 0. if joint is None else (0., 0., 0.)
    params = fit_hyper(x[:288], r[:288])
    k, mean = covariance(x, params)
    factor = cho_factor(k, check_finite=False, overwrite_a=True)
    w = cho_solve(factor, base, check_finite=False)
    beta = positive_solve(base.T @ w, w.T @ r)
    correction = mean @ cho_solve(factor, r - base @ beta, check_finite=False)
    ordinary = float(beta[0] + correction)
    if joint is None:
        return ordinary
    # Conditional on the fitted directions, integrate the nonlinear columns
    # as extra fixed effects. Reuse the same covariance factor and base solve.
    z = joint.z
    m = base.shape[1]
    if z.shape[1] == m:
        return ordinary, ordinary, ordinary
    more = cho_solve(factor, z[:, m:], check_finite=False)
    precision_z = np.column_stack((w, more))
    normal = z.T @ precision_z
    normal.flat[::len(normal) + 1] += 1.e-12 * np.maximum(1., np.diag(normal))
    gamma = positive_solve(normal, precision_z.T @ r)
    moments = np.concatenate([a.mean() for a in joint.atoms])
    value = gamma[0] + moments @ gamma[m:]
    value += mean @ cho_solve(factor, r - z @ gamma, check_finite=False)
    mu = np.r_[1., np.zeros(m - 1), moments]
    extra = modulate(joint, factor, mean, normal, precision_z, mu, gamma)
    return ordinary, float(value), float(value + extra)
