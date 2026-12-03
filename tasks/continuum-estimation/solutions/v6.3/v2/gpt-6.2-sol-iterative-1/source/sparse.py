"""Low-dimensional expansions whose order parameters can be solved directly."""

import math

import numpy as np
from scipy.optimize import brentq, least_squares


def order_density(p):
    return np.exp(-.5 * (np.log(p / 1.6) / .88) ** 2) / (2.17 * p)


def find_pairs(obs):
    def matrix(p):
        return (np.diff(obs.pow(p), axis=1) @ obs.whiten.T).T

    def fit(q):
        p, gap = np.exp(q)
        g = matrix([p, p + gap])
        c = np.linalg.lstsq(g, obs.data, rcond=1e-12)[0]
        return g @ c - obs.data

    pp = np.geomspace(.07, 9., 25)
    dd = np.geomspace(.11, 8.5, 23)
    p, d = [a.ravel() for a in np.meshgrid(pp, dd, indexing="ij")]
    base = obs.pow(np.stack([p, p + d], axis=1))
    g = np.diff(base, axis=-1) @ obs.whiten.T
    a = g[:, 0, :]
    b = g[:, 1, :]
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    b = b - np.einsum("ij,ij->i", a, b)[:, None] * a
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
    residual = obs.data - (a * (a @ obs.data)[:, None] + b * (b @ obs.data)[:, None])
    rank = np.argsort(np.einsum("ij,ij->i", residual, residual))
    lower = np.log([.0399, .058])
    upper = np.log([12., 12.])
    roots = []
    norm = np.linalg.norm(obs.data)
    tol = max(2e-9 * norm, 4. * np.linalg.norm(obs.extra[:, :-1]))
    for j in rank[:6]:
        start = np.log([p[j], d[j]])
        res = least_squares(fit, start, bounds=(lower, upper),
                            xtol=9e-13, ftol=9e-13, gtol=1e-14 * max(1e-4, norm),
                            max_nfev=86)
        if np.linalg.norm(res.fun) <= tol:
            v, d = np.exp(res.x)
            roots.append((v, v+d))
            # A nondegenerate sum of two powers on five distinct points is unique.
            break
    return roots


def factor(obs, base, deriv, tail):
    g = obs.whiten @ np.diff(base, axis=1).T
    c = np.linalg.lstsq(g, obs.data, rcond=2e-13)[0]
    dbase = np.einsum("pkn,k->pn", deriv, c)
    j = np.column_stack((g, obs.whiten @ np.diff(dbase, axis=1).T))
    status, logdet = np.linalg.slogdet(j)
    if not status:
        return None
    mu = base[:, 0] @ c
    try:
        # Local differential of the extrapolation, including the fitted orders.
        jac = np.linalg.solve(j.T, np.r_[base[:, 0], dbase[:, 0]])
    except np.linalg.LinAlgError:
        return None
    propagated = tail[:, 0] - (np.diff(tail, axis=1) @ obs.whiten.T) @ jac
    rounding = np.linalg.norm(obs.extra[:, -1] - obs.extra[:, :-1] @ jac)
    if not np.isfinite(mu + logdet + rounding) or abs(mu) > 100. or rounding > .002:
        return None
    return mu, c, logdet, propagated, rounding


def add_solution(obs, label, bases, slopes, tail, intensity, shape_mass, ztail=1.):
    if shape_mass <= 0:
        return
    f = factor(obs, bases, slopes, tail)
    if f is None:
        return
    mu, amps, logdet, prop, rounding = f
    k = len(amps)
    logratio = (math.lgamma(k / 2) - math.lgamma(obs.m / 2) +
                (obs.m - k) / 2 * math.log(math.pi))
    rows = []
    for widths, weight in intensity:
        v = np.asarray(widths)
        norm = np.linalg.norm(amps / v)
        if norm <= 0 or norm > 2e4:
            continue
        lw = logratio + math.log(weight * shape_mass) - logdet - k * math.log(norm) - np.log(v).sum()
        residual = np.linalg.norm(prop) * norm * v[-1] * ztail
        base_spread = np.hypot(obs.floor, rounding * min(16., norm))
        # Most of the mass allows omitted terms. A small fraction represents
        # very sparse expansions, with a substantially smaller remainder.
        for strength, frac in [(1., .72), (.14, .23), (.006, .05)]:
            b = np.hypot(base_spread, residual * strength)
            rows.append((mu, b, lw + math.log(frac)))
    if rows:
        obs.parts.setdefault(label, []).append(np.asarray(rows))


def two_free(obs, mass):
    if obs.m != 4 or mass <= 0:
        return
    for p, q in find_pairs(obs):
        base = obs.pow([p, q])
        slopes = np.zeros((2, 2, obs.n))
        slopes[0, 0] = base[0] * obs.lz
        slopes[1, 1] = base[1] * obs.lz
        # The order gap has broad support; gaps much larger than the typical
        # separation of leading terms are possible, but receive less weight.
        gap = q-p
        gap_density = np.exp(-.5*(np.log(gap/1.15)/.84)**2)/(2.09*gap)
        tail = obs.pow([q + .7, q + 1.7, q + 3]) * np.array([.2, .13, .06])[:, None]
        add_solution(obs, "sparse-pair", base, slopes, tail,
                     [([1., w], wt) for w, wt in [(.03, .11), (.1, .23), (.3, .34), (.9, .32)]],
                     mass * order_density(p) * gap_density)


def one_free(obs, mass):
    if mass <= 0:
        return
    m = obs.m
    if m not in (3, 4):
        return
    p = np.r_[np.geomspace(.06, .4, 16)[:-1], np.linspace(.4, 4, 104)[:-1],
              np.linspace(4., 7., 63)[:-1], np.linspace(7, 12., 34)]
    linear = [(.5, .07), (.75, .09), (1., .22), (1.4, .12), (2., .18),
              (2.7, .11), (3.7, .065), (5.0, .035)]
    settings = [(d * np.arange(m-1, dtype=float), wt) for d, wt in linear]
    if m == 3:
        settings.append((np.array([0., 0.]), .12))
    if m == 4:
        settings.extend([(np.array([0., 0., d]), wt)
                         for d, wt in [(1., .075), (2., .065), (3., .025)]])
        settings.extend([(np.array([0., d, e]), wt) for d, e, wt in [
            (1., 3., .04), (.85, 3., .035), (1., 4., .04),
            (2., 3., .05), (.45, 1., .04), (.65, 1.9, .035), (1., 1., .065)
        ]])
    norm = sum(w for _, w in settings)
    for steps, weight in settings:
        islog = np.r_[False, np.diff(steps) == 0]

        def make(pp):
            base = obs.pow(np.asarray(pp)[..., None] + steps)
            base[..., islog, :] *= obs.lz
            return base

        def det(pp):
            g = np.diff(make(pp), axis=-1) @ obs.whiten.T
            gg = np.broadcast_to(obs.data, (*g.shape[:-2], 1, m))
            return np.linalg.det(np.concatenate((g, gg), axis=-2))

        f = det(p)
        edges = np.flatnonzero(f[1:] * f[:-1] < 0)
        for i in edges:
            alpha = brentq(det, p[i], p[i+1], xtol=3e-14)
            b = make(alpha)
            tail = obs.pow(alpha + steps[-1] + np.array([.7, 1.5, 2.8]))
            tail *= np.array([.24, .15, .075])[:, None]
            intensity = []
            for q, w in [(.048, .11), (.13, .27), (.32, .36), (.7, .26)]:
                widths = q ** np.arange(m-1, dtype=float)
                if islog[1]:
                    widths[1] = .65
                    widths[-1] = .65 if m == 3 else q
                intensity.append((widths, w))
            add_solution(obs, "sparse-stride", b, (b * obs.lz)[None, ...], tail,
                         intensity, mass * weight / norm * order_density(alpha))
