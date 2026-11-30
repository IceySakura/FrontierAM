"""Quadrature utilities: Gauss rules for the standard normal weight restricted to intervals, normal moments."""
import numpy as np
from scipy.special import ndtr, ndtri, log_ndtr

SQ2PI = np.sqrt(2.0 * np.pi)
_GL_CACHE = {}


def phi(t):
    return np.exp(-0.5 * t * t) / SQ2PI


def gl_nodes(k):
    if k not in _GL_CACHE:
        _GL_CACHE[k] = np.polynomial.legendre.leggauss(k)
    return _GL_CACHE[k]


def normal_mass(a, b):
    """P(a < Z < b) computed stably."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    # use the tail that is more accurate
    upper = ndtr(-a) - ndtr(-b)
    lower = ndtr(b) - ndtr(a)
    return np.where(a > 0, upper, lower)


def gauss_rule_interval(a, b, m, K=96, tmax=9.0):
    """m-point Gauss rule for weight phi(t) on [a_i, b_i] (vectorised over i).

    Returns nodes (n, m) and weights (n, m) with sum_j w_ij g(t_ij) ~ int_{a_i}^{b_i} g(t) phi(t) dt.
    Infinite ends are cut at +-tmax (mass beyond is < 1e-18).  Built by the Stieltjes procedure on a
    K-point Gauss-Legendre discretisation of the interval, then Golub-Welsch.
    """
    a = np.atleast_1d(np.asarray(a, float)).copy()
    b = np.atleast_1d(np.asarray(b, float)).copy()
    a = np.clip(np.nan_to_num(a, nan=0.0), -tmax, tmax); b = np.clip(np.nan_to_num(b, nan=0.0), -tmax, tmax)
    n = a.size
    # rows without usable mass are computed on a dummy interval and get zero weight at the end
    bad_rows = ~(b - a > 1e-13) | ~(normal_mass(a, b) > 1e-300)
    a = np.where(bad_rows, 0.0, a); b = np.where(bad_rows, 1.0, b)
    x, w = gl_nodes(K)
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    T = mid[:, None] + half[:, None] * x[None, :]          # (n, K)
    W = half[:, None] * w[None, :] * phi(T)               # (n, K)
    mass = W.sum(axis=1)
    good = mass > 1e-300
    # Stieltjes / Lanczos with discrete inner product
    alpha = np.zeros((n, m)); beta = np.zeros((n, m))
    p_prev = np.zeros_like(T)
    p = np.ones_like(T)
    nrm_prev = np.ones(n)
    nrm = (W * p * p).sum(axis=1)
    nrm = np.where(nrm > 0, nrm, 1.0)
    for j in range(m):
        alpha[:, j] = (W * T * p * p).sum(axis=1) / nrm
        if j == m - 1:
            break
        p_next = (T - alpha[:, j:j + 1]) * p - (beta[:, j:j + 1] if j > 0 else 0.0) * p_prev
        nrm_next = (W * p_next * p_next).sum(axis=1)
        beta[:, j + 1] = np.where(nrm > 0, nrm_next / nrm, 0.0)
        # rescale to avoid overflow
        s = np.sqrt(np.maximum(nrm_next, 1e-300))
        p_prev = p / s[:, None]
        p = p_next / s[:, None]
        nrm_prev = nrm / (s * s)
        nrm = nrm_next / (s * s)
        nrm = np.where(nrm > 0, nrm, 1.0)
        # after rescale, beta relation must use rescaled p_prev: beta computed already from unscaled norms
    J = np.zeros((n, m, m))
    idx = np.arange(m)
    J[:, idx, idx] = alpha
    off = np.sqrt(np.maximum(beta[:, 1:], 0.0))
    J[:, idx[:-1], idx[1:]] = off
    J[:, idx[1:], idx[:-1]] = off
    J = np.nan_to_num(J, nan=0.0, posinf=0.0, neginf=0.0)
    evals, evecs = np.linalg.eigh(J)
    nodes = evals
    weights = mass[:, None] * evecs[:, 0, :] ** 2
    # degenerate intervals: put all mass at midpoint
    bad = ~good | (half <= 1e-14) | bad_rows | ~np.isfinite(weights).all(axis=1) | ~np.isfinite(nodes).all(axis=1)
    if np.any(bad):
        nodes[bad] = mid[bad][:, None]
        weights[bad] = 0.0
        keep = good & ~bad_rows & np.isfinite(mass)
        weights[bad, 0] = np.where(keep[bad], mass[bad], 0.0)
    return nodes, weights


def hermite_rule(m):
    x, w = np.polynomial.hermite_e.hermegauss(m)
    return x, w / w.sum()
