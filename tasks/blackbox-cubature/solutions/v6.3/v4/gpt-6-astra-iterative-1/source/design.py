"""Greedy Bayesian quadrature designs conditional on a space-filling pilot."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import expit, roots_legendre, erf, gammaln
from gp import AnovaModel, RadialModel
from kernels import one_kernel, one_integrals


def cross_covariance(model, x, z):
    d = x.shape[1]
    theta = model.theta
    ell = np.exp(theta[:d])
    if isinstance(model, AnovaModel) and model.mode == "anova":
        ts = np.exp(theta[d:2 * d])
        stable = getattr(model, "stable_assembly", True)
        product = np.zeros((len(x), len(z))) if stable else np.ones((len(x), len(z)))
        for j in range(d):
            k, _ = one_kernel(np.abs(x[:, None, j] - z[None, :, j]), ell[j], model.kind)
            qx, qq = one_integrals(x[:, j], ell[j], model.kind)
            qz, _ = one_integrals(z[:, j], ell[j], model.kind)
            k -= qx[:, None]
            k -= qz[None, :]
            k += qq
            k /= max(1 - qq, 1e-12)
            if stable:
                product += ts[j] * k * (1 + product)
            else:
                product *= 1 + ts[j] * k
        return (product / np.expm1(np.log1p(ts).sum()) if stable
                else (product - 1) / (np.prod(1 + ts) - 1))
    mix = expit(theta[d + 1]) if model.mode == "mix" else 0.0
    if isinstance(model, RadialModel):
        r = np.sqrt(5 * cdist(x / ell, z / ell, "sqeuclidean"))
        product = (1 + r + r * r / 3) * np.exp(-r)
    else:
        product = np.ones((len(x), len(z)))
    additive = np.zeros_like(product)
    if not isinstance(model, RadialModel) or mix:
        for j in range(d):
            k, _ = one_kernel(np.abs(x[:, None, j] - z[None, :, j]), ell[j], model.kind)
            additive += k / d
            if not isinstance(model, RadialModel):
                product *= k
    return (1 - mix) * product + mix * additive


def kernel_mean(model, x):
    d = x.shape[1]
    theta = model.theta
    ell = np.exp(theta[:d])
    if isinstance(model, AnovaModel):
        return np.zeros(len(x))
    mix = expit(theta[d + 1]) if model.mode == "mix" else 0.0
    qs = [one_integrals(x[:, j], ell[j], model.kind)[0] for j in range(d)]
    if isinstance(model, RadialModel):
        nodes, weights = roots_legendre(160)
        s = (nodes + 1) * 10.5 - 16
        t = np.exp(s)
        weights *= 10.5 * np.exp(2.5 * s - t - gammaln(2.5))
        qm = np.ones((len(x), len(t)))
        for j in range(d):
            le = ell[j] * np.sqrt(t / 2.5)
            a = 1 / (np.sqrt(2) * le)
            qm *= le * np.sqrt(np.pi / 2) * (erf(x[:, j, None] * a)
                                           + erf((1 - x[:, j, None]) * a))
        q = qm @ weights
    else:
        q = np.prod(qs, axis=0)
    return (1 - mix) * q + mix * np.mean(qs, axis=0)


def select_points(model, fixed, candidates, count):
    k, q, _ = model.matrix(fixed, model.theta)
    factor = cho_factor(k, lower=True, check_finite=False)
    sol = cho_solve(factor, np.column_stack((q, np.ones(len(fixed)))), check_finite=False)
    kx = cross_covariance(model, candidates, fixed)
    transformed = solve_triangular(factor[0], kx.T, lower=True, check_finite=False)
    total = sol[:, 1].sum()
    rem_constant = 1 - kx @ sol[:, 1]
    covariance = kernel_mean(model, candidates) - kx @ sol[:, 0]
    covariance += (1 - sol[:, 0].sum()) / total * rem_constant
    conditional = cross_covariance(model, candidates, candidates)
    noise = np.exp(model.theta[-1] if isinstance(model, AnovaModel) else model.theta[fixed.shape[1]])
    conditional.flat[::len(candidates) + 1] += noise
    conditional -= transformed.T @ transformed
    conditional += np.outer(rem_constant, rem_constant) / total
    conditional = np.asfortranarray(conditional)
    diagonal = np.maximum(conditional.diagonal().copy(), 1e-14)
    vectors = np.zeros((len(candidates), count), order="F")
    chosen = np.zeros(len(candidates), dtype=bool)
    selected = []
    for step in range(count):
        score = covariance * covariance / np.maximum(diagonal, 1e-14)
        score[chosen] = -1
        i = int(np.argmax(score))
        selected.append(i)
        chosen[i] = True
        col = conditional[:, i].copy()
        if step:
            col -= vectors[:, :step] @ vectors[i, :step]
        norm = np.sqrt(max(diagonal[i], 1e-14))
        col /= norm
        vectors[:, step] = col
        coefficient = covariance[i] / norm
        covariance -= col * coefficient
        diagonal = np.maximum(diagonal - col * col, 1e-14)
    return np.asarray(selected)
