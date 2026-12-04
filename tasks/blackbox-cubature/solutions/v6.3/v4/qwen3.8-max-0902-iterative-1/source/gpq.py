"""Gaussian-process (kernel) quadrature on [0,1]^d.

K(x,y) = prod_i k_nu(|x_i - y_i|; ell_i)      (product kernel, ARD length scales)

The posterior-mean integral is available in closed form,

    I_hat = c* + z^T (K + lam I)^{-1} (y - c* 1),   z_j = int_[0,1]^d k(x_j, .) dx

with c* the generalised-least-squares constant prior mean.  lam -> inf degenerates
to the plain QMC mean of y, lam -> 0 to kernel interpolation.
"""
import numpy as np
from scipy.special import erf

_SQRT2 = np.sqrt(2.0)
_SQRT3 = np.sqrt(3.0)
_SQRT5 = np.sqrt(5.0)


def kernel_1d(D, ell, nu=2.5):
    """Matern-type stationary kernel evaluated at distance array D >= 0."""
    if nu == 2.5:
        a = (_SQRT5 / ell) * D
        return (1.0 + a * (1.0 + a / 3.0)) * np.exp(-a)
    if nu == 1.5:
        a = (_SQRT3 / ell) * D
        return (1.0 + a) * np.exp(-a)
    if nu == 0.5:
        return np.exp(-D / ell)
    a = D / ell
    return np.exp(-0.5 * a * a)


def kernel_int_1d(x, ell, nu=2.5):
    """int_0^1 k_nu(|x - t|; ell) dt for a vector of 1-D coordinates x."""
    y = 1.0 - x
    if nu == 2.5:
        b = _SQRT5 / ell

        def F(t):
            bt = b * t
            return (8.0 / 3.0 - np.exp(-bt) * (8.0 / 3.0 + bt * (5.0 / 3.0 + bt / 3.0))) / b

        return F(x) + F(y)
    if nu == 1.5:
        a = _SQRT3 / ell
        return (4.0 - np.exp(-a * x) * (2.0 + a * x) - np.exp(-a * y) * (2.0 + a * y)) / a
    if nu == 0.5:
        a = 1.0 / ell
        return (2.0 - np.exp(-a * x) - np.exp(-a * y)) / a
    s = ell * _SQRT2
    return ell * np.sqrt(np.pi / 2.0) * (erf(y / s) + erf(x / s))


def dists(X):
    """List of per-coordinate |x_i - y_i| matrices, reusable across hyper-parameters."""
    return [np.abs(X[:, i][:, None] - X[None, :, i]) for i in range(X.shape[1])]


def kernel_from_dists(Ds, ells, nu=2.5):
    K = np.ones(Ds[0].shape)
    for D, ell in zip(Ds, ells):
        K *= kernel_1d(D, ell, nu)
    return K


def build(X, ells, nu=2.5, want_z=False):
    """Kernel matrix and, optionally, the vector of kernel integrals.

    Coordinates are visited one at a time so the peak memory stays at two n x n
    buffers instead of d of them.
    """
    n = X.shape[0]
    K = np.ones((n, n))
    for i, ell in enumerate(ells):
        D = np.abs(X[:, i][:, None] - X[None, :, i])
        K *= kernel_1d(D, ell, nu)
        del D
    if not want_z:
        return K, None
    z = np.ones(n)
    for i, ell in enumerate(ells):
        z *= kernel_int_1d(X[:, i], ell, nu)
    return K, z


def dlog_kernel_1d(D, ell, nu=2.5):
    """d log k_nu(D; ell) / d log ell, elementwise."""
    if nu == 2.5:
        a = (_SQRT5 / ell) * D
        return a * a * (1.0 + a) / (3.0 + a * (3.0 + a))
    if nu == 1.5:
        a = (_SQRT3 / ell) * D
        return a * a / (1.0 + a)
    if nu == 0.5:
        return D / ell
    a = D / ell
    return a * a
