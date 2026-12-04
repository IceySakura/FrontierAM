"""Bayesian quadrature on [0,1]^d with a product-ANOVA kernel K(x,y) = prod_i (1 + theta_i k_i(x_i, y_i)).

k_i is a 1D Matern kernel (lengthscale ell_i) optionally augmented by singular features psi_s(x_i) psi_s(y_i)
(kinks / steps at detected locations on axis i).  Kernel means are closed form, hyperparameters by maximum
(profiled) marginal likelihood with analytic gradients on a subset of the data."""
import math
import time

import numpy as np
import scipy.linalg as sl
from scipy.optimize import minimize
from scipy.special import erf

GLX, GLW = np.polynomial.legendre.leggauss(64)
GLX = 0.5 * (GLX + 1.0)
GLW = 0.5 * GLW


def matern(t, ell, nu):
    """k(t) and dk/dlog(ell) for t = |x - y| >= 0."""
    if nu == 0.5:
        u = t / ell
        e = np.exp(-u)
        return e, u * e
    if nu == 1.5:
        u = math.sqrt(3.0) * t / ell
        e = np.exp(-u)
        return (1.0 + u) * e, u * u * e
    if nu == 2.5:
        u = math.sqrt(5.0) * t / ell
        e = np.exp(-u)
        return (1.0 + u + u * u / 3.0) * e, (u * u / 3.0) * (1.0 + u) * e
    if nu == 3.5:
        u = math.sqrt(7.0) * t / ell
        e = np.exp(-u)
        k = (1.0 + u + 0.4 * u * u + u ** 3 / 15.0) * e
        dk = (u * u / 15.0) * (3.0 + 3.0 * u + u * u) * e
        return k, dk
    # gaussian
    u = t / ell
    e = np.exp(-0.5 * u * u)
    return e, u * u * e


def matern_G(a, ell, nu):
    """G(a) = int_0^a k(t) dt."""
    if nu == 0.5:
        return ell * (1.0 - np.exp(-a / ell))
    if nu == 1.5:
        c = math.sqrt(3.0) / ell
        ca = c * a
        return (2.0 - (2.0 + ca) * np.exp(-ca)) / c
    if nu == 2.5:
        c = math.sqrt(5.0) / ell
        ca = c * a
        return (8.0 - (8.0 + 5.0 * ca + ca * ca) * np.exp(-ca)) / (3.0 * c)
    if nu == 3.5:
        c = math.sqrt(7.0) / ell
        ca = c * a
        e = np.exp(-ca)
        # int_0^a t^n e^{-ct} = n!/c^{n+1} (1 - e^{-ca} sum_{k<=n} (ca)^k/k!)
        def I(n):
            s = sum(ca ** k / math.factorial(k) for k in range(n + 1))
            return math.factorial(n) / c ** (n + 1) * (1.0 - e * s)
        return I(0) + c * I(1) + 0.4 * c * c * I(2) + c ** 3 / 15.0 * I(3)
    return ell * math.sqrt(math.pi / 2.0) * erf(a / (ell * math.sqrt(2.0)))


class Axis:
    """1D kernel on one axis: Matern + singular features."""

    def __init__(self, nu, feats=()):
        self.nu = nu
        self.feats = list(feats)  # list of (kind, s, scale): kind 'kink' -> (x-s)_+, 'step' -> 1[x>s]

    def psi(self, x):
        cols = []
        for kind, s, sc in self.feats:
            if kind == 'kink':
                cols.append(np.maximum(x - s, 0.0) * sc)
            elif kind == 'kinkl':
                cols.append(np.maximum(s - x, 0.0) * sc)
            else:
                cols.append((x > s) * sc)
        return np.stack(cols, 1) if cols else np.zeros((len(x), 0))

    def psi_int(self):
        out = []
        for kind, s, sc in self.feats:
            if kind == 'kink':
                out.append(0.5 * (1 - s) ** 2 * sc)
            elif kind == 'kinkl':
                out.append(0.5 * s * s * sc)
            else:
                out.append((1 - s) * sc)
        return np.asarray(out)


class ProductBQ:
    """K(x,y) = prod_i (1 + theta_i k_i(x_i,y_i)) / (1 + theta_i); GLS mean on columns of F (constant + features)."""

    def __init__(self, d, nu=2.5, axes=None, feat_fn=None, feat_int=None):
        self.d = d
        self.nu = nu
        self.axes = axes if axes is not None else [Axis(nu) for _ in range(d)]
        self.feat_fn = feat_fn          # X -> (n, p) extra mean features (oblique ridge features)
        self.feat_int = feat_int        # (p,) exact integrals
        self.tau = np.ones(d)

    def F(self, X):
        one = np.ones((len(X), 1))
        if self.feat_fn is None:
            return one
        return np.concatenate([one, self.feat_fn(X)], 1)

    def Fint(self):
        if self.feat_fn is None:
            return np.ones(1)
        return np.concatenate([[1.0], self.feat_int])

    def _k_axis(self, i, X, Y, ell, tau):
        t = np.abs(X[:, i][:, None] - Y[:, i][None, :])
        k, dk = matern(t, ell, self.axes[i].nu)
        if self.axes[i].feats:
            PX = self.axes[i].psi(X[:, i])
            PY = self.axes[i].psi(Y[:, i]) if Y is not X else PX
            k = k + tau * (PX @ PY.T)
        return k, dk

    def kernel(self, X, Y, p, grad=False):
        ell, th, tau = p['ell'], p['theta'], p['tau']
        K = np.ones((len(X), len(Y)))
        parts = []
        for i in range(self.d):
            k, dk = self._k_axis(i, X, Y, ell[i], tau[i])
            f = (1.0 + th[i] * k) / (1.0 + th[i])
            K *= f
            if grad:
                parts.append((k, dk, f))
        return (K, parts) if grad else K

    def kmean(self, Y, p):
        ell, th, tau = p['ell'], p['theta'], p['tau']
        z = np.ones(len(Y))
        zz = 1.0
        for i in range(self.d):
            ax = self.axes[i]
            y = Y[:, i]
            m = matern_G(y, ell[i], ax.nu) + matern_G(1.0 - y, ell[i], ax.nu)
            mm = float(GLW @ (matern_G(GLX, ell[i], ax.nu) + matern_G(1.0 - GLX, ell[i], ax.nu)))
            if ax.feats:
                pi = ax.psi_int()
                m = m + tau[i] * (ax.psi(y) @ pi)
                mm += tau[i] * float(pi @ pi)
            z *= (1.0 + th[i] * m) / (1.0 + th[i])
            zz *= (1.0 + th[i] * mm) / (1.0 + th[i])
        return z, zz

    def unpack(self, v):
        d = self.d
        return {'ell': np.exp(v[:d]), 'theta': np.exp(v[d:2 * d]), 'tau': self.tau, 'eta': math.exp(v[2 * d])}

    def _gls(self, c, Fm, y):
        KiF = sl.cho_solve(c, Fm, check_finite=False)
        Kiy = sl.cho_solve(c, y, check_finite=False)
        A = Fm.T @ KiF
        A[np.diag_indices_from(A)] += 1e-12 * np.trace(A) / len(A)
        beta = np.linalg.solve(A, Fm.T @ Kiy)
        a = Kiy - KiF @ beta
        return beta, a

    def nll(self, v, X, y, Fm):
        dl = getattr(self, 'deadline', None)
        if dl is not None and time.monotonic() > dl:
            raise TimeoutError('fit deadline')
        p = self.unpack(v)
        n = len(X)
        try:
            K, parts = self.kernel(X, X, p, grad=True)
            K0 = K.copy()
            K[np.diag_indices(n)] += p['eta']
            c = sl.cho_factor(K, lower=True, check_finite=False)
            beta, a = self._gls(c, Fm, y)
        except Exception:
            return 1e10, np.zeros_like(v)
        r = y - Fm @ beta
        q = max(float(r @ a), 1e-300)
        logdet = 2.0 * np.sum(np.log(np.diag(c[0])))
        f = 0.5 * n * math.log(q / n) + 0.5 * logdet
        if not np.isfinite(f):
            return 1e10, np.zeros_like(v)
        W = sl.cho_solve(c, np.eye(n), check_finite=False)
        M = (n / q) * np.outer(a, a) - W
        g = np.zeros_like(v)
        for i, (k, dk, fac) in enumerate(parts):
            th = p['theta'][i]
            R = K0 / fac
            g[i] = -0.5 * np.sum(M * (R * (th * dk / (1.0 + th))))
            g[self.d + i] = -0.5 * np.sum(M * (K0 * (th * k / (1.0 + th * k) - th / (1.0 + th))))
        g[2 * self.d] = -0.5 * np.trace(M) * p['eta']
        return f, g

    def fit(self, X, y, v0=None, maxiter=60, bounds=None):
        d = self.d
        if v0 is None:
            v0 = np.concatenate([np.full(d, math.log(0.3)), np.full(d, math.log(1.0)), [math.log(1e-7)]])
        if bounds is None:
            bounds = [(math.log(0.02), math.log(5.0))] * d + [(math.log(1e-4), math.log(1e3))] * d + \
                     [(math.log(1e-12), math.log(1e-2))]
        Fm = self.F(X)
        self.v = v0
        best = [np.inf, v0]

        def fun(v):
            f, g = self.nll(v, X, y, Fm)
            if f < best[0]:
                best[0], best[1] = f, v.copy()
            return f, g
        try:
            res = minimize(fun, v0, jac=True, method='L-BFGS-B', bounds=bounds, options={'maxiter': maxiter})
            self.v = res.x if res.fun <= best[0] else best[1]
        except TimeoutError:
            self.v = best[1]
        return best[0]

    def integrate(self, X, y, v=None):
        p = self.unpack(self.v if v is None else v)
        n = len(X)
        K = self.kernel(X, X, p)
        K[np.diag_indices(n)] += p['eta']
        c = sl.cho_factor(K, lower=True, check_finite=False)
        Fm = self.F(X)
        beta, a = self._gls(c, Fm, y)
        z, zz = self.kmean(X, p)
        est = float(self.Fint() @ beta + z @ a)
        self.beta = beta
        return est, 0.0
