"""Separable kernels and their exact integrals on the unit interval."""
import numpy as np
from scipy.special import erf


def one_integrals(x, ell, kind):
    a = (np.sqrt(5.0) if kind == "m52" else np.sqrt(3.0)) / ell
    if kind == "rbf":
        t = 1.0 / (np.sqrt(2.0) * ell)
        q = ell * np.sqrt(np.pi / 2.0) * (erf(x * t) + erf((1 - x) * t))
        qq = 2 * (ell * np.sqrt(np.pi / 2) * erf(t)
                  - ell * ell * (-np.expm1(-t * t)))
    elif kind == "m52":
        def f(z):
            r = a * z
            return (8 * (-np.expm1(-r)) - (5 * r + r * r) * np.exp(-r)) / (3 * a)
        q = f(x) + f(1 - x)
        qq = 2 * (8 / (3 * a) - 5 / (a * a)
                  + np.exp(-a) * (5 / (a * a) + 7 / (3 * a) + 1 / 3))
    else:
        def f(z):
            r = a * z
            return (2 * (-np.expm1(-r)) - r * np.exp(-r)) / a
        q = f(x) + f(1 - x)
        qq = 2 * (2 / a - 3 / (a * a) + np.exp(-a) * (3 / (a * a) + 1 / a))
    return q, qq


def one_kernel(distance, ell, kind):
    if kind == "rbf":
        r = distance / ell
        k = np.exp(-0.5 * r * r)
        dk = k * r * r
    elif kind == "m52":
        r = np.sqrt(5.0) * distance / ell
        ex = np.exp(-r)
        k = (1 + r + r * r / 3) * ex
        dk = (r * r + r * r * r) * ex / 3
    else:
        r = np.sqrt(3.0) * distance / ell
        ex = np.exp(-r)
        k = (1 + r) * ex
        dk = r * r * ex
    return k, dk


def components(x, ell, kind, centered=False, gradient=False):
    out, deriv, ints = [], [], []
    for j in range(x.shape[1]):
        k, dk = one_kernel(np.abs(x[:, None, j] - x[None, :, j]), ell[j], kind)
        q, qq = one_integrals(x[:, j], ell[j], kind)
        if centered:
            h = 1e-4
            qp, qqp = one_integrals(x[:, j], ell[j] * np.exp(h), kind)
            qm, qqm = one_integrals(x[:, j], ell[j] * np.exp(-h), kind)
            dq, dqq = (qp - qm) / (2 * h), (qqp - qqm) / (2 * h)
            k = (k - q[:, None] - q[None, :] + qq) / max(1 - qq, 1e-12)
            if gradient:
                dk = (dk - dq[:, None] - dq[None, :] + dqq + k * dqq) / max(1 - qq, 1e-12)
            q = np.zeros(len(x))
        out.append(k)
        ints.append(q)
        if gradient:
            deriv.append(dk)
    return out, deriv, ints
