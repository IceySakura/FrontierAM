"""Integrable continuous dictionaries on the centred unit cube.

The analytic control is the mean of a fitted model, not a reconstructed
right-hand side. All nonlinear features can be combined on the same points.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import factorial

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import erf, expit


def trend(x):
    """Orthonormal polynomial trend of degree <= 2, mean (1,0,...,0)."""
    i, j = np.triu_indices(x.shape[1], k=1)
    return np.column_stack((np.ones(len(x)), np.sqrt(12) * x,
                            np.sqrt(180) * (x * x - 1 / 12), 12 * x[:, i] * x[:, j]))


def truncated_mean(w, offset, power):
    """E[(w·X + offset)_+^power], X uniform on [-.5,.5]^d.

    For power=0 this means P(w·X + offset > 0). Repeated integration
    gives a mixed finite difference of a truncated power. Decimal avoids
    catastrophic cancellation when most direction cosines are tiny.
    """
    w = np.abs(w)
    widths = w[w > 1e-14]
    if not len(widths):
        return max(0., offset) if power else float(offset > 0)
    with localcontext() as ctx:
        ctx.prec = 40 + sum(max(0, -int(np.log10(t))) for t in widths)
        a = [Decimal.from_float(float(t)) for t in widths]
        b = Decimal.from_float(float(offset)) + sum(a) / 2
        k = len(a) + power
        scale = Decimal(factorial(k))
        terms = [(b, 1)]
        for t in a:
            scale *= t
            terms += [(x - t, -sign) for x, sign in terms if x > t]
        return float(sum(sign * x**k for x, sign in terms if x > 0) / scale)


@dataclass
class Atom:
    kind: str
    par: np.ndarray

    def updated(self, delta):
        p = self.par + delta
        if self.kind in ("hinge", "jump"):
            p /= max(np.linalg.norm(p[:-1]), 1e-8)
            p[-1] = np.clip(p[-1], -1., 1.)
        if self.kind == "local":
            c, log_l = np.split(p, 2)
            np.clip(c, -.65, .65, out=c)
            np.clip(log_l, -4.3, 1.6, out=log_l)
        return Atom(self.kind, p)

    def column(self, x, sharpness=np.inf):
        p = self.par
        if self.kind == "wave":
            t = x @ p
            return np.column_stack((np.cos(t), np.sin(t)))
        if self.kind == "local":
            c, log_l = np.split(p, 2)
            delta = (x - c) * np.exp(-log_l)
            return np.exp(-.5 * np.einsum("ij,ij->i", delta, delta))[:, None]
        t = (x @ p[:-1] + p[-1])[:, None]
        if self.kind == "hinge":
            return np.maximum(t, 0.)
        if np.isinf(sharpness):
            return (t > 0).astype(float)
        return expit(t * sharpness)

    def jacobian(self, x, col, coeff, sharpness):
        if self.kind == "wave":
            return x * (coeff[1] * col[:, :1] - coeff[0] * col[:, 1:])
        if self.kind == "local":
            c, log_l = np.split(self.par, 2)
            delta = x - c
            dc = (coeff[0] * col * delta) * np.exp(-2 * log_l)
            return np.column_stack((dc, dc * delta))
        if self.kind == "hinge":
            a = coeff[0] * (col > 0)
        elif np.isinf(sharpness):
            return np.zeros((len(x), x.shape[1] + 1))
        else:
            a = coeff[0] * sharpness * col * (1 - col)
        return np.column_stack((a * x, a))

    def mean(self):
        if self.kind == "wave":
            return [np.prod(np.sinc(self.par / (2 * np.pi))), 0.]
        if self.kind == "local":
            c, log_l = np.split(self.par, 2)
            ell = np.exp(log_l)
            scale = np.sqrt(2) * ell
            return [np.prod(np.sqrt(np.pi / 2) * ell *
                            (erf((.5 - c) / scale) + erf((.5 + c) / scale)))]
        return [truncated_mean(self.par[:-1], self.par[-1], int(self.kind == "hinge"))]


def positive_solve(a, b):
    try:
        return cho_solve(cho_factor(a, check_finite=False), b, check_finite=False)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(a, b, rcond=1e-13)[0]


class Fit:
    """Eliminate every linear coefficient before each nonlinear iteration."""

    def __init__(self, x, y, base, atoms, sharpness=np.inf):
        self.x, self.y, self.base = x, y, base
        self.atoms, self.sharpness = atoms, sharpness
        self.cols = [a.column(x, sharpness) for a in atoms]
        z = self.z = np.column_stack([base] + self.cols)
        h = self.h = z.T @ z
        h.flat[::len(h) + 1] += 3.e-13 * len(x)
        beta = self.beta = positive_solve(h, z.T @ y)
        r = self.residual = y - z @ beta
        self.rss = r @ r

    def predict(self, x):
        return np.column_stack([trend(x)] + [a.column(x) for a in self.atoms]) @ self.beta

    def integral(self):
        mu = np.zeros(self.base.shape[1])
        mu[0] = 1.
        return np.concatenate([mu] + [a.mean() for a in self.atoms]) @ self.beta

    def jacobian(self):
        blocks, k = [], self.base.shape[1]
        for atom, col in zip(self.atoms, self.cols):
            sl = slice(k, k + col.shape[1])
            blocks.append(atom.jacobian(self.x, col, self.beta[sl], self.sharpness))
            k = sl.stop
        return np.column_stack(blocks)

    def refine(self, iterations, damping=.003):
        """Damped variable-projection Gauss–Newton (projected Jacobian)."""
        best = self
        if not self.atoms:
            return best
        sizes = np.cumsum([len(a.par) for a in self.atoms])[:-1]
        for _ in range(iterations):
            jac = best.jacobian()
            cross = best.z.T @ jac
            gram = jac.T @ jac - cross.T @ positive_solve(best.h, cross)
            rhs = jac.T @ best.residual
            scales = np.maximum(np.diag(gram), 1.e-13 * len(self.y))
            old = best.rss
            for _ in range(4):
                lhs = gram.copy()
                lhs.flat[::len(lhs) + 1] += damping * scales + 1.e-15
                step = positive_solve(lhs, rhs)
                trial = [a.updated(s) for a, s in zip(best.atoms, np.split(step, sizes))]
                fit = Fit(self.x, self.y, self.base, trial, self.sharpness)
                if fit.rss < old:
                    best, damping = fit, max(1.e-8, damping * .28)
                    break
                damping *= 6.
            if old - best.rss < 1.e-7 * old + 1.e-23:
                break
        return best
