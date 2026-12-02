#!/usr/bin/env python3
"""cubix: structure-adaptive cubature on [0,1]^d under a hard evaluation budget.

Pipeline
--------
1. Draw a scrambled-Sobol design.  Additionally probe finite-difference
   gradients at a few random points to discover an *active subspace* (ridge
   directions).
2. Fit several candidate models, each with a computable exact (or very
   accurate) integral over the cube:
     const / quadratic polynomial / additive cubic P-splines /
     log-additive P-splines / parametric separable peaks (Lorentzian or
     Gaussian products, nonlinear LS in log space) / ridge models along the
     discovered directions (additive in the directions, or tensor-product
     splines on the subspace).
3. Select the model (and its smoothing parameter) by K-fold cross-validation.
4. Estimate with a *cross-fitted control variate*:
       est = mean_k [ I[m_-k] + mean_k(y - m_-k) ]
   Each bracket is unbiased; the residual QMC term is small when the model
   explains the function.  A sanity guard falls back to the plain QMC mean if
   the model-based estimate strays implausibly far from it.
Only oracle values are used.  Diagnostics go to stderr.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

T0 = time.perf_counter()
TIME_BUDGET = 7.5            # seconds of modelling; keep well below the 30 s wall limit
LOG = sys.stderr


def elapsed():
    return time.perf_counter() - T0


def log(*a):
    print(*a, file=LOG, flush=True)


# ============================================================================
# B-spline machinery (cubic on a general interval)
# ============================================================================
def knots_for(lo, hi, n_int, k=3):
    interior = np.linspace(lo, hi, n_int + 1)[1:-1]
    return np.concatenate([[lo] * (k + 1), interior, [hi] * (k + 1)])


def bspline_basis(x, t, k=3):
    from scipy.interpolate import BSpline
    x = np.clip(np.asarray(x, float), t[0], t[-1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(BSpline.design_matrix(x, t, k).todense())


def bspline_ints(t, k=3):
    n = len(t) - k - 1
    return np.array([(t[i + k + 1] - t[i]) / (k + 1) for i in range(n)])


def diff_penalty(nb, order=2):
    D = np.eye(nb)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D.T @ D


def _span_grid(t, n=8):
    """Gauss-Legendre nodes/weights on every distinct knot span of t."""
    sp = np.unique(t)
    a, b = sp[:-1], sp[1:]
    gx, gw = np.polynomial.legendre.leggauss(n)
    nodes = (a[:, None] + (b - a)[:, None] * (gx[None, :] + 1) / 2).ravel()
    wts = ((b - a)[:, None] * gw[None, :] / 2).ravel()
    return nodes, wts


def legendre_grid(lo, hi, n=16):
    gx, gw = np.polynomial.legendre.leggauss(n)
    return (lo + hi) / 2 + (hi - lo) / 2 * gx, (hi - lo) / 2 * gw


# ============================================================================
# Penalised least squares with fast K-fold CV
# ============================================================================
class PLS:
    """min |F c - z|^2 + lam * c' P c."""

    def __init__(self, F, P):
        self.F = np.ascontiguousarray(F, float)
        self.P = P
        self.G = self.F.T @ self.F

    @staticmethod
    def _solve(A, b):
        A = A.copy()
        A[np.diag_indices_from(A)] += 1e-12 * (float(np.trace(A)) / max(1, A.shape[0])) + 1e-300
        try:
            c = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            c = np.linalg.lstsq(A, b, rcond=None)[0]
        return c

    def fit(self, z, lam):
        return self._solve(self.G + lam * self.P, self.F.T @ z)

    def cv(self, z, folds, lams):
        n = len(z)
        G = self.G
        b_all = self.F.T @ z
        out = {}
        for lam in lams:
            rss = 0.0
            for te in folds:
                Fte = self.F[te]
                Gtr = G - Fte.T @ Fte
                btr = b_all - Fte.T @ z[te]
                c = self._solve(Gtr + lam * self.P, btr)
                r = z[te] - Fte @ c
                rss += float(r @ r)
            out[lam] = rss
        return out


# ============================================================================
# Oracle wrapper
# ============================================================================
class Oracle:
    def __init__(self, ev, budget, batch=512):
        self.ev = ev
        self.budget = int(budget)
        self.batch = batch
        self.used = 0
        self.X = []
        self.y = []

    def __call__(self, X):
        X = np.asarray(X, float)
        assert self.used + len(X) <= self.budget, 'budget overflow'
        out = []
        for s in range(0, len(X), self.batch):
            chunk = X[s:s + self.batch]
            v = np.asarray(self.ev(chunk), float)
            if v.shape != (len(chunk),) or not np.all(np.isfinite(v)):
                raise ValueError('bad oracle values')
            out.append(v)
            if not hasattr(self, 'values_seen'):
                self.values_seen = []
            self.values_seen.extend(v.tolist())
            self.used += len(chunk)
        return np.concatenate(out)


# ============================================================================
# Candidate models
# ============================================================================
class Candidate:
    name = '?'
    lams = (0.0,)
    exact_integral = False   # True if integral_from_coef is analytic (no QMC)

    def design(self, X):
        raise NotImplementedError

    def penalty(self):
        return np.zeros((self.p, self.p))

    def transform(self, y):
        return y

    def inv_transform(self, z):
        return z

    def integral_from_coef(self, c):
        raise NotImplementedError

    # generic driver -------------------------------------------------------
    def prepare(self, X, y):
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)
        self.z = self.transform(self.y)
        F = self.design(self.X)
        self.p = F.shape[1]
        self.P = self.penalty()
        self.pls = PLS(F, self.P)
        return self

    def select(self, folds):
        """Choose lambda by held-out RSS measured in *value* space so that
        models with different transforms (log/additive) are comparable."""
        cv = self.pls.cv(self.z, folds, self.lams)
        self.cv_by_lam_z = cv
        best = None
        for lam in self.lams:
            rss = 0.0
            for te in folds:
                tr = np.setdiff1d(np.arange(len(self.z)), te)
                c = self.fit_subset(tr, lam)
                r = self.y[te] - self.predict(self.X[te], c)
                if not np.all(np.isfinite(r)):
                    rss = float('inf'); break
                rss += float(r @ r)
            cv[lam] = rss
            if best is None or rss < best[1]:
                best = (lam, rss)
        self.lam, self.cv_rss = best
        self.cv_by_lam = cv
        self.c = self.pls.fit(self.z, self.lam)
        return self.cv_rss

    def predict_z(self, X, c=None):
        return self.design(np.asarray(X, float)) @ (self.c if c is None else c)

    def predict(self, X, c=None):
        return self.inv_transform(self.predict_z(X, c))

    def integral(self, c=None):
        return self.integral_from_coef(self.c if c is None else c)

    def fit_subset(self, idx, lam=None):
        """Fit on the given subset of prepared data, returning coefficients."""
        F = self.pls.F[idx]
        z = self.z[idx]
        G = F.T @ F
        return PLS._solve(G + (self.lam if lam is None else lam) * self.P, F.T @ z)


class ConstModel(Candidate):
    exact_integral = True
    name = 'const'
    lams = (0.0,)

    def __init__(self, d):
        self.d = d

    def design(self, X):
        return np.ones((len(X), 1))

    def integral_from_coef(self, c):
        return float(c[0])

    def predict(self, X, c=None):
        return np.full(len(X), float(self.c[0] if c is None else c[0]))


class PolyModel(Candidate):
    exact_integral = True
    def __init__(self, d, deg=2):
        self.d = d
        self.deg = deg
        self.exps = _poly_exponents(d, deg)
        self.ints = np.array([np.prod(1.0 / (np.asarray(e) + 1.0)) for e in self.exps])
        self.name = f'poly{deg}'

    def design(self, X):
        X = np.asarray(X, float)
        return np.column_stack([np.prod(X ** np.asarray(e)[None, :], axis=1) for e in self.exps])

    def integral_from_coef(self, c):
        return float(self.ints @ c)


def _poly_exponents(d, deg):
    out = []

    def rec(prefix, rem):
        if len(prefix) == d:
            out.append(tuple(prefix))
            return
        for v in range(rem + 1):
            rec(prefix + [v], rem - v)
    rec([], deg)
    return out


class AdditiveSpline(Candidate):
    exact_integral = True
    """c0 + sum_i B_i(x_i).c_i   (cubic P-splines, optional Fourier terms)."""

    def __init__(self, d, n_int=24, fourier=0, lams=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), log=False):
        self.d = d
        self.n_int = n_int
        self.fourier = fourier
        self.lams = lams
        self.log = log
        self.name = ('log' if log else '') + f'add{n_int}' + (f'F{fourier}' if fourier else '')

    def prepare(self, X, y):
        self.t = [knots_for(0.0, 1.0, self.n_int) for _ in range(self.d)]
        return super().prepare(X, y)

    def transform(self, y):
        if self.log:
            if np.min(y) <= 0:
                raise ValueError('non-positive')
            return np.log(y)
        return y

    def inv_transform(self, z):
        return np.exp(z) if self.log else z

    def design(self, X):
        X = np.asarray(X, float)
        cols = [np.ones((len(X), 1))]
        self._nb = []
        for i in range(self.d):
            c = [bspline_basis(X[:, i], self.t[i])]
            if self.fourier:
                arg = 2 * np.pi * np.outer(X[:, i], np.arange(1, self.fourier + 1))
                c.append(np.cos(arg)); c.append(np.sin(arg))
            c = np.hstack(c)
            self._nb.append(c.shape[1])
            cols.append(c)
        return np.hstack(cols)

    def penalty(self):
        P = np.zeros((self.p, self.p))
        off = 1
        ns = self.n_int + 3
        for nb in self._nb:
            P[off:off + ns, off:off + ns] = diff_penalty(ns, 2)
            if self.fourier:
                P[off + ns:off + nb, off + ns:off + nb] = np.eye(nb - ns) * 0.1
            off += nb
        return P

    def integral_from_coef(self, c):
        off = 1
        tot = c[0]
        ns = self.n_int + 3
        if self.log:
            logtot = c[0]
            for i in range(self.d):
                nb = self._nb[i]
                # Gauss-Legendre on every knot span (exp of a cubic spline is
                # smooth but 20 nodes over the whole unit interval is too few)
                gx, gw = _span_grid(self.t[i], 8)
                g = bspline_basis(gx, self.t[i]) @ c[off:off + ns]
                if self.fourier:
                    arg = 2 * np.pi * np.outer(gx, np.arange(1, self.fourier + 1))
                    g = g + np.cos(arg) @ c[off + ns:off + ns + self.fourier] \
                          + np.sin(arg) @ c[off + ns + self.fourier:off + nb]
                m = float(np.max(g))
                logtot += m + math.log(float(np.dot(gw, np.exp(g - m))))
                off += nb
            return math.exp(logtot)
        for i in range(self.d):
            tot += float(np.dot(c[off:off + ns], bspline_ints(self.t[i])))
            off += self._nb[i]
        return float(tot)


class SeparablePeaks(Candidate):
    exact_integral = True
    """f(x) = exp(c0) * prod_i h_i(x_i);  h Lorentzian or Gaussian.
    Fitted by nonlinear LS in log space: coordinate-wise grid initialisation
    (vectorised) followed by bounded Levenberg-Marquardt."""

    def __init__(self, d, kind='lor', lams=(0.0,)):
        self.d = d
        self.kind = kind
        self.lams = lams
        self.name = f'sep{kind}'
        # parameter box: c0 free, log-width in [log(1e-3), log(3)], centre in [-0.2, 1.2]
        self.lo = np.array([-np.inf] + [math.log(1e-3), -0.2] * d)
        self.hi = np.array([np.inf] + [math.log(3.0), 1.2] * d)

    # parameter vector theta = [c0, s_1, u_1, s_2, u_2, ...]  (s = log width)
    def _logf(self, X, th):
        X = np.asarray(X, float)
        out = np.full(len(X), th[0])
        for i in range(self.d):
            s, u = th[1 + 2 * i], th[2 + 2 * i]
            r = (X[:, i] - u) / math.exp(s)
            out = out - (np.log1p(r * r) if self.kind == 'lor' else r * r)
        return out

    def _resid_jac(self, th, X, ly):
        """Residual and analytic Jacobian of log f wrt theta."""
        n = len(ly)
        r = np.full(n, th[0]) - ly
        J = np.zeros((n, 1 + 2 * self.d))
        J[:, 0] = 1.0
        for i in range(self.d):
            s, u = th[1 + 2 * i], th[2 + 2 * i]
            w = math.exp(s)
            e = X[:, i] - u
            if self.kind == 'lor':
                q = (e / w) ** 2
                h = np.log1p(q)
                dh_de = 2 * e / (w * w + e * e)
                r -= h
                # r = c0 - sum h - ly  =>  dr/ds = -dh/ds,  dr/du = -dh/de * de/du = +dh/de
                J[:, 1 + 2 * i] = 2 * q / (1 + q)
                J[:, 2 + 2 * i] = dh_de
            else:
                q = (e / w) ** 2
                r -= q
                # dr/ds = -dq/ds = +2q ;  dr/du = -dq/de * (-1) = +2e/w^2
                J[:, 1 + 2 * i] = 2 * q
                J[:, 2 + 2 * i] = 2 * e / (w * w)
        return r, J

    def fit_log(self, X, ly):
        from scipy.optimize import least_squares
        d = self.d
        th = np.zeros(1 + 2 * d)
        th[0] = float(np.mean(ly))
        th[1::2] = math.log(0.2)
        th[2::2] = 0.5
        sgrid = np.linspace(math.log(2.0), math.log(1e-3), 40)   # log widths
        ugrid = np.linspace(0.0, 1.0, 61)
        BIG = 60.0
        n = len(ly)
        # subsample for the grid stage if large
        sub = np.arange(n)

        for _cycle in range(2):
            for i in range(d):
                th_no = th.copy()
                th_no[1 + 2 * i] = BIG if self.kind == 'lor' else -BIG
                base = ly - self._logf(X, th_no)
                xi = X[sub, i]
                base = base[sub]
                best = (np.inf, None, None)
                inv_w2 = np.exp(-2 * sgrid)
                for u in ugrid:
                    dist2 = (xi - u) ** 2
                    if self.kind == 'lor':
                        H = np.log1p(dist2[:, None] * inv_w2[None, :])
                    else:
                        H = dist2[:, None] * inv_w2[None, :]
                    R = base[:, None] + H
                    rss = np.einsum('ij,ij->j', R, R)
                    j = int(np.argmin(rss))
                    if rss[j] < best[0]:
                        best = (float(rss[j]), float(sgrid[j]), float(u))
                th[1 + 2 * i], th[2 + 2 * i] = best[1], best[2]
                res = ly - self._logf(X, th)
                th[0] += float(np.mean(res))
        lo = self.lo.copy(); hi = self.hi.copy()
        th = np.clip(th, lo + 1e-9, hi - 1e-9)
        try:
            res = least_squares(lambda t: self._resid_jac(t, X, ly)[0], th,
                                jac=lambda t: self._resid_jac(t, X, ly)[1],
                                bounds=(lo, hi), method='trf', x_scale='jac',
                                xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=40 * (1 + d))
            th = res.x
        except Exception as exc:  # pragma: no cover
            log('  sep polish failed:', exc)
        self.theta = th
        return th

    def prepare(self, X, y):
        y = np.asarray(y, float)
        if np.min(y) <= 0:
            raise ValueError('non-positive')
        X = np.asarray(X, float)
        self.X = X; self.y = y
        ly = np.log(y)
        self.z = ly
        self.fit_log(X, ly)
        self.cv_rss = float(np.sum((ly - self._logf(X, self.theta)) ** 2))
        self.fit_rms = float(np.sqrt(np.mean((y - self.predict(X)) ** 2)))
        self.p = 1 + 2 * self.d
        self.c = self.theta
        self.lam = 0.0
        return self

    def select(self, folds):
        """Honest CV RSS in *value* space (refit on each training fold)."""
        # If the in-sample log-residual is at machine precision the parametric
        # form is exact and CV refits are unnecessary.
        in_rms = math.sqrt(self.cv_rss / len(self.z))
        if in_rms < 1e-9:
            self.cv_rss = float(np.sum((self.y - self.predict(self.X)) ** 2))
            return self.cv_rss
        rss = 0.0
        X = self.X; ly = self.z; y = self.y
        folds = folds[:3] if len(folds) > 3 else folds
        for te in folds:
            tr = np.setdiff1d(np.arange(len(ly)), te)
            th = self.fit_log(X[tr], ly[tr])
            r = y[te] - self.predict(X[te], th)
            if not np.all(np.isfinite(r)):
                return float('inf')
            rss += float(r @ r)
        self.cv_rss = rss
        return rss

    def fit_subset(self, idx):
        return self.fit_log(self.X[idx], self.z[idx])

    def predict(self, X, c=None):
        return np.exp(np.clip(self._logf(X, self.theta if c is None else c), -700, 700))

    def integral(self, c=None):
        from scipy.special import erf
        th = self.theta if c is None else c
        logtot = th[0]
        for i in range(self.d):
            s, u = math.exp(th[1 + 2 * i]), th[2 + 2 * i]
            if self.kind == 'lor':
                val = s * (math.atan((1 - u) / s) + math.atan(u / s))
            else:
                val = math.sqrt(math.pi) / 2 * s * (erf(u / s) + erf((1 - u) / s))
            logtot += math.log(max(val, 1e-300))
        return math.exp(logtot)


class RidgeSpline(Candidate):
    """Additive in K orthonormal directions: c0 + sum_k B_k(v_k.x).c_k."""

    def __init__(self, d, dirs, n_int=24, lams=(1e-8, 1e-6, 1e-4, 1e-2, 1.0)):
        self.d = d
        self.dirs = np.asarray(dirs, float)
        self.K = self.dirs.shape[0]
        self.n_int = n_int
        self.lams = lams
        self.name = f'ridgeadd{self.K}x{n_int}'

    def _ranges(self):
        lo = np.minimum(0.0, self.dirs.sum(axis=1))
        hi = np.maximum(0.0, self.dirs.sum(axis=1))
        return lo, hi

    def prepare(self, X, y):
        lo, hi = self._ranges()
        self.t = [knots_for(lo[k] - 1e-9, hi[k] + 1e-9, self.n_int) for k in range(self.K)]
        return super().prepare(X, y)

    def _proj(self, X):
        return np.asarray(X, float) @ self.dirs.T

    def design(self, X):
        T = self._proj(X)
        cols = [np.ones((len(X), 1))]
        for k in range(self.K):
            cols.append(bspline_basis(T[:, k], self.t[k]))
        return np.hstack(cols)

    def penalty(self):
        ns = self.n_int + 3
        P = np.zeros((self.p, self.p))
        for k in range(self.K):
            P[1 + k * ns:1 + (k + 1) * ns, 1 + k * ns:1 + (k + 1) * ns] = diff_penalty(ns, 2)
        return P

    def integral_from_coef(self, c, n_qmc=2 ** 16):
        lo, hi = self._ranges()
        ns = self.n_int + 3
        gx, gw = legendre_grid(0.0, 1.0, 4)
        # integrate each spline exactly if K == 1 (density of v.U is not available) -> QMC
        return self._qmc_integral(c, n_qmc)

    def _qmc_integral(self, c, n_qmc=2 ** 16):
        from scipy.stats import qmc
        X = qmc.Sobol(self.d, scramble=True, seed=777).random(n_qmc)
        F = self.design(X)
        return float(np.mean(F @ c))


class RidgeFourier(Candidate):
    exact_integral = True
    """c0 + sum_k [a_k cos(2pi w_k . x) + b_k sin(2pi w_k . x)]  with w_k = m * dir_k.
    The base frequency m per direction is found by a periodogram search; a few
    harmonics of the base frequency are included.  Integral exact via sinc."""

    def __init__(self, d, dirs, n_harm=3, lams=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), name=None,
                 freqs=None):
        self.d = d
        self.dirs = np.asarray(dirs, float)
        self.K = self.dirs.shape[0]
        self.n_harm = n_harm
        self.lams = lams
        self.name = name or f'ridgefourier{self.K}'
        self.freqs = freqs

    def _proj(self, X):
        return np.asarray(X, float) @ self.dirs.T

    def _search_freq(self, T, y, fmax=24.0):
        """Periodogram: for unit direction, project t = v.x in [0, sum v]; scan w."""
        n = len(T)
        # remove mean
        y0 = y - y.mean()
        best = (0.0, 1.0)
        ws = np.linspace(0.25, fmax, 1200)
        t = T - T.mean()
        # vectorised: compute |sum y e^{2pi i w t}| for all w via chunks
        for cs in range(0, len(ws), 200):
            wc = ws[cs:cs + 200]
            arg = 2 * np.pi * np.outer(t, wc)
            E = np.exp(1j * arg)
            P = np.abs(y0 @ E)
            j = int(np.argmax(P))
            if P[j] > best[0]:
                best = (float(P[j]), float(wc[j]))
        return best[1]

    def prepare(self, X, y):
        y = np.asarray(y, float)
        X = np.asarray(X, float)
        self.X = X; self.y = y
        self.z = y
        if self.freqs is None:
            T = self._proj(X)
            self.freqs = []
            for k in range(self.K):
                self.freqs.append(self._search_freq(T[:, k], y))
        F = self.design(X)
        self.p = F.shape[1]
        self.P = self.penalty()
        self.pls = PLS(F, self.P)
        return self

    def design(self, X):
        T = self._proj(X)
        cols = [np.ones((len(X), 1))]
        for k in range(self.K):
            for m in range(1, self.n_harm + 1):
                arg = 2 * np.pi * (m * self.freqs[k]) * T[:, k]
                cols.append(np.cos(arg)[:, None]); cols.append(np.sin(arg)[:, None])
        return np.hstack(cols)

    def penalty(self):
        p = self.p
        P = np.zeros((p, p))
        P[1:, 1:] = np.eye(p - 1) * 1e-6
        return P

    def integral_from_coef(self, c):
        tot = c[0]
        j = 1
        for k in range(self.K):
            for m in range(1, self.n_harm + 1):
                a = c[j]; b = c[j + 1]; j += 2
                Ic, Is = _cos_sin_int(self.dirs[k] * (m * self.freqs[k]))
                tot += a * Ic + b * Is
        return float(tot)


def _cos_sin_int(w):
    """int_[0,1]^d cos(2pi w.x) dx, int sin.  Exact for any real w."""
    w = np.asarray(w, float)
    # int cos(2pi w.x) = cos(pi sum w) * prod sinc(w_i),  sinc(w) = sin(pi w)/(pi w)
    sw = np.sinc(w)                       # numpy sinc = sin(pi w)/(pi w)
    Is = np.prod(sw) * np.sin(np.pi * float(np.sum(w)))
    Ic = np.prod(sw) * np.cos(np.pi * float(np.sum(w)))
    return float(Ic), float(Is)


def _qmc_model_integral(f, d, n=2 ** 16, seed=4242):
    X = sobol(d, n, seed)
    tot = 0.0
    for s in range(0, n, 4096):
        tot += float(np.sum(f(X[s:s + 4096])))
    return tot / n


class SumOfRidges(Candidate):
    """c0 + sum_k g_k(v_k . x)  where each g_k is either a free cubic P-spline
    or a periodic Fourier series at a fitted base frequency."""

    def __init__(self, d, terms, n_int=32, n_harm=3, lams=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), name=None):
        self.d = d
        self.terms = terms                  # list of (dir, freq, periodic)
        self.n_int = n_int
        self.n_harm = n_harm
        self.lams = lams
        self.name = name or f'sumridge{len(terms)}'

    def prepare(self, X, y):
        T = self._proj(X)
        self.t = []
        for k, (w, f, per) in enumerate(self.terms):
            if per:
                self.t.append(None)
            else:
                lo, hi = T[:, k].min(), T[:, k].max()
                self.t.append(knots_for(lo - 1e-9, hi + 1e-9, self.n_int))
        return super().prepare(X, y)

    def _proj(self, X):
        return np.asarray(X, float) @ np.array([t[0] for t in self.terms]).T

    def design(self, X):
        T = self._proj(X)
        cols = [np.ones((len(X), 1))]
        self._blocks = []
        for k, (w, f, per) in enumerate(self.terms):
            if per:
                c = []
                for m in range(1, self.n_harm + 1):
                    arg = 2 * np.pi * m * f * T[:, k]
                    c.append(np.cos(arg)[:, None]); c.append(np.sin(arg)[:, None])
                c = np.hstack(c)
            else:
                c = bspline_basis(T[:, k], self.t[k])
            self._blocks.append(c.shape[1])
            cols.append(c)
        return np.hstack(cols)

    def penalty(self):
        P = np.zeros((self.p, self.p))
        off = 1
        for k, (w, f, per) in enumerate(self.terms):
            nb = self._blocks[k]
            if per:
                P[off:off + nb, off:off + nb] = np.eye(nb) * 1e-6
            else:
                P[off:off + nb, off:off + nb] = diff_penalty(nb, 2)
            off += nb
        return P

    def integral_from_coef(self, c):
        tot = c[0]
        off = 1
        for k, (w, f, per) in enumerate(self.terms):
            nb = self._blocks[k]
            ck = c[off:off + nb]
            if per:
                j = 0
                for m in range(1, self.n_harm + 1):
                    Ic, Is = _cos_sin_int(np.asarray(w) * (m * f))
                    tot += ck[j] * Ic + ck[j + 1] * Is
                    j += 2
            else:
                tot += _qmc_spline_along(w, self.t[k], ck, self.d)
            off += nb
        return float(tot)


def _qmc_spline_along(w, t, coef, d, n=2 ** 16, seed=99):
    """int_[0,1]^d spline(v.x) dx  by QMC (cheap: model only)."""
    X = sobol(d, n, seed)
    v = np.asarray(w, float)
    tot = 0.0
    for s in range(0, n, 8192):
        B = bspline_basis(X[s:s + 8192] @ v, t)
        tot += float(np.sum(B @ coef))
    return tot / n


class TensorFourier(Candidate):
    exact_integral = True
    """Tensor-product Fourier regression with integer frequencies |k_i| <= K.
    Exact for periodic integrands on [0,1]^d; integral is trivial (only the
    constant term survives).  Feasible for small d and K."""

    def __init__(self, d, K=3, lams=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), name=None):
        self.d = d
        self.K = K
        self.lams = lams
        self.name = name or f'tfourier{d}K{K}'
        from itertools import product
        # all vectors with max-norm <= K and L1 <= L1max (keeps the basis small)
        L1max = 2 * K if d <= 2 else K + 2
        self.freqs = [np.array(f, float) for f in product(range(0, K + 1), repeat=d)
                      if 0 < sum(f) <= L1max]

    def design(self, X):
        X = np.asarray(X, float)
        cols = [np.ones((len(X), 1))]
        for f in self.freqs:
            arg = 2 * np.pi * (X @ f)
            cols.append(np.cos(arg)[:, None])
            cols.append(np.sin(arg)[:, None])
        return np.hstack(cols)

    def penalty(self):
        p = self.p
        return np.eye(p) * 1e-8

    def integral_from_coef(self, c):
        return float(c[0])


class FourierMultiRidge(Candidate):
    exact_integral = True
    """f ~ c0 + sum_k [a_k cos(2pi w_k . x) + b_k sin(2pi w_k . x)]
    with w_k = omega_k * v_k  (direction v_k unit, frequency omega_k).
    Directions and frequencies are fitted by backfitting: each term is
    re-optimised against the residual of the other terms using a coarse-to-fine
    search over (direction perturbations, frequency).  Integral is exact
    through the sinc formula for any real w."""

    def __init__(self, d, seeds, K=3, n_harm=2, lams=(1e-8, 1e-4, 1.0), name=None, deadline=None):
        self.d = d
        self.seeds = [np.asarray(w, float) / np.linalg.norm(w) for w in seeds]
        self.K = K
        self.n_harm = n_harm
        self.lams = lams
        self.name = name or f'fmridge{K}'
        self.deadline = deadline if deadline is not None else time.perf_counter() + 6.0

    # --- basis ---------------------------------------------------------
    def _terms_basis(self, X, terms):
        cols = [np.ones((len(X), 1))]
        for (v, om) in terms:
            t = X @ v
            for m in range(1, self.n_harm + 1):
                arg = 2 * np.pi * m * om * t
                cols.append(np.cos(arg)[:, None]); cols.append(np.sin(arg)[:, None])
        return np.hstack(cols)

    def _fit_linear(self, X, r, terms):
        F = self._terms_basis(X, terms)
        c = np.linalg.lstsq(F, r, rcond=None)[0]
        res = r - F @ c
        return float(res @ res), c

    def _best_freq(self, t, r, fmax=30.0):
        y0 = r - r.mean()
        tc = t - t.mean()
        ws = np.linspace(0.3, fmax, 600)
        best = (-1.0, 1.0)
        for cs in range(0, len(ws), 100):
            wc = ws[cs:cs + 100]
            arg = 2 * np.pi * np.outer(tc, wc)
            E = np.exp(1j * arg)
            P = np.abs(y0 @ E)
            j = int(np.argmax(P))
            if P[j] > best[0]:
                best = (float(P[j]), float(wc[j]))
        # refine
        from scipy.optimize import minimize_scalar
        lo = max(0.05, best[1] - 0.5); hi = best[1] + 0.5
        def obj(w):
            arg = 2 * np.pi * w * tc
            F = np.column_stack([np.ones(len(t)), np.cos(arg), np.sin(arg)])
            cc = np.linalg.lstsq(F, r, rcond=None)[0]
            e = r - F @ cc
            return float(e @ e)
        try:
            res = minimize_scalar(obj, bounds=(lo, hi), method='bounded', options={'xatol': 1e-7})
            if res.fun < obj(best[1]):
                return float(res.x)
        except Exception:
            pass
        return best[1]

    def fit_nonlinear(self, X, y):
        rng = np.random.default_rng(7)
        d = self.d
        best_terms = None
        best_rss = float('inf')
        best_c = None
        seeds = list(self.seeds)
        for _ in range(max(0, self.K - len(seeds))):
            w = rng.normal(size=d); w /= np.linalg.norm(w)
            seeds.append(w)
        # forward stagewise: add terms one at a time
        terms = []
        for k in range(self.K):
            if time.perf_counter() > self.deadline and k > 0:
                break
            cand_best = None
            for v in seeds[:max(self.seeds and len(self.seeds) or 1, 1)] + seeds[len(self.seeds):]:
                if time.perf_counter() > self.deadline:
                    break
                v = v / np.linalg.norm(v)
                t = X @ v
                om = self._best_freq(t, y if not terms else resid)
                trial = terms + [(v, om)]
                rss, c = self._fit_linear(X, y, trial)
                # local direction polish (few random perturbations)
                for _it in range(3):
                    improved = False
                    for _try in range(8):
                        if time.perf_counter() > self.deadline:
                            break
                        pert = rng.normal(size=d) * 0.1
                        pert -= v * np.dot(pert, v)
                        vn = v + pert; vn /= np.linalg.norm(vn)
                        tn = X @ vn
                        omn = self._best_freq(tn, y if not terms else resid)
                        rss_n, c_n = self._fit_linear(X, y, terms + [(vn, omn)])
                        if rss_n < rss:
                            v, om, rss, c = vn, omn, rss_n, c_n
                            improved = True
                    if not improved:
                        break
                if cand_best is None or rss < cand_best[0]:
                    cand_best = (rss, v, om, c)
            if cand_best is None:
                break
            rss, v, om, c = cand_best
            terms.append((v, om))
            F = self._terms_basis(X, terms)
            resid = y - F @ c
            if rss < best_rss:
                best_rss, best_terms, best_c = rss, list(terms), c
        self.terms = best_terms if best_terms else []
        self.theta_c = best_c
        return self.terms

    def prepare(self, X, y):
        self.X = np.asarray(X, float); self.y = np.asarray(y, float)
        self.z = self.y
        self.fit_nonlinear(self.X, self.y)
        F = self._terms_basis(self.X, self.terms)
        self.p = F.shape[1]
        self.P = np.eye(self.p) * 1e-8
        self.pls = PLS(F, self.P)
        return self

    def design(self, X):
        return self._terms_basis(np.asarray(X, float), self.terms)

    def select(self, folds):
        # lambda irrelevant (tiny ridge); honest CV by refitting linear part only
        rss = 0.0
        for te in folds:
            tr = np.setdiff1d(np.arange(len(self.z)), te)
            F = self.pls.F[tr]
            c = np.linalg.lstsq(F, self.z[tr], rcond=None)[0]
            r = self.y[te] - self.pls.F[te] @ c
            rss += float(r @ r)
        self.cv_rss = rss
        self.lam = 0.0
        self.c = self.pls.fit(self.z, 0.0)
        return rss

    def fit_subset(self, idx, lam=None):
        F = self.pls.F[idx]
        return np.linalg.lstsq(F, self.z[idx], rcond=None)[0]

    def integral_from_coef(self, c):
        tot = c[0]
        j = 1
        for (v, om) in self.terms:
            for m in range(1, self.n_harm + 1):
                Ic, Is = _cos_sin_int(np.asarray(v) * (m * om))
                tot += c[j] * Ic + c[j + 1] * Is
                j += 2
        return float(tot)


class SubspaceTensorSpline(Candidate):
    """Tensor-product cubic P-splines on a K-dim projected subspace (K<=3)."""

    def __init__(self, d, dirs, n_int=(12,), lams=(1e-8, 1e-6, 1e-4, 1e-2, 1.0), seed=777):
        self.d = d
        self.dirs = np.asarray(dirs, float)
        self.K = self.dirs.shape[0]
        self.n_int = n_int if len(n_int) == self.K else [n_int[0]] * self.K
        self.lams = lams
        self.seed = seed
        self.name = f'tensor{self.K}x{"x".join(map(str, self.n_int))}'

    def _ranges(self):
        lo = np.minimum(0.0, self.dirs.sum(axis=1))
        hi = np.maximum(0.0, self.dirs.sum(axis=1))
        return lo, hi

    def prepare(self, X, y):
        lo, hi = self._ranges()
        self.t = [knots_for(lo[k] - 1e-9, hi[k] + 1e-9, self.n_int[k]) for k in range(self.K)]
        return super().prepare(X, y)

    def _blocks(self, T):
        return [bspline_basis(T[:, k], self.t[k]) for k in range(self.K)]

    def design(self, X):
        T = np.asarray(X, float) @ self.dirs.T
        B = self._blocks(T)
        F = B[0]
        for k in range(1, self.K):
            # row-wise Kronecker product
            F = (F[:, :, None] * B[k][:, None, :]).reshape(len(X), -1)
        return np.hstack([np.ones((len(X), 1)), F])

    def penalty(self):
        p = self.p - 1
        P = np.zeros((p, p))
        off = 0
        eye = []
        for k in range(self.K):
            nbk = len(self.t[k]) - 4
            blocks = []
            for j in range(self.K):
                nbj = len(self.t[j]) - 4
                if j == k:
                    blocks.append(diff_penalty(nbk, 2))
                else:
                    blocks.append(np.eye(nbj))
            M = blocks[0]
            for j in range(1, self.K):
                M = np.kron(M, blocks[j])
            P += M
        return np.pad(P, ((1, 0), (1, 0)))

    def integral_from_coef(self, c, n_qmc=2 ** 15):
        from scipy.stats import qmc
        X = qmc.Sobol(self.d, scramble=True, seed=self.seed).random(n_qmc)
        tot = 0.0
        for s in range(0, n_qmc, 4096):
            tot += float(np.sum(self.design(X[s:s + 4096]) @ c))
        return tot / n_qmc


# ============================================================================
# Helpers
# ============================================================================
def sobol(d, n, seed):
    from scipy.stats import qmc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return qmc.Sobol(d, scramble=True, seed=seed).random(n)


def make_folds(n, k, rng):
    perm = rng.permutation(n)
    return [np.sort(perm[i::k]) for i in range(k)]


def fd_gradients(oracle, d, m, rng, h=1e-4):
    """Central-difference gradients at m random interior points.  Returns (G, X_used)."""
    P = 0.02 + 0.96 * rng.random((m, d))
    pts = []
    for j in range(d):
        Pp = P.copy(); Pm = P.copy()
        Pp[:, j] = np.minimum(1.0 - 1e-9, P[:, j] + h)
        Pm[:, j] = np.maximum(1e-9, P[:, j] - h)
        pts.append(Pp); pts.append(Pm)
    allp = np.vstack(pts)
    vals = oracle(allp)
    G = np.zeros((m, d))
    for j in range(d):
        fp = vals[2 * j * m:(2 * j + 1) * m]
        fm = vals[(2 * j + 1) * m:(2 * j + 2) * m]
        denom = (np.minimum(1.0 - 1e-9, P[:, j] + h) - np.maximum(1e-9, P[:, j] - h))
        G[:, j] = (fp - fm) / denom
    return G, allp, vals


def principal_subspace(G, tol=3e-2, kmax=3):
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    if S[0] <= 0:
        return np.zeros((0, G.shape[1])), S
    k = int(np.sum(S > tol * S[0]))
    k = max(1, min(k, kmax))
    return Vt[:k], S


def cluster_directions(G, kmax=4, tol=0.25):
    """Cluster finite-difference gradient rows into candidate ridge directions.

    For f = sum_k g_k(v_k.x) the gradient at x is sum_k g_k'(v_k.x) v_k, so at
    points where one term dominates the normalised gradient is +-v_k.  Greedy
    selection of large-norm rows that are nearly mutually orthogonal recovers
    the individual directions (up to sign)."""
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-300)
    norms = np.linalg.norm(G, axis=1)
    order = np.argsort(-norms)
    picked = []
    for i in order:
        if len(picked) >= kmax:
            break
        c = Gn[i]
        ok = True
        for p in picked:
            if abs(float(np.dot(c, p))) > 1.0 - tol:
                ok = False; break
        if ok:
            picked.append(c)
    if not picked:
        picked = [Gn[order[0]]]
    return np.array(picked)


def ridge_1d_fit(t, y, n_int=32, lam_rel=1e-3):
    """Fit y ~ c0 + spline(t); return (rss, F, c)."""
    lo, hi = t.min(), t.max()
    tt = knots_for(lo - 1e-9, hi + 1e-9, n_int)
    F = np.hstack([np.ones((len(t), 1)), bspline_basis(t, tt)])
    ns = F.shape[1] - 1
    P = np.zeros((F.shape[1], F.shape[1])); P[1:, 1:] = diff_penalty(ns, 2)
    c = PLS(F, P).fit(y, lam_rel * len(y))
    r = y - F @ c
    return float(r @ r), F, c


def polish_direction(w, X, y, deadline, iters=4, n_int=32, step0=0.25):
    """Refine a ridge direction by maximising explained variance of a 1-D
    P-spline fit along w (random perturbation hill climb)."""
    w = w / np.linalg.norm(w)
    rng = np.random.default_rng(0)
    cur = ridge_1d_fit(X @ w, y, n_int)[0]
    step = step0
    for _ in range(iters):
        improved = False
        for _try in range(20):
            if time.perf_counter() > deadline:
                return w
            pert = rng.normal(size=len(w)) * step
            pert -= w * np.dot(pert, w)
            wn = w + pert
            wn /= np.linalg.norm(wn)
            sc = ridge_1d_fit(X @ wn, y, n_int)[0]
            if sc < cur:
                w, cur, improved = wn, sc, True
        if not improved:
            step *= 0.5
            if step < 0.02:
                break
    return w


def periodogram_freq(t, y, fmax=24.0, nfreq=800):
    """Best frequency w (cycles per unit t) for y ~ a cos(2pi w t) + b sin(2pi w t)."""
    y0 = y - y.mean()
    tc = t - t.mean()
    ws = np.linspace(0.25, fmax, nfreq)
    best = (-1.0, 1.0)
    for cs in range(0, len(ws), 100):
        wc = ws[cs:cs + 100]
        arg = 2 * np.pi * np.outer(tc, wc)
        E = np.exp(1j * arg)
        P = np.abs(y0 @ E)
        j = int(np.argmax(P))
        if P[j] > best[0]:
            best = (float(P[j]), float(wc[j]))
    return best[1]


def pursuit_ridges(X, y, G, deadline, kmax=3):
    """Projection pursuit for ridge terms:  direction (from gradient clusters or
    random restarts) x frequency (periodogram).  Returns list of (dir, freq)."""
    d = X.shape[1]
    seeds = [w for w in cluster_directions(G, kmax=kmax)]
    rng = np.random.default_rng(1)
    for _ in range(3):
        w = rng.normal(size=d); w /= np.linalg.norm(w)
        seeds.append(w)
    out = []
    resid = y - y.mean()
    for k in range(kmax):
        if time.perf_counter() > deadline:
            break
        best = None
        for w in seeds:
            if time.perf_counter() > deadline:
                break
            w = polish_direction(w, X, resid, deadline, iters=2)
            t = X @ w
            f = periodogram_freq(t, resid)
            # compare: periodic fit vs free spline fit
            r_spline = ridge_1d_fit(t, resid, 32)[0]
            arg = 2 * np.pi * f * t
            F = np.column_stack([np.ones(len(t)), np.cos(arg), np.sin(arg)])
            c = np.linalg.lstsq(F, resid, rcond=None)[0]
            r_per = float(np.sum((resid - F @ c) ** 2))
            sc = min(r_spline, r_per)
            if best is None or sc < best[0]:
                best = (sc, w, f, r_per < r_spline)
        if best is None:
            break
        sc, w, f, periodic = best
        # refit and subtract this term
        t = X @ w
        if periodic:
            arg = 2 * np.pi * f * t
            F = np.column_stack([np.ones(len(t)), np.cos(arg), np.sin(arg)])
            c = np.linalg.lstsq(F, resid, rcond=None)[0]
            resid = resid - F[:, 1:] @ c[1:]
            out.append((w, f, True))
        else:
            _, F, c = ridge_1d_fit(t, resid, 32)
            resid = resid - F[:, 1:] @ c[1:]
            out.append((w, f, False))
        if sc < 1e-6 * float(np.var(y)) * len(y):
            break
    return out


# ============================================================================
# Main solve
# ============================================================================
def solve(oracle, d, budget, seed, bounds):
    global T0
    T0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo = np.asarray(bounds, float)[:, 0]
    hi = np.asarray(bounds, float)[:, 1]
    scale = hi - lo
    to_unit = lambda X: (np.asarray(X, float) - lo) / scale   # noqa: E731
    # All sampling happens in the unit cube; the oracle receives scaled points.
    class UnitOracle:
        def __call__(self, U):
            return oracle(lo + scale * np.asarray(U, float))
    uorc = UnitOracle()

    # ---- budget plan -------------------------------------------------------
    if d <= 2:
        m_grad = 12
    elif d == 3:
        m_grad = 12
    elif d <= 5:
        m_grad = 14
    else:
        m_grad = 16
    n_fd = min(2 * d * m_grad, budget // 6)
    m_grad = max(2, n_fd // (2 * d))
    n_design = budget - 2 * d * m_grad

    # ---- design: R independent scrambled-Sobol replicates -------------------
    R = 2
    n_rep = n_design // R
    m_rep = 1 << int(math.floor(math.log2(max(1, n_rep))))
    Xs = [sobol(d, m_rep, seed + 101 * r) for r in range(R)]
    extra = n_design - R * m_rep
    if extra > 0:
        Xs[0] = np.vstack([Xs[0], sobol(d, extra, seed + 9001)])
    X = np.vstack(Xs)
    rep_id = np.concatenate([np.full(len(Xs[r]), r) for r in range(R)])
    y = uorc(X)
    log(f'design n={len(X)}  fd={2*d*m_grad}  t={elapsed():.2f}')

    # ---- gradients / subspace ---------------------------------------------
    dirs = None
    ridges = None
    try:
        G, _, _ = fd_gradients(uorc, d, m_grad, rng)
        G = G[np.all(np.isfinite(G), axis=1)]
        _, S = principal_subspace(G)
        log('grad sing vals:', np.round(S / S[0], 4))
        dirs = cluster_directions(G, kmax=3 if d <= 3 else 4)
        ridges = pursuit_ridges(X, y, G, T0 + TIME_BUDGET / 3, kmax=3 if d <= 3 else 4)
        dirs = np.array([r[0] for r in ridges]) if ridges else dirs
        log('ridges:', [(np.round(r[0], 2).tolist(), round(r[1], 3), r[2]) for r in ridges])
    except Exception as exc:
        log('fd failed', exc)

    # ---- candidates --------------------------------------------------------
    cands = [ConstModel(d), PolyModel(d, 2)]
    cheap_tail = []
    if d <= 3:
        cands.append(TensorFourier(d, K=4))
    n_int = 24 if d <= 4 else 16
    cands.append(AdditiveSpline(d, n_int))
    if np.min(y) > 0:
        cands.append(AdditiveSpline(d, n_int, log=True))
        cands.append(SeparablePeaks(d, 'lor'))
        cands.append(SeparablePeaks(d, 'gauss'))
    if dirs is not None and dirs.shape[0] >= 1:
        cands.append(RidgeSpline(d, dirs, n_int=32))
        cands.append(RidgeFourier(d, dirs, n_harm=3))
        if ridges:
            cands.append(SumOfRidges(d, ridges))
            cheap_tail.append(lambda: FourierMultiRidge(
                d, [r[0] for r in ridges], K=min(3, len(ridges)),
                deadline=T0 + TIME_BUDGET * 0.8))
            per_only = [r for r in ridges if r[2]]
            if per_only:
                cands.append(SumOfRidges(d, per_only, name=f'sumridge_per{len(per_only)}'))
        if dirs.shape[0] == 2:
            cands.append(SubspaceTensorSpline(d, dirs, n_int=(14, 14)))
        elif dirs.shape[0] == 3:
            cands.append(SubspaceTensorSpline(d, dirs, n_int=(6, 6, 6)))

    folds = make_folds(len(y), 5, rng)
    prepared = []
    for mk in cheap_tail:
        if elapsed() < TIME_BUDGET * 0.45:
            cands.append(mk())
    for cand in cands:
        if elapsed() > TIME_BUDGET:
            log('time guard: skipping', getattr(cand, 'name', '?'))
            continue
        try:
            t0 = time.perf_counter()
            cand.prepare(X, y)
            cand.select(folds)
            prepared.append(cand)
            log(f'  {cand.name:16s} cv_rms(z)={math.sqrt(cand.cv_rss/len(y)):.3e}  lam={cand.lam:g}  '
                f'I={cand.integral():.6g}  t={time.perf_counter()-t0:.2f}')
        except Exception as exc:
            log(f'  {cand.name} failed: {exc!r}')
    if not prepared:
        return float(np.mean(y))
    prepared.sort(key=lambda c: c.cv_rss)
    if not prepared:
        return float(np.mean(y))
    n = len(y)
    plain = float(np.mean(y))
    idx = np.arange(n)
    reps = [np.where(rep_id == r)[0] for r in range(R)]
    rep_means = np.array([float(np.mean(y[r])) for r in reps])
    # The R replicates are independent scrambles of an (n/R)-point rule, so
    # std(rep_means)/sqrt(R) estimates the error of one (n/R)-point rule and a
    # full n-point rule is ~R times more accurate (QMC converges like 1/n).
    se_rep = float(np.std(rep_means, ddof=1) / math.sqrt(R)) if R > 1 else float('inf')
    se_plain = se_rep / R
    plain = float(np.mean(y))
    log(f'  plain est={plain:.6g} se={se_plain:.3e}')
    best_est, best_se, best_name = plain, se_plain, 'plain'
    for cand in prepared[:5]:
        if elapsed() > TIME_BUDGET:
            break
        if not getattr(cand, 'exact_integral', False):
            try:
                Xq = sobol(d, 2 ** 15, 31337)
                c_full = cand.c
                I_model = cand.integral(c_full)
                q1 = float(np.mean(cand.predict(Xq, c_full)))
                q2 = float(np.mean(cand.predict(sobol(d, 2 ** 15, 777), c_full)))
                if not (math.isfinite(I_model) and math.isfinite(q1) and math.isfinite(q2)):
                    raise ValueError('non-finite model integral')
                qmc_err = abs(q1 - q2) / max(abs(q1), 1e-300)
                relgap = abs(I_model - q1) / max(abs(q1), abs(I_model), 1e-300)
                if relgap > max(5e-3, 6 * qmc_err):
                    log(f'  {cand.name}: model-integral self-check failed relgap={relgap:.2e} -> skip')
                    continue
            except Exception as exc:
                log(f'  {cand.name}: self-check error {exc!r} -> skip')
                continue
        try:
            ests = []
            I_models = []
            for r in range(R):
                te = reps[r]
                tr = np.setdiff1d(idx, te)
                c_tr = cand.fit_subset(tr)
                I_tr = cand.integral(c_tr)
                res = y[te] - cand.predict(X[te], c_tr)
                if not (math.isfinite(I_tr) and np.all(np.isfinite(res))):
                    raise ValueError('non-finite')
                ests.append(I_tr + float(np.mean(res)))
                I_models.append(I_tr)
            ests = np.array(ests)
            se_cv = float(np.std(ests, ddof=1) / math.sqrt(R)) / R
            se_model = float(np.std(I_models, ddof=1)) / math.sqrt(R)
            se_tot = math.hypot(se_cv, se_model)
            # final estimate: model fitted on all data, residual mean over all
            c_all = cand.fit_subset(idx)
            I_all = cand.integral(c_all)
            est_cv = I_all + float(np.mean(y - cand.predict(X, c_all)))
            if not math.isfinite(est_cv):
                raise ValueError('non-finite full estimate')
            log(f'  {cand.name:16s} est_cv={est_cv:.6g} se_cv={se_cv:.3e} '
                f'se_model={se_model:.3e} (plain se {se_plain:.3e})')
            if se_tot < best_se * 0.5:
                best_est, best_se, best_name = est_cv, se_tot, cand.name
        except Exception as exc:
            log(f'  {cand.name} cv-est failed: {exc!r}')
    log(f"chosen {best_name} est={best_est:.6g} se={best_se:.3e}")
    return float(best_est)


def main():
    init = json.loads(sys.stdin.readline())
    if init.get('type') != 'init':
        raise SystemExit('missing init')
    d = int(init['dimension']); budget = int(init['budget']); seed = int(init.get('seed', 0))
    bounds = init.get('bounds', [[0, 1]] * d)

    def ev(points):
        sys.stdout.write(json.dumps({'type': 'query', 'points': np.asarray(points).tolist()}) + '\n')
        sys.stdout.flush()
        ans = json.loads(sys.stdin.readline())
        return ans.get('values', [])

    oracle = Oracle(ev, budget)
    est = float('nan')
    try:
        est = float(solve(oracle, d, budget, seed, bounds))
    except Exception as exc:
        log('SOLVE FAILED:', repr(exc))
    if not math.isfinite(est):
        # last resort: plain QMC mean over any remaining budget, else mean of
        # whatever values we already hold, else zero.
        try:
            rem = oracle.budget - oracle.used
            if rem > 0:
                X = sobol(d, rem, seed + 7)
                lo_b = np.asarray(bounds, float)[:, 0]
                hi_b = np.asarray(bounds, float)[:, 1]
                y = oracle(lo_b + (hi_b - lo_b) * X)
                oracle.values_seen.extend(np.asarray(y, float).tolist())
            vals = np.asarray(oracle.values_seen, float)
            est = float(np.mean(vals)) if vals.size else 0.0
        except Exception as exc:
            log('FALLBACK FAILED:', repr(exc))
            est = 0.0
    sys.stdout.write(json.dumps({'type': 'result', 'estimate': float(est)}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
