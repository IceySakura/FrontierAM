#!/usr/bin/env python3
"""Structure-aware black-box cubature on [0,1]^d under a point budget.

Pipeline
--------
1.  A scrambled-Sobol pilot sample.
2.  A cheap coordinate-slice probe tests multiplicative separability.  For
    f = prod_i g_i the exact identity
        int f = prod_i int h_i / f(anchor)^(d-1),  h_i(t)=f(anchor | x_i=t)
    turns d one-dimensional adaptive quadratures into the answer, so separable
    instances are integrated to near machine precision for O(d*n) points.
3.  Otherwise a projection-pursuit surrogate  mu + sum_k h_k(w_k . x)  is fitted
    (candidate directions: axes, the least-squares gradient, random probes,
    then a local hill climb); every ridge term is integrated exactly with the
    box-spline truncated-power formula.  A total-degree polynomial is fitted as
    a rival.
4.  The surrogate with the best held-out score feeds the control variate
        est = int(surrogate) + mean(f - surrogate) on fresh QMC points,
    whose error is the QMC error of the (small) residual.  If no surrogate
    tracks the function the plain Sobol mean over all samples is returned.
"""
import json
import math
import sys
import time

import numpy as np
from scipy.interpolate import BSpline

START = time.time()
DEADLINE = 19.0
_RNG = np.random.default_rng(20260101)


def rng_default():
    return _RNG


# ---------------------------------------------------------------- 1-D panels
_K = 10
_XG, _WG = np.polynomial.legendre.leggauss(_K)
_V = np.polynomial.chebyshev.chebvander(_XG, _K - 1)
_VI = np.linalg.inv(_V)
_TI = np.array([2.0 / (1.0 - j * j) if j % 2 == 0 else 0.0 for j in range(_K)])


class Panel:
    __slots__ = ('a', 'b', 'vals', 'c', 'integ', 'err')

    def __init__(self, a, b, vals):
        self.a = a; self.b = b; self.vals = vals
        self.c = _VI @ vals
        self.integ = 0.5 * (b - a) * float(np.dot(self.c, _TI))
        self.err = 0.5 * (b - a) * float(np.sum(np.abs(self.c[_K - 3:])))

    def nodes(self):
        return 0.5 * (self.b - self.a) * (_XG + 1.0) + self.a

    def eval(self, t):
        s = (2.0 * np.asarray(t, float) - self.a - self.b) / (self.b - self.a)
        s = np.clip(s, -1.0, 1.0)
        return np.polynomial.chebyshev.chebval(s, self.c)


class Adaptive1D:
    """Adaptive panel quadrature + piecewise-Chebyshev interpolant on [0,1]."""

    def __init__(self, f, n_nodes, n_seed=10, loc_budget=25):
        self.f = f
        self.panels = []
        self.nodes = 0
        self.loc_used = 0
        self._build(int(n_nodes), n_seed, loc_budget)
        self.integral = sum(p.integ for p in self.panels)
        self.err = sum(p.err for p in self.panels)
        self.scale = max((float(np.max(np.abs(p.vals))) for p in self.panels), default=0.0)

    def _mk(self, a, b):
        x = 0.5 * (b - a) * (_XG + 1.0) + a
        v = np.asarray(self.f(x), float)
        self.nodes += _K
        return Panel(a, b, v)

    def _build(self, n_nodes, n_seed, loc_budget):
        self.n_max = int(n_nodes)
        n_seed = int(max(1, min(n_seed, (n_nodes - 2 * _K) // _K + 1)))
        edges = np.linspace(0.0, 1.0, n_seed + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            if self.nodes + _K > self.n_max:
                break
            self.panels.append(self._mk(a, b))
        scale = max(np.max(np.abs(p.vals)) for p in self.panels)
        while self.nodes + 2 * _K <= min(n_nodes, self.n_max):
            if time.time() - START > DEADLINE - 3.0:
                break
            i = int(np.argmax([p.err for p in self.panels]))
            p = self.panels[i]
            if p.err <= 1e-14 * max(scale, 1e-300):
                break
            u0 = self._corner(p)
            sp = u0
            if (self.loc_used < loc_budget and (p.b - p.a) > 1e-4
                    and self.nodes + 2 * _K + 26 <= min(n_nodes, self.n_max)
                    and p.err > 1e-9 * scale):
                sp = self._localize(p, u0, 26)
            sp = min(max(sp, p.a + 0.02 * (p.b - p.a)), p.b - 0.02 * (p.b - p.a))
            left = self._mk(p.a, sp)
            right = self._mk(sp, p.b)
            true_err = abs(p.integ - (left.integ + right.integ))
            ratio = min(1.0, true_err / max(p.err, 1e-300))
            for ch in (left, right):
                ch.err = ch.err * ratio + 0.3 * true_err
            self.panels[i] = left
            self.panels.insert(i + 1, right)

    def _corner(self, p):
        x = p.nodes(); v = p.vals
        sl = np.diff(v) / np.diff(x)
        d2 = np.abs(np.diff(sl))
        j = int(np.argmax(d2))
        pos = x[j + 1]
        if 0 < j < len(d2) - 1:
            den = (d2[j - 1] - 2 * d2[j] + d2[j + 1])
            if den != 0.0:
                off = float(np.clip(0.5 * (d2[j - 1] - d2[j + 1]) / den, -1.0, 1.0))
                pos = x[j + 1] + off * 0.5 * (x[j + 2] - x[j + 1])
        return pos

    def _localize(self, p, u0, niter):
        x = p.nodes(); v = p.vals
        xl, vl = x[x < u0], v[x < u0]
        xr, vr = x[x > u0], v[x > u0]
        if len(xl) < 3 or len(xr) < 3:
            return u0
        cl = np.polynomial.polynomial.polyfit(xl, vl, min(3, len(xl) - 1))
        cr = np.polynomial.polynomial.polyfit(xr, vr, min(3, len(xr) - 1))
        L = lambda t: np.polynomial.polynomial.polyval(t, cl)
        R = lambda t: np.polynomial.polynomial.polyval(t, cr)
        jump = abs(L(u0) - R(u0)) > 0.2 * (np.max(np.abs(v)) + 1e-300)
        niter = niter if jump else 10
        lo, hi = xl[-1], xr[0]
        if hi <= lo:
            return u0
        ex, ev = [], []
        for _ in range(niter):
            if self.nodes >= self.n_max:
                break
            m = 0.5 * (lo + hi)
            vm = float(np.asarray(self.f(np.array([m])), float).ravel()[0])
            self.nodes += 1; self.loc_used += 1
            ex.append(m); ev.append(vm)
            if abs(vm - L(m)) <= abs(vm - R(m)):
                lo = m
            else:
                hi = m
        cand = 0.5 * (lo + hi)
        xa = np.concatenate([x, ex]); va = np.concatenate([v, ev])
        o = np.argsort(xa); xa = xa[o]; va = va[o]
        mid = 0.5 * (p.a + p.b)
        best = min([(_two_piece_resid(xa, va, cand), cand),
                    (_two_piece_resid(xa, va, u0), u0),
                    (_two_piece_resid(xa, va, mid), mid)])
        return best[1]

    def eval(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        bs = np.array([p.b for p in self.panels])
        idx = np.clip(np.searchsorted(bs, t, side='left'), 0, len(self.panels) - 1)
        out = np.empty_like(t)
        for j, p in enumerate(self.panels):
            m = idx == j
            if m.any():
                out[m] = p.eval(t[m])
        return out


def _two_piece_resid(x, v, u):
    tot = 0.0
    for m in (x < u, x > u):
        n = int(m.sum())
        if n < 2:
            return 1e300
        c = np.polynomial.polynomial.polyfit(x[m], v[m], min(3, n - 1))
        tot += float(np.sum((np.polynomial.polynomial.polyval(x[m], c) - v[m]) ** 2))
    return tot


# ------------------------------------------------------- exact ridge integral
def ridge_integral(w, h, brk, deg):
    """E[h(sum w_i U_i)] for a piecewise-polynomial h (breakpoints brk, degree deg)."""
    w = np.asarray(w, float)
    w = w[np.abs(w) > 1e-13]
    d = len(w)
    if d == 0:
        return float(np.asarray(h(np.array([0.0])), float).ravel()[0])
    W = np.abs(w)
    C = -float(w[w < 0].sum())
    T = float(W.sum())
    PW = float(np.prod(W))
    fact = float(math.factorial(d - 1)) if d > 1 else 1.0
    brkl = [float(b) for b in (brk if brk is not None and len(brk) else [])]
    brk = sorted(set([0.0, 1.0] + brkl))
    npts = deg + d + 2
    gl_x, gl_w = np.polynomial.legendre.leggauss(npts)
    from itertools import combinations
    all_s = []      # quadrature nodes
    all_w = []      # gl weights * half width
    all_a = []      # subset sum  a
    for k in range(d + 1):
        for A in combinations(range(d), k):
            a = float(W[list(A)].sum()) if k else 0.0
            if a >= T - 1e-15:
                continue
            pts = [a, T] + [b + C for b in brk if a < b + C < T]
            pts = sorted(set(pts))
            for lo, hi in zip(pts[:-1], pts[1:]):
                if hi - lo <= 0.0:
                    continue
                mid = 0.5 * (lo + hi); half = 0.5 * (hi - lo)
                s = mid + half * gl_x
                all_s.append(s - C)
                all_w.append(half * ((-1.0) ** k) * gl_w)
                all_a.append(np.full(npts, a))
    if not all_s:
        return 0.0
    S = np.concatenate(all_s); Wt = np.concatenate(all_w); Aa = np.concatenate(all_a)
    vals = np.asarray(h(S), float)
    total = float(np.sum(Wt * vals * (S + C - Aa) ** (d - 1)))
    return total / (fact * PW)


_DEG = 3


def _spline_design(s, interior, lo=None, hi=None):
    """Clamped cubic B-spline design matrix on [lo, hi]."""
    s = np.asarray(s, float)
    if lo is None:
        lo, hi = float(s.min()), float(s.max())
    lo, hi = float(lo), float(hi)
    if hi - lo < 1e-12:
        return None, None, lo, hi
    interior = np.clip(np.unique(np.asarray(interior, float)), lo, hi)
    t = np.concatenate([[lo] * (_DEG + 1), interior, [hi] * (_DEG + 1)])
    nb = len(t) - _DEG - 1
    if nb < 2:
        return None, None, lo, hi
    A = BSpline.design_matrix(np.clip(s, lo, hi), t, _DEG).toarray()
    return A, t, lo, hi


def _penalty(m, n):
    if m > _DEG + 2:
        D = np.diff(np.eye(m), _DEG, axis=0)
        return 1e-7 * n * (D.T @ D) / float(D.shape[0]) + 1e-10 * np.eye(m)
    return 1e-9 * np.eye(m)


def fit_spline(s, r, nknots, lam=0.0):
    """Least-squares cubic spline with quantile interior knots."""
    s = np.asarray(s, float); r = np.asarray(r, float)
    nknots = max(1, int(nknots))
    q = np.quantile(s, np.linspace(0.0, 1.0, nknots + 2)[1:-1])
    interior = np.unique(q)
    A, t, lo, hi = _spline_design(s, interior)
    if A is None:
        return None
    m = A.shape[1]
    try:
        coef = np.linalg.solve(A.T @ A + _penalty(m, len(s)), A.T @ r)
    except np.linalg.LinAlgError:
        return None
    return {'t': t, 'coef': coef, 'lo': lo, 'hi': hi, 'interior': interior,
            'spl': BSpline(t, coef, _DEG, extrapolate=False)}


def fit_spline_dom(s, r, lo, hi, nknots):
    s = np.asarray(s, float); r = np.asarray(r, float)
    nknots = max(1, int(nknots))
    q = np.quantile(s, np.linspace(0.0, 1.0, nknots + 2)[1:-1])
    return _fit_dom(s, r, lo, hi, q)


def _fit_dom(s, r, lo, hi, interior):
    A, t, lo2, hi2 = _spline_design(s, interior, lo, hi)
    if A is None:
        return None
    m = A.shape[1]
    coef = _ls(A, r, 1e-7)
    if coef is None:
        return None
    return {'t': t, 'coef': coef, 'lo': lo2, 'hi': hi2,
            'interior': np.asarray(interior, float),
            'spl': BSpline(t, coef, _DEG, extrapolate=False)}


def spline_eval(fit, s):
    if fit is None:
        return np.zeros(np.size(s))
    s = np.clip(np.asarray(s, float), fit['lo'], fit['hi'])
    return fit['spl'](s)


def spline_refine(fit, s, r, max_knots, rounds=6):
    """Insert knots at residual hotspots until the residual stops improving."""
    s = np.asarray(s, float); r = np.asarray(r, float)
    if fit is None:
        return fit
    for _ in range(rounds):
        interior = fit['interior']
        if len(interior) >= max_knots:
            return fit
        res = r - spline_eval(fit, s)
        base = float(np.sqrt(np.mean(res ** 2)))
        if base <= 0:
            return fit
        knots = np.concatenate([[fit['lo']], np.asarray(interior, float), [fit['hi']]])
        idx = np.clip(np.searchsorted(knots, s, side='right') - 1, 0, len(knots) - 2)
        cand = []
        for j in range(len(knots) - 1):
            m = idx == j
            if m.sum() < 10:
                continue
            score = float(np.sqrt(np.mean(res[m] ** 2)))
            if score > 0.15 * base:
                aw = np.abs(res[m])
                tot = float(aw.sum())
                pos = float(np.sum(s[m] * aw) / tot) if tot > 0 else float(np.mean(s[m]))
                cand.append((score, pos))
        if not cand:
            return fit
        cand.sort(reverse=True)
        take = cand[:max(1, min(len(cand), max_knots - len(interior)))]
        interior = np.unique(np.concatenate([np.asarray(interior, float),
                                             np.array([c[1] for c in take])]))
        A, t, lo, hi = _spline_design(s, interior, fit['lo'], fit['hi'])
        if A is None:
            return fit
        m = A.shape[1]
        coef = _ls(A, r, 1e-7)
        if coef is None:
            return fit
        new = {'t': t, 'coef': coef, 'lo': lo, 'hi': hi, 'interior': interior,
               'spl': BSpline(t, coef, _DEG, extrapolate=False)}
        rnew = r - spline_eval(new, s)
        if float(np.sqrt(np.mean(rnew ** 2))) > base * 0.995 and len(interior) > max_knots * 0.7:
            return fit
        fit = new
    return fit


# ------------------------------------------------------------------- surrogates
class SliceModel:
    """f(x) ~= K * prod_i h_i(x_i)/s_i  with h_i coordinate slices through an anchor."""

    def __init__(self, d, anchor, F, qs, sc):
        self.d = d; self.anchor = np.asarray(anchor, float); self.qs = qs; self.sc = sc
        self.F = float(F)
        num = float(np.prod(sc))
        den = float(F) ** (d - 1)
        if den == 0.0 or not math.isfinite(den):
            raise ValueError('bad anchor')
        self.K = num / den
        if not math.isfinite(self.K) or self.K == 0.0:
            raise ValueError('bad scale')

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        prod = np.ones(len(X))
        for i in range(self.d):
            prod = prod * (self.qs[i].eval(X[:, i]) / self.sc[i])
        return self.K * prod

    def integral(self):
        tot = self.K
        for i in range(self.d):
            tot *= (self.qs[i].integral / self.sc[i])
        return float(tot)



def _hinge_basis(s, ks):
    s = np.asarray(s, float)
    cols = [np.ones(len(s)), s]
    for k in ks:
        cols.append(np.maximum(0.0, s - k))
    return np.column_stack(cols)


def _hinge_ssr(s, r, ks, k):
    Bk = _hinge_basis(s, ks + [k])
    ck = _ls(Bk, r, 1e-9)
    if ck is None:
        return None, None
    return float(np.sqrt(np.mean((Bk @ ck - r) ** 2))), ck


def hinge_fit(s, r, sva, rva, maxk=8, ncand=14):
    """Greedy free-knot piecewise-linear (hinge) fit with local knot polish.

    |s-c| = 2 (s-c)_+ - (s-c), so one well-placed hinge represents a kink
    exactly; the knot position is refined by a shrinking local scan."""
    s = np.asarray(s, float); r = np.asarray(r, float)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return None
    ks = []
    B = _hinge_basis(s, ks)
    c = _ls(B, r, 1e-9)
    if c is None:
        return None
    best = float(np.sqrt(np.mean((B @ c - r) ** 2)))
    scale = max(1e-300, float(np.sqrt(np.mean(r ** 2))))
    cand = np.unique(np.concatenate([
        np.linspace(lo, hi, ncand + 2)[1:-1],
        np.quantile(s, np.linspace(0.03, 0.97, ncand))]))
    for _ in range(maxk):
        if time.time() - START > DEADLINE:
            break
        pick, pssr, pc = None, None, None
        for k in cand:
            if any(abs(k - kk) < 1e-10 for kk in ks):
                continue
            ssr, ck = _hinge_ssr(s, r, ks, k)
            if ssr is not None and (pssr is None or ssr < pssr):
                pssr, pick, pc = ssr, float(k), ck
        if pick is None or pssr is None:
            break
        # local polish of the knot position
        delta = (hi - lo) / max(ncand - 1, 1)
        for _ in range(4):
            grid = pick + delta * np.linspace(-1.0, 1.0, 9)
            bp, bs = pick, pssr
            for k in grid:
                k = float(min(max(k, lo + 1e-12), hi - 1e-12))
                if any(abs(k - kk) < 1e-10 for kk in ks):
                    continue
                ssr, _ = _hinge_ssr(s, r, ks, k)
                if ssr is not None and ssr < bs:
                    bp, bs = float(k), ssr
            if bp == pick and abs(delta) < 1e-12:
                break
            pick, pssr = bp, bs
            delta *= 0.25
        ssr, pc = _hinge_ssr(s, r, ks, pick)
        if ssr is None:
            break
        if ssr > best * 0.995 and len(ks) >= 1:
            break
        ks.append(pick); best = ssr
        if best < 1e-13 * scale:
            break
    Bf = _hinge_basis(s, ks)
    cf = _ls(Bf, r, 1e-9)
    if cf is None:
        return None
    return {'ks': ks, 'coef': cf, 'lo': lo, 'hi': hi}


class UniFit:
    """1-D least-squares fit of (s, r): Chebyshev series, cubic spline or
    trigonometric series (dominant frequency found by a scan)."""

    def __init__(self, s, r, lo=None, hi=None, maxdeg=None, max_knots=None, frac=0.2,
                 fast=False, fastdeg=None, only=None):
        s = np.asarray(s, float); r = np.asarray(r, float)
        self.s, self.r = s, r
        n = len(s)
        if lo is None:
            lo, hi = float(s.min()), float(s.max())
        self.lo, self.hi = float(lo), float(hi)
        L = max(self.hi - self.lo, 1e-300)
        if n < 10 or L < 1e-10:
            self.kind = 'cheb'; self.deg = 0; self.coef = np.array([float(np.mean(r))])
            self._mk(); return
        maxdeg = maxdeg or max(6, min(64, n // 14))
        max_knots = max_knots or max(4, min(44, n // 16))
        if fast:
            deg = fastdeg or max(4, min(26, n // 18))
            B = np.polynomial.chebyshev.chebvander(self._u(s), deg)
            c = _ls(B, r, 1e-8)
            ssr_c = 1e300 if c is None else float(np.sum((B @ c - r) ** 2))
            tt = self._trig_fit(s, r, s, r, 26, Jmax=1, ngrid=90, nref=2)
            ssr_t, ct = 1e300, None
            if tt is not None:
                self.omega, self.J = tt[1]
                Bt = self._tbasis(s)
                ct = _ls(Bt, r, 1e-9)
                if ct is not None:
                    ssr_t = float(np.sum((Bt @ ct - r) ** 2))
            hh = None
            try:
                hh = hinge_fit(s, r, s, r, maxk=2, ncand=10)
            except Exception:
                hh = None
            ssr_h = 1e300
            if hh is not None:
                ssr_h = float(np.sum((mod_hinge_eval(hh, s) - r) ** 2)) \
                    if False else float(np.sum((_hinge_basis(s, hh['ks']) @ hh['coef'] - r) ** 2))
            opts = [(ssr_c, 'cheb'), (ssr_t, 'trig'), (ssr_h, 'hinge')]
            opts.sort(key=lambda z: z[0])
            pick = opts[0][1]
            if pick == 'cheb':
                self.kind = 'cheb'; self.deg = deg
                self.coef = c if c is not None else np.zeros(deg + 1)
                if c is None:
                    self.coef[0] = float(np.mean(r))
            elif pick == 'trig':
                self.kind = 'trig'; self.tcoef = ct
            else:
                self.kind = 'hinge'; self.h = hh
            self._mk()
            return
        nv = max(10, int(n * frac))
        perm = np.random.default_rng(1234).permutation(n)
        va = perm[:nv]; tr = perm[nv:]
        St, Sv = self._u(s[tr]), self._u(s[va])

        # ---- trigonometric (dominant frequency scan) ----
        best_t = self._trig_fit(s[tr], r[tr], s[va], r[va], maxdeg, Jmax=8)

        # ---- Chebyshev, adaptive degree ----
        best_c = None
        prev = None
        for deg in range(2, maxdeg + 1, 2):
            Bt = np.polynomial.chebyshev.chebvander(St, deg)
            Bv = np.polynomial.chebyshev.chebvander(Sv, deg)
            c = _ls(Bt, r[tr], 1e-9)
            if c is None:
                break
            err = float(np.sqrt(np.mean((Bv @ c - r[va]) ** 2)))
            if best_c is None or err < best_c[0]:
                best_c = (err, deg)
            if deg > 8 and prev is not None and err > prev * 1.05 and err > best_c[0] * 2.0:
                break
            prev = err

        # ---- free-knot hinge (kinks) ----
        best_h = None
        try:
            best_h = hinge_fit(s[tr], r[tr], s[va], r[va],
                               maxk=min(8, max(2, n // 40)))
        except Exception:
            best_h = None

        # ---- spline ----
        nk = min(max_knots, max(3, n // 25))
        fit = fit_spline_dom(s[tr], r[tr], self.lo, self.hi, nk)
        fit = spline_refine(fit, s[tr], r[tr], max_knots, rounds=4)
        err_s = 1e9
        if fit is not None:
            err_s = float(np.sqrt(np.mean((spline_eval(fit, s[va]) - r[va]) ** 2)))

        cands = []
        if only is not None:
            cands = {'cheb': [(0.0 if best_c else 1e300, 'cheb', best_c[1] if best_c else None)],
                     'spl': [(0.0 if fit else 1e300, 'spl', fit)],
                     'trig': [(0.0 if best_t else 1e300, 'trig', best_t[1] if best_t else None)],
                     'hinge': [(0.0 if best_h else 1e300, 'hinge', best_h)]}[only]
        else:
            if best_c is not None:
                cands.append((best_c[0], 'cheb', best_c[1]))
            if fit is not None:
                cands.append((err_s * 1.02, 'spl', fit))
            if best_t is not None:
                cands.append((best_t[0] * 0.98, 'trig', best_t[1]))
            if best_h is not None:
                hb = _hinge_basis(s, best_h['ks']) @ best_h['coef']
                eh = float(np.sqrt(np.mean((hb - r) ** 2)))
                cands.append((eh * 0.9, 'hinge', best_h))
            cands.sort(key=lambda z: z[0])
        self.kind = cands[0][1]
        if self.kind == 'cheb':
            self.deg = cands[0][2]
            B = np.polynomial.chebyshev.chebvander(self._u(s), self.deg)
            self.coef = _ls(B, r, 1e-9)
        elif self.kind == 'spl':
            self.fit = cands[0][2]
            self.fit = self._refit_spline(s, r)
        elif self.kind == 'hinge':
            self.h = cands[0][2]
        else:
            self.omega, self.J = cands[0][2]
            B = self._tbasis(s)
            c = _ls(B, r, 1e-9)
            if c is None:
                self.kind = 'cheb'; self.deg = 0
                self.coef = np.array([float(np.mean(r))])
            else:
                self.tcoef = c
        if self.kind == 'cheb' and (self.coef is None or len(self.coef) != self.deg + 1):
            self.coef = np.zeros(self.deg + 1); self.coef[0] = float(np.mean(r))
        self._mk()

    # ---------------- trigonometric machinery ----------------
    def _trig_fit(self, str_, rtr, sva, rva, maxdeg, Jmax=4, ngrid=260, nref=2):
        L = self.hi - self.lo
        om_hi = max(6.0, (maxdeg * 0.6) * np.pi / L)
        if maxdeg < 12:
            om_hi = max(6.0, 8.0 * np.pi / L)
        om_lo = 0.6 * 2.0 * np.pi / L
        rt = rtr - rtr.mean()
        if float(np.sum(rt ** 2)) <= 0:
            return None
        grid = np.linspace(om_lo, om_hi, ngrid)
        for _ in range(nref):
            best = self._scan(str_, rt, grid)
            if best is None:
                return None
            step = (grid[1] - grid[0]) if len(grid) > 1 else 0.0
            lo = max(om_lo, best - 1.2 * step); hi_ = min(om_hi, best + 1.2 * step)
            grid = np.linspace(lo, hi_, 61)
        omega = best
        out = None
        for J in range(1, Jmax + 1):
            Bt = self._tbasis(str_, omega, J)
            Bv = self._tbasis(sva, omega, J)
            c = _ls(Bt, rtr, 1e-9)
            if c is None:
                break
            err = float(np.sqrt(np.mean((Bv @ c - rva) ** 2)))
            if out is None or err < out[0]:
                out = (err, (omega, J))
            if J > 1 and err > out[0] * 1.3:
                break
        return out

    def _scan(self, s, rt, grid):
        n = len(s)
        best, bssr = None, 1e300
        chunk = 64
        for i0 in range(0, len(grid), chunk):
            om = grid[i0:i0 + chunk]
            C = np.cos(np.outer(s, om)); S = np.sin(np.outer(s, om))
            a = np.einsum('ij,ij->j', C, C); b = np.einsum('ij,ij->j', C, S)
            c2 = np.einsum('ij,ij->j', S, S)
            p = C.T @ rt; q = S.T @ rt
            det = a * c2 - b * b
            good = det > 1e-14 * np.maximum(a * c2, 1e-300)
            if not np.any(good):
                continue
            gain = (p * p * c2 + q * q * a - 2 * b * p * q) / np.where(good, det, 1.0)
            ssr = float(np.sum(rt ** 2)) - gain
            j = int(np.argmin(np.where(good, ssr, 1e300)))
            if ssr[j] < bssr:
                bssr, best = float(ssr[j]), float(om[j])
        return best

    def _tbasis(self, s, omega=None, J=None):
        if omega is None:
            omega, J = self.omega, self.J
        s = np.asarray(s, float)
        cols = [np.ones(len(s)), (s - 0.5 * (self.lo + self.hi))]
        for j in range(1, J + 1):
            cols.append(np.cos(j * omega * s))
            cols.append(np.sin(j * omega * s))
        return np.column_stack(cols)

    # ---------------- common accessors ----------------
    def _u(self, s):
        return (2.0 * np.asarray(s, float) - self.lo - self.hi) / max(self.hi - self.lo, 1e-300)

    def _mk(self):
        if self.kind == 'cheb':
            self.dcoef = (np.polynomial.chebyshev.chebder(self.coef)
                          if len(self.coef) > 1 else np.zeros(1))
        elif self.kind == 'spl':
            self.dfit = self.fit['spl'].derivative()
        else:
            pass

    def _refit_spline(self, s, r):
        fit = fit_spline_dom(s, r, self.lo, self.hi, len(self.fit['interior']))
        return fit if fit is not None else self.fit

    def basis(self, s):
        if self.kind == 'hinge':
            return _hinge_basis(np.asarray(s, float), self.h['ks'])
        if self.kind == 'cheb':
            return np.polynomial.chebyshev.chebvander(np.clip(self._u(s), -1, 1), self.deg)
        if self.kind == 'spl':
            t = self.fit['t']; lo, hi = self.fit['lo'], self.fit['hi']
            return BSpline.design_matrix(np.clip(s, lo, hi), t, _DEG).toarray()
        return self._tbasis(s)

    def ncoef(self):
        if self.kind == 'hinge':
            return 2 + len(self.h['ks'])
        if self.kind == 'cheb':
            return self.deg + 1
        if self.kind == 'spl':
            return len(self.fit['coef'])
        return len(self.tcoef)

    def set_from_basis(self, s, c):
        if self.kind == 'hinge':
            self.h['coef'] = np.asarray(c, float)
            return
        if self.kind == 'cheb':
            self.coef = np.asarray(c, float)
        elif self.kind == 'spl':
            self.fit['coef'] = np.asarray(c, float)
            self.fit['spl'] = BSpline(self.fit['t'], self.fit['coef'], _DEG, extrapolate=False)
        else:
            self.tcoef = np.asarray(c, float)
        self._mk()

    def refit(self, s, r):
        B = self.basis(s)
        c = _ls(B, r, 1e-9)
        if c is not None:
            self.set_from_basis(s, c)

    def eval(self, s):
        s = np.asarray(s, float)
        if self.kind == 'hinge':
            return _hinge_basis(s, self.h['ks']) @ self.h['coef']
        if self.kind == 'cheb':
            return np.polynomial.chebyshev.chebval(np.clip(self._u(s), -1, 1), self.coef)
        if self.kind == 'spl':
            return spline_eval(self.fit, s)
        return self._tbasis(s) @ self.tcoef

    def deriv(self, s):
        s = np.asarray(s, float)
        if self.kind == 'hinge':
            d = np.full(len(s), self.h['coef'][1])
            for j, k in enumerate(self.h['ks']):
                d = d + self.h['coef'][2 + j] * (s > k)
            return d
        if self.kind == 'cheb':
            du = 2.0 / max(self.hi - self.lo, 1e-300)
            return du * np.polynomial.chebyshev.chebval(np.clip(self._u(s), -1, 1), self.dcoef)
        if self.kind == 'spl':
            return self.dfit(np.clip(s, self.fit['lo'], self.fit['hi']))
        d = np.zeros(len(s))
        d += self.tcoef[1]
        k = 2
        for j in range(1, self.J + 1):
            d += (-j * self.omega * np.sin(j * self.omega * s)) * self.tcoef[k]
            d += (j * self.omega * np.cos(j * self.omega * s)) * self.tcoef[k + 1]
            k += 2
        return d

    def integral(self, w):
        """E[h(sum w_i U_i)] for this h."""
        w = np.asarray(w, float)
        if self.kind == 'hinge':
            return ridge_integral(w, lambda zz: self.eval(zz), list(self.h['ks']), 1)
        if self.kind == 'cheb':
            return ridge_integral(w, lambda zz: self.eval(zz), [], self.deg)
        if self.kind == 'spl':
            return ridge_integral(w, lambda zz: self.eval(zz), list(self.fit['interior']), _DEG)
        # trigonometric: closed form
        wnz = w[np.abs(w) > 1e-13]
        d = len(wnz)
        tot = 0.0
        if d == 0:
            return float(self.tcoef[0])
        tot += self.tcoef[0]
        # the linear basis column is (s - centre), so its mean is E[s] - centre
        tot += self.tcoef[1] * (float(wnz.sum()) / 2.0 - 0.5 * (self.lo + self.hi))
        k = 2
        for j in range(1, self.J + 1):
            x = j * self.omega
            a = 1.0
            for wi in wnz:
                z = 0.5 * x * wi
                a *= (math.sin(z) / z) if abs(z) > 1e-12 else 1.0
            ph = 0.5 * x * float(wnz.sum())
            tot += self.tcoef[k] * a * math.cos(ph)
            tot += self.tcoef[k + 1] * a * math.sin(ph)
            k += 2
        return float(tot)


def _ls(B, y, ridge):
    """Stable (SVD) least squares with a Tikhonov ridge - the normal equations
    squared condition number wrecks high-degree Chebyshev fits."""
    m = B.shape[1]
    lam = float(ridge) * float(len(y))
    if lam > 0.0:
        A = np.vstack([B, math.sqrt(lam) * np.eye(m)])
        b = np.concatenate([np.asarray(y, float), np.zeros(m)])
    else:
        A, b = B, np.asarray(y, float)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        return sol
    except np.linalg.LinAlgError:
        return None


class RidgeTerm:
    def __init__(self, w, fit):
        self.w = np.asarray(w, float); self.fit = fit

    def eval(self, X):
        return self.fit.eval(np.asarray(X, float) @ self.w)


class PPModel:
    """mu + sum_k h_k(w_k . x) with Gauss-Newton refined ridge directions."""

    def __init__(self, X, y, K=4, rng=None, n_dir=14, hill=6, gn=4, quick_deg=20,
                 req=None, extra_dirs=None, val=None, gprobe=None, subspace=None):
        self.X = np.atleast_2d(np.asarray(X, float))
        self.y = np.asarray(y, float)
        self.d = self.X.shape[1]
        self.quick_deg = quick_deg
        self.mu = float(np.mean(self.y))
        self.terms = []
        self.req = req
        self.extra_dirs = [np.asarray(w, float) for w in (extra_dirs or [])]
        self.val = val
        self.gprobe = gprobe
        self.subspace = (np.asarray(subspace, float)
                         if subspace is not None and np.size(subspace) else None)
        self.val_curve = []
        rng = rng or np.random.default_rng(0)
        for it in range(int(K)):
            if time.time() - START > 10.0:
                break
            r = self.y - self.predict(self.X)
            if False and self.req is not None and it > 0 and self.gprobe is not None:
                try:
                    nd = self.gprobe(nbase=2)
                    if isinstance(nd, (tuple, list)) and len(nd) == 2 and isinstance(nd[1], int):
                        nd = nd[0]
                    for z in (nd or []):
                        z = np.asarray(z, float).ravel()
                        if z.size == self.d and np.linalg.norm(z) > 1e-12:
                            self.extra_dirs.insert(0, z)
                except Exception:
                    pass
            w = self._best_dir(r, rng, n_dir)
            if w is None:
                break
            w = self._gn(w, r, iters=gn)
            if self.req is not None:
                w = self._path_refine(w, r)
            r = self.y - self.predict(self.X)
            fit = self._uni(self.X @ w, r, w)
            self.terms.append(RidgeTerm(w, fit))
            if self.val is not None:
                Xv, yv = self.val
                self.val_curve.append(float(np.sqrt(np.mean((self.predict(Xv) - yv) ** 2))))
            if float(np.sqrt(np.mean((self.y - self.predict(self.X)) ** 2))) \
                    < 1e-13 * max(1.0, float(np.std(self.y))):
                break
        try:
            self._joint()
        except Exception:
            pass
        if self.val is not None and self.val_curve:
            best = min(self.val_curve)
            kstar = len(self.val_curve)
            for k, v in enumerate(self.val_curve):
                if v <= best * 1.05 + 1e-300:
                    kstar = k + 1
                    break
            if kstar < len(self.terms):
                self.terms = self.terms[:kstar]
        self._backfit(3)
        self.resid = self.y - self.predict(self.X)

    def _uni(self, s, r, w=None, fast=False, only=None):
        n = len(s)
        if w is not None:
            lo = float(np.minimum(0.0, np.sum(np.minimum(w, 0.0))))
            hi = float(np.maximum(0.0, np.sum(np.maximum(w, 0.0))))
        else:
            lo, hi = None, None
        return UniFit(s, r, lo, hi, maxdeg=max(6, min(64, n // 14)),
                      max_knots=max(4, min(44, n // 16)), fast=fast, only=only)

    def _subspace_grid(self):
        """Systematic scan of directions inside the gradient subspace: for a
        sum of J ridges the true directions live in that J-dimensional span,
        so a grid over it finds them where random probing in R^d cannot."""
        if self.subspace is None or self.subspace.shape[1] == 0:
            return []
        r = self.subspace.shape[1]
        out = []
        if r == 1:
            out.append(self.subspace[:, 0] / np.linalg.norm(self.subspace[:, 0]))
        elif r == 2:
            for a in np.linspace(0.0, np.pi, 25):
                th = np.array([math.cos(a), math.sin(a)])
                v = self.subspace @ th
                nn = np.linalg.norm(v)
                if nn > 1e-12:
                    out.append(v / nn)
        elif r == 3:
            k = 48
            golden = math.pi * (3.0 - math.sqrt(5.0))
            for i in range(k):
                z = 1.0 - 2.0 * (i + 0.5) / k
                rr = math.sqrt(max(0.0, 1.0 - z * z))
                a = golden * i
                th = np.array([rr * math.cos(a), rr * math.sin(a), z])
                v = self.subspace @ th
                nn = np.linalg.norm(v)
                if nn > 1e-12:
                    out.append(v / nn)
        else:
            for _ in range(3 * r):
                th = rng_default().normal(size=r)
                v = self.subspace @ th
                nn = np.linalg.norm(v)
                if nn > 1e-12:
                    out.append(v / nn)
        return out

    def _hess_dirs(self, r):
        """Top eigenvectors of the quadratic-fit Hessian: ridge directions."""
        n, d = self.X.shape
        need = (d * (d + 1)) // 2 + d + 1
        if n < need + 8:
            return []
        Xc = self.X - self.X.mean(axis=0)
        cols = [np.ones((n, 1))] + [Xc[:, i] for i in range(d)]
        for i in range(d):
            for j in range(i, d):
                cols.append(Xc[:, i] * Xc[:, j])
        A = np.column_stack(cols)
        c, *_ = np.linalg.lstsq(A, r, rcond=None)
        H = np.zeros((d, d))
        k = d + 1
        for i in range(d):
            for j in range(i, d):
                H[i, j] += c[k] * (1.0 if i == j else 0.5)
                H[j, i] = H[i, j]
                k += 1
        try:
            ev, evec = np.linalg.eigh(H)
        except np.linalg.LinAlgError:
            return []
        order = np.argsort(-np.abs(ev))
        out = []
        for idx in order[:3]:
            nn = np.linalg.norm(evec[:, idx])
            if nn > 1e-12 and np.abs(ev[idx]) > 1e-10 * max(np.abs(ev).max(), 1e-300):
                out.append(evec[:, idx] / nn)
        return out

    def _quick(self, s, r, w=None):
        if w is None:
            lo, hi = None, None
        else:
            lo = float(np.minimum(0.0, np.sum(np.minimum(w, 0.0))))
            hi = float(np.maximum(0.0, np.sum(np.maximum(w, 0.0))))
        return UniFit(s, r, lo, hi, fast=True, fastdeg=self.quick_deg)

    def _best_dir(self, r, rng, n_dir):
        cands = [np.eye(self.d)[i] for i in range(self.d)]
        if len(self.X) > self.d + 3:
            A = np.column_stack([self.X, np.ones(len(self.X))])
            c, *_ = np.linalg.lstsq(A, r, rcond=None)
            nn = np.linalg.norm(c[:-1])
            if nn > 1e-12:
                cands.append(c[:-1] / nn)
        cands.extend(self._hess_dirs(r))
        for w in self.extra_dirs:
            nn = np.linalg.norm(w)
            if nn > 1e-12:
                cands.append(np.asarray(w, float) / nn)
        for t in self.terms:
            cands.append(t.w)
        for v in self._subspace_grid():
            cands.append(v)
        for _ in range(n_dir):
            v = rng.normal(size=self.d)
            if self.subspace is not None and self.subspace.shape[1] > 0:
                v = self.subspace @ rng.normal(size=self.subspace.shape[1]) \
                    + 0.25 * rng.normal(size=self.d)
            nn = np.linalg.norm(v)
            if nn > 1e-12:
                cands.append(v / nn)
        best, bw = 1e300, None
        for w in cands:
            s = self.X @ w
            if np.ptp(s) < 1e-9:
                continue
            f = self._quick(s, r, w)
            if f is None:
                continue
            ssr = float(np.sum((f.eval(s) - r) ** 2))
            if ssr < best:
                best, bw = ssr, w
        if bw is None:
            return None
        # local random hill climb on the quick fit
        step = 0.4
        for _ in range(6):
            improved = False
            for _ in range(8):
                v = rng.normal(size=self.d)
                if self.subspace is not None and self.subspace.shape[1] > 0:
                    v = self.subspace @ rng.normal(size=self.subspace.shape[1])
                nn = np.linalg.norm(v)
                if nn < 1e-12:
                    continue
                cand = bw + step * v / nn
                nn2 = np.linalg.norm(cand)
                if nn2 < 1e-12:
                    continue
                cand /= nn2
                s = self.X @ cand
                if np.ptp(s) < 1e-9:
                    continue
                f = self._quick(s, r, cand)
                if f is None:
                    continue
                ssr = float(np.sum((f.eval(s) - r) ** 2))
                if ssr < best * (1 - 1e-12):
                    bw, best = cand, ssr
                    improved = True
                    break
            if not improved:
                step *= 0.5
                if step < 2e-3:
                    break
        return bw

    def _gn(self, w, r, iters=6):
        """Gauss-Newton on (ridge direction, h coefficients) for the residual r."""
        fit = self._uni(self.X @ w, r, w, fast=True)
        base = float(np.sum((fit.eval(self.X @ w) - r) ** 2))
        for _ in range(iters):
            s = self.X @ w
            res = r - fit.eval(s)
            B = fit.basis(s)
            hp = fit.deriv(s)
            rad = (self.X @ w)[:, None]
            Jw = hp[:, None] * (self.X - w[None, :] * rad)
            J = np.hstack([Jw, B])
            try:
                sol, *_ = np.linalg.lstsq(J, res, rcond=None)
            except np.linalg.LinAlgError:
                break
            dw = sol[:self.d]
            nd = float(np.linalg.norm(dw))
            if not math.isfinite(nd) or nd < 1e-16:
                break
            bestw, bestssr = None, base
            for frac in (1.0, 0.5, 0.25, 0.1, 0.04):
                wn = w + frac * dw
                nn = np.linalg.norm(wn)
                if nn < 1e-12:
                    continue
                wn = wn / nn
                f2 = self._uni(self.X @ wn, r, wn, fast=True)
                ssr = float(np.sum((f2.eval(self.X @ wn) - r) ** 2))
                if ssr < bestssr * (1 - 1e-10):
                    bestw, bestssr = wn, ssr
                    break
            if bestw is None:
                break
            w, base, fit = bestw, bestssr, self._uni(self.X @ bestw, r, bestw, fast=True)
        return w

    def _path_refine(self, w, r):
        """Sample the ridge line at nested Chebyshev-Lobatto s positions,
        escalating the resolution while the fitted degree demands it."""
        have = set()
        for m in (17, 33, 65, 129):
            if time.time() - START > 9.0:
                break
            ts = (1.0 - np.cos(np.pi * np.arange(m) / (m - 1))) / 2.0
            new = np.array([t for t in ts if round(float(t), 12) not in have])
            if len(new) == 0:
                continue
            Xe, ye = self.req(w, new)
            if Xe is None or len(Xe) == 0:
                break
            for t in new:
                have.add(round(float(t), 12))
            self.X = np.vstack([self.X, Xe])
            self.y = np.concatenate([self.y, ye])
            r = self.y - self.predict(self.X)
            w = self._gn(w, r, iters=3)
            fit = self._uni(self.X @ w, r, w)
            if fit is None or m >= 65:
                break
            if fit.kind == 'cheb' and fit.deg <= m - 9:
                break
            if fit.kind in ('trig', 'hinge'):
                break
        return w

    def _joint(self):
        """Fit all ridge coefficients (and the level) jointly - far better
        conditioning than coordinate descent for correlated ridge terms."""
        n = len(self.X)
        cols = [np.ones((n, 1))]
        blocks = []
        for t in self.terms:
            B = np.asarray(t.fit.basis(self.X @ t.w), float)
            if B.shape[1] > 1:
                B = B[:, 1:]
            cols.append(B); blocks.append(B.shape[1])
        A = np.hstack(cols)
        c = _ls(A, self.y - self.mu, 1e-7)
        if c is None:
            return
        self.mu = float(self.mu) + float(c[0])
        off = 1
        for j, t in enumerate(self.terms):
            m = blocks[j]
            full = np.concatenate([[0.0], np.asarray(c[off:off + m], float)])
            try:
                t.fit.set_from_basis(self.X @ t.w, full)
            except Exception:
                pass
            off += m

    def _backfit(self, sweeps, gn_last=False):
        for sw in range(max(1, int(sweeps))):
            if time.time() - START > 13.0:
                break
            for j in range(len(self.terms)):
                w = self.terms[j].w
                pred = np.zeros(len(self.y))
                for k2, t2 in enumerate(self.terms):
                    if k2 != j:
                        pred = pred + t2.eval(self.X)
                rj = self.y - self.mu - pred
                if (not gn_last) or sw == sweeps - 1:
                    w = self._gn(w, rj, iters=4)
                fit = self._uni(self.X @ w, rj, w, only=self.terms[j].fit.kind)
                if fit is None or not math.isfinite(float(np.sum(fit.eval(self.X @ w)))):
                    fit = self._uni(self.X @ w, rj, w)
                self.terms[j] = RidgeTerm(w, fit)
            try:
                self._joint()
            except Exception:
                pass

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        out = np.full(len(X), self.mu)
        for t in self.terms:
            out = out + t.eval(X)
        return out

    def integral(self):
        tot = self.mu
        for t in self.terms:
            tot += t.fit.integral(t.w)
        return float(tot)


class PolyModel:
    def __init__(self, X, y, deg=3):
        self.powers = _tpowers(X.shape[1], deg)
        X = np.atleast_2d(np.asarray(X, float))
        self.Afun = lambda Z: np.column_stack(
            [np.prod(np.asarray(Z, float) ** np.array(p), axis=1) for p in self.powers])
        A = self.Afun(X)
        m = A.shape[1]
        lam = 1e-9 * float(len(X)) * max(1.0, float(np.mean(np.abs(A))))
        self.coef = np.linalg.solve(A.T @ A + lam * np.eye(m), A.T @ np.asarray(y, float))
        self.rss = float(np.sum((A @ self.coef - y) ** 2))

    def predict(self, X):
        return self.Afun(np.atleast_2d(np.asarray(X, float))) @ self.coef

    def integral(self):
        tot = 0.0
        for p, c in zip(self.powers, self.coef):
            mm = 1.0
            for e in p:
                mm /= (e + 1.0)
            tot += c * mm
        return float(tot)


def _tpowers(d, deg):
    out = []

    def rec(prefix, remaining):
        if len(prefix) == d:
            out.append(tuple(prefix)); return
        for e in range(min(deg, remaining) + 1):
            rec(prefix + [e], remaining - e)

    rec([], deg)
    return out


# ----------------------------------------------------------------- driver
class _BudgetError(RuntimeError):
    pass


class Sampler:
    def __init__(self, d, seed):
        from scipy.stats import qmc
        self.eng = qmc.Sobol(d=d, scramble=True, seed=int(seed) % 1000)
        self.n = 0

    def next(self, m):
        m = int(m)
        if m <= 0:
            return np.zeros((0, self.eng.dim))
        pts = self.eng.random(m)
        self.n += m
        return np.clip(pts, 0.0, 1.0)


def grad_probe(oracle, X, y, d, nbase=3, delta=0.003, fscale=1.0, model=None):
    """Richardson-extrapolated central differences -> principal gradient directions.

    For a sum of ridge terms the gradients all live in span{w_k}, so the top
    right singular vectors of the gradient matrix are exactly the ridge
    directions (up to the finite-difference error).
    """
    n = len(X)
    nb = int(min(nbase, n))
    idx = np.linspace(0, n - 1, nb).astype(int)
    bases = X[idx]
    rows = []
    for b in bases:
        pts = [b.reshape(1, -1)]
        for i in range(d):
            for sgn in (1.0, -1.0):
                for h in (delta, 0.5 * delta):
                    p = b.copy().astype(float)
                    p[i] = float(np.clip(p[i] + sgn * h, 0.0, 1.0))
                    pts.append(p.reshape(1, -1))
        pts = np.vstack(pts)
        v = np.asarray(oracle.query(pts), float)
        if model is not None:
            v = v - np.asarray(model.predict(pts), float)
        g = np.zeros(d)
        k = 1
        for i in range(d):
            lo1, hi1, lo2, hi2 = v[k], v[k + 1], v[k + 2], v[k + 3]
            k += 4
            d1 = (hi1 - lo1) / (2.0 * delta)
            d2 = (hi2 - lo2) / delta
            g[i] = (4.0 * d2 - d1) / 3.0
        if np.all(np.isfinite(g)) and np.linalg.norm(g) > 1e-13 * fscale:
            rows.append(g)
    if not rows:
        return [], 0, None
    G = np.asarray(rows)
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    dirs = []
    for k in range(min(len(S), d)):
        if S[k] > 1e-6 * S[0]:
            dirs.append(Vt[k])
    keep = [k for k in range(min(len(S), d)) if S[k] > 3e-3 * S[0]]
    sub = Vt[:len(keep)].T if keep else None
    return dirs, int(len(rows) * (4 * d + 1)), sub


def solve(oracle, d, budget, seed, verbose=False):
    global START
    START = time.time()
    def log(*a):
        if verbose:
            print('[solve]', *a, file=sys.stderr)

    d = int(d); budget = int(budget)
    rng = np.random.default_rng(12345 + (int(seed) % 100000))
    samp = Sampler(d, seed)
    n_pilot = int(min(384, max(8, budget // 5)))
    X = samp.next(n_pilot)
    y = np.asarray(oracle.query(X), float)
    used = n_pilot
    STORE = [[np.asarray(X, float).copy()], [np.asarray(y, float).copy()]]

    class GuardOracle:
        """Never lets a stage spend points we do not have."""
        def __init__(self, inner, used0, store):
            self.inner = inner; self.used = int(used0); self.store = store

        def query(self, pts):
            pts = np.atleast_2d(np.asarray(pts, float))
            if len(pts) == 0:
                return np.zeros(0)
            if self.used + len(pts) > budget:
                raise _BudgetError('over budget')
            v = np.asarray(self.inner.query(pts), float)
            self.used += len(pts)
            self.store[0].append(np.asarray(pts, float))
            self.store[1].append(np.asarray(v, float))
            return v

    oracle = GuardOracle(oracle, used, STORE)
    fscale = float(np.max(np.abs(y))) or 1.0
    log('pilot', n_pilot, 'fscale', fscale)

    try:
        return _solve_body(oracle, d, budget, seed, verbose, log, rng, samp, X, y,
                           used, fscale, n_pilot, STORE)
    except _BudgetError:
        if verbose:
            log('budget guard tripped; plain mean fallback')
        v = np.concatenate(STORE[1])
        return float(np.mean(v)) if len(v) else 0.0
    except Exception:
        if verbose:
            log('unexpected failure; plain mean fallback')
        v = np.concatenate(STORE[1])
        return float(np.mean(v)) if len(v) else 0.0


def _solve_body(oracle, d, budget, seed, verbose, log, rng, samp, X, y, used, fscale,
                n_pilot, STORE):
    if d == 1:
        try:
            q = Adaptive1D(lambda t: np.asarray(
                oracle.query(np.asarray(t).reshape(-1, 1)), float), budget - used)
            return float(q.integral)
        except Exception:
            return float(np.mean(y))

    n_cv = int(min(640, max(32, budget // 4)))

    # ---- stage 1: cheap separability probe -------------------------------
    ai = int(np.argmax(np.abs(y)))
    anchor = X[ai].copy()
    F = float(y[ai])
    sep_rel, sep_model = 1e9, None
    room = budget - used - n_cv - 64
    probe_total = int(min(room, d * 110 + 8))
    if probe_total >= 2 * _K * d + 1 and abs(F) > 1e-10 * fscale:
        m0, u0 = _build_slices(oracle, d, anchor, F, X, y, used,
                               used + probe_total, budget)
        if m0 is not None:
            sep_rel = float(np.sqrt(np.mean((m0.predict(X) - y) ** 2))) / fscale
            sep_model, used = m0, u0
            log('probe rel', round(sep_rel, 6), 'used', used)

    # ---- stage 2: rival surrogates on a held-out split of the pilot ------
    rgen = np.random.default_rng(777)
    n_ho = max(24, n_pilot // 5)
    Xtr, ytr = X[:-n_ho], y[:-n_ho]
    Xva, yva = X[-n_ho:], y[-n_ho:]
    rel_pp = 1e9
    try:
        ppv = PPModel(Xtr, ytr, K=min(3, max(1, d // 3)), rng=rgen, quick_deg=14, hill=3)
        rel_pp = float(np.sqrt(np.mean((ppv.predict(Xva) - yva) ** 2))) / fscale
    except Exception as exc:
        log('pp fail', exc)
    rel_poly = 1e9
    try:
        pov = PolyModel(Xtr, ytr, deg=3 if d <= 4 else 2)
        rel_poly = float(np.sqrt(np.mean((pov.predict(Xva) - yva) ** 2))) / fscale
    except Exception as exc:
        log('poly fail', exc)
    rel_rival = min(rel_pp, rel_poly)
    log('rivals pp', round(rel_pp, 6), 'poly', round(rel_poly, 6))

    take_sep = (sep_model is not None and
                (sep_rel < 0.05 or (sep_rel < 0.6 and sep_rel < 0.6 * rel_rival)))
    log('take_sep', take_sep)

    model = None
    if take_sep:
        cap = budget - n_cv
        per = min((cap - used) // d, 430)
        if per >= 2 * _K:
            m1, u1 = _build_slices(oracle, d, anchor, F, X, y, used,
                                   used + d * per, budget)
            if m1 is not None:
                rel1 = float(np.sqrt(np.mean((m1.predict(X) - y) ** 2))) / fscale
                log('refined sep rel', round(rel1, 8), 'used', u1)
                if rel1 <= sep_rel * 5 + 1e-12:
                    sep_model, used, sep_rel = m1, u1, min(rel1, sep_rel)
        model = sep_model
    else:
        # ---- stage 3: general path ---------------------------------------
        allX = [X]; ally = [y]
        nfit_target = int(min(1152, max(384, budget - 640)))
        extra = min(nfit_target - used, budget - used - n_cv - 64)
        if extra > 0:
            Xe = samp.next(extra)
            ye = np.asarray(oracle.query(Xe), float)
            allX.append(Xe); ally.append(ye)
            used += extra
        dirs, sub = [], None
        try:
            nb = 6
            while nb > 0 and used + nb * (4 * d + 1) > budget - 64:
                nb -= 1
            if nb > 0:
                dirs, nu, sub = grad_probe(oracle, X, y, d, nbase=nb, delta=0.006,
                                           fscale=fscale)
                used += nu
                log('grad dirs', len(dirs))
        except Exception as exc:
            log('grad fail', exc)
        Xf = np.vstack(allX); yf = np.concatenate(ally)
        state = {'used': used}

        def req(w, ts):
            w = np.asarray(w, float)
            ts = np.asarray(ts, float)
            if len(ts) == 0:
                return None, None
            A = (w > 0).astype(float); B = (w < 0).astype(float)
            t = ts[:, None]
            Xp = A[None, :] * (1 - t) + B[None, :] * t
            if state['used'] + len(Xp) > budget:
                return None, None
            ye = np.asarray(oracle.query(Xp), float)
            state['used'] += len(Xp)
            allX.append(Xp); ally.append(ye)
            return Xp, ye

        n_ho2 = max(48, len(Xf) // 6)
        Xtr2, ytr2 = Xf[:-n_ho2], yf[:-n_ho2]
        Xva2, yva2 = Xf[-n_ho2:], yf[-n_ho2:]
        bestM, bestRel, bestName = None, 1e9, None
        try:
            m = PPModel(Xtr2, ytr2, K=min(6, d + 2), rng=rgen, req=req,
                        extra_dirs=dirs, val=(Xva2, yva2))
            bestRel = float(np.sqrt(np.mean((m.predict(Xva2) - yva2) ** 2))) / fscale
            bestM, bestName = m, 'pp'
        except Exception as exc:
            log('pp2 fail', exc)
        try:
            Xf2 = np.vstack(allX); yf2 = np.concatenate(ally)
            po = PolyModel(Xf2, yf2, deg=3 if d <= 4 else 2)
            rel_po = float(np.sqrt(np.mean((po.predict(Xva2) - yva2) ** 2))) / fscale
            if rel_po < bestRel:
                bestRel, bestM, bestName = rel_po, po, 'poly'
        except Exception as exc:
            log('poly2 fail', exc)
        model = bestM
        used = state['used']
        X = np.vstack(allX); y = np.concatenate(ally)
        log('chose', bestName, 'rel', bestRel, 'used', used)

    # ---- stage 4: control variate on fresh QMC points --------------------
    n_cv = min(n_cv, budget - used)
    Xc = samp.next(n_cv)
    yc = np.asarray(oracle.query(Xc), float) if len(Xc) else np.zeros(0)
    used += len(Xc)
    est = None
    if model is not None and len(Xc) > 0:
        try:
            r = yc - model.predict(Xc)
            rel_cv = float(np.sqrt(np.mean(r ** 2))) / fscale
            sig = float(np.std(yc)) / fscale
            iint = float(model.integral())
            log('cv rel', rel_cv, 'sig', round(sig, 4), 'model int', iint)
            if rel_cv < 0.6 * max(sig, 1e-12):
                est = iint + float(np.mean(r))
        except Exception as exc:
            log('cv fail', exc)
    if est is None or not math.isfinite(est):
        est = float(np.mean(np.concatenate([y, yc]))) if len(yc) else float(np.mean(y))
    if not math.isfinite(est):
        est = 0.0
    log('est', est, 'used', used)
    return float(est)


def _build_slices(oracle, d, anchor, F, X, y, used, cap, budget=None):
    total = int(cap) - int(used)
    if budget is not None:
        total = min(total, int(budget) - int(used) - 1)
    if total < 2 * _K * d + 1:
        return None, used
    per = (total - 1) // d
    anchor = np.asarray(anchor, float).copy()
    if budget is not None and used + 1 > budget:
        return None, used
    Fv = float(np.asarray(oracle.query(anchor.reshape(1, -1)), float).ravel()[0])
    used += 1
    qs = []
    for i in range(d):
        def mk(t, i=i):
            t = np.asarray(t, float)
            if len(t) == 0:
                return np.zeros(0)
            P = np.repeat(anchor[None, :], len(t), axis=0).astype(float)
            P[:, i] = t
            return np.asarray(oracle.query(P), float)
        qs.append(Adaptive1D(mk, per))
        used += qs[-1].nodes
    sc = [max(q.scale, 1e-300) for q in qs]
    try:
        m = SliceModel(d, anchor, Fv, qs, sc)
    except Exception:
        return None, used
    return m, used


# ---------------------------------------------------------------- protocol
def main():
    line = sys.stdin.readline()
    init = json.loads(line)
    if init.get('type') != 'init':
        raise SystemExit('missing init')
    d = int(init['dimension']); budget = int(init['budget'])
    seed = int(init.get('seed', 0))

    def query_batch(pts):
        pts = np.asarray(pts, float)
        out = []
        start = 0
        n = len(pts)
        while start < n:
            chunk = pts[start:start + 512]
            sys.stdout.write(json.dumps({'type': 'query', 'points': chunk.tolist()}) + '\n')
            sys.stdout.flush()
            ln = sys.stdin.readline()
            if not ln:
                raise SystemExit('eof')
            ans = json.loads(ln)
            if ans.get('type') != 'values':
                raise SystemExit('bad reply')
            vals = ans['values']
            if len(vals) != len(chunk):
                raise SystemExit('length mismatch')
            out.extend(float(v) for v in vals)
            start += 512
        return np.asarray(out, float)

    class Oracle:
        def __init__(self, budget):
            self.budget = int(budget); self.used = 0

        def query(self, pts):
            pts = np.atleast_2d(np.asarray(pts, float))
            if len(pts) == 0:
                return np.zeros(0)
            pts = np.clip(pts, 0.0, 1.0)
            if self.used + len(pts) > self.budget:
                raise RuntimeError('budget exceeded')
            v = query_batch(pts)
            self.used += len(pts)
            return v

    est = solve(Oracle(budget), d, budget, seed, verbose=bool(sys.argv[1:] and sys.argv[1] == '-v'))
    sys.stdout.write(json.dumps({'type': 'result', 'estimate': float(est)}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
