"""Recognize a few particularly constrained numerical error shapes."""

import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import zeta

from quadrature import match_quadrature
from sparse import Sparse, lognormal


def series_coefficients():
    # The even Taylor coefficients of cosh(z)/(sinh(z)/z), and of
    # 1/(sinh(z)/z). Simpson is a combination of two trapezoid rules.
    n = 54
    den = np.array([1./math.factorial(2*j+1) for j in range(n)])
    cosh = np.array([1./math.factorial(2*j) for j in range(n)])
    a, b = np.ones(n), np.ones(n)
    for j in range(1, n):
        a[j] = cosh[j]-np.dot(a[:j][::-1], den[1:j+1])
        b[j] = -np.dot(b[:j][::-1], den[1:j+1])
    c = a*(4.*4.**(-np.arange(n))-1.)/3.
    return (a[1:]/a[1], b[1:]/b[1], c[2:]/c[2])


QUAD_COEF = series_coefficients()
FD1_COEF = np.array([2./math.factorial(j+2) for j in range(29)])
FD2_COEF = np.array([6./math.factorial(2*j+3) for j in range(20)])
FD4_COEF = np.array([(2.**(2*j+4)-4.)*10./math.factorial(2*j+5) for j in range(20)])
RK_COEF = {p: np.array([1./math.prod(range(p+2, p+2+j)) for j in range(25)])
           for p in (1, 2, 3, 4)}


class Matcher(Sparse):
    def feature(self, func, params):
        values = np.asarray(func(*params))
        if values.ndim == 1:
            values = values[:, None]
        return self.w @ (values[1:]-values[0]), -values[0]

    def linear(self, func, params):
        D, t = self.feature(func, params)
        if not np.all(np.isfinite(D)):
            return None
        c = np.linalg.lstsq(D, self.yw, rcond=1e-13)[0]
        return D, t, c, D@c-self.yw

    def save(self, func, p, pr, name, width=0., ratios=None):
        shape = self.linear(func, p)
        if shape is None:
            return False
        D, t, c, r = shape
        ec = max(self.noise, width)
        if np.linalg.norm(r) > max(2e-15, 6*ec*max(1., np.linalg.norm(c))):
            return False
        it, jt = [], []
        for j, k in enumerate(p):
            h = 4.0e-6 * max(1., abs(k))
            dr = np.zeros(len(p))
            dr[j] = h
            dp, tp = self.feature(func, p+dr)
            dm, tm = self.feature(func, p-dr)
            it.append((dp-dm) @ c/(2*h))
            jt.append((tp-tm) @ c/(2*h))
        J = np.column_stack([D, *it])
        tt = np.r_[t, jt]
        if not np.all(np.isfinite(J)):
            return False
        old = len(self.post.pieces)
        self.record(c, D, J, t, tt, pr, name, ratios, width)
        return len(self.post.pieces) > old

    def scalar(self, func, lo, hi, pr, name, *, nodes=27, ratios=None, width=0.):
        points = np.linspace(lo, hi, nodes)

        def target(p):
            fit = self.linear(func, [p])
            return np.linalg.norm(fit[3]) if fit is not None else 2.

        rv = np.array([target(v) for v in points])
        if np.min(rv) > .028:
            return
        ix = np.flatnonzero((rv <= np.r_[np.inf, rv[:-1]]) & (rv <= np.r_[rv[1:], np.inf]))
        for j in ix[np.argsort(rv[ix])[:3]]:
            left = points[max(0, j-1)]
            right = points[min(j+1, len(rv)-1)]
            opt = minimize_scalar(target, bounds=(left, right), method="bounded",
                                  options={"xatol": 2e-13, "maxiter": 62})
            pp = opt.x
            if opt.fun > .0001:
                continue
            # Polish the profile least-squares solution without a relative
            # stopping tolerance tied to the size of the shape parameter.
            for _ in range(8):
                fit = self.linear(func, [pp])
                residual = fit[3]
                delta = 2e-5*max(1., abs(pp))
                dj = (self.linear(func, [pp+delta])[3] -
                      self.linear(func, [pp-delta])[3])/(2*delta)
                den = np.dot(dj,dj)
                if den < 1e-27:
                    break
                v = float(np.clip(pp - np.dot(residual, dj)/den, left, right))
                if abs(v-pp) <= 4e-15:
                    break
                pp = v
            self.save(func, np.array([pp]), pr(pp), name, width, ratios)

    def multidim(self, func, lower, upper, axes, prior, name, *,
                 width=0., gate=.005, max_seeds=5):
        lo, up = np.array(lower), np.array(upper)
        candidates = np.column_stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")])

        def residual(p):
            v = self.linear(func, p)
            return v[3] if v is not None else np.ones(self.d)

        err = np.array([np.linalg.norm(residual(p)) for p in candidates])
        seeds = []
        for i in np.argsort(err):
            if err[i] > gate:
                break
            p = candidates[i]
            if all(np.linalg.norm((p-s)/(up-lo)) > .085 for s in seeds):
                seeds.append(p)
            if len(seeds) >= max_seeds:
                break
        for p in seeds:
            fit = least_squares(residual, p, jac="3-point", bounds=(lo, up),
                                x_scale="jac", gtol=1e-15, xtol=1e-12, ftol=1e-13,
                                max_nfev=85)
            if self.save(func, fit.x, prior(*fit.x), name, width):
                break


def elementary(m):
    u = np.exp(m.g)
    v = u*u
    poly = np.polynomial.polynomial.polyval
    families = [
        (u, u, FD1_COEF, -3.2, 3.2, .018),
        (v, v, FD2_COEF, -14., 12., .028),
        (v*v, v, FD4_COEF, -8.8, 10., .019),
        (v, v, QUAD_COEF[0], -4.55, 4.55, .023),
        (v, v, QUAD_COEF[1], -4.55, 4.55, .023),
        (v*v, v, QUAD_COEF[2], -4.55, 4.55, .023),
    ]
    for base, scale, coeff, lo, hi, mass in families:
        m.scalar(lambda a: base*poly(a*scale, coeff), lo, hi,
                 lambda a: mass/(hi-lo), "exact_stencil")


def vanishing(m, orders):
    g = m.g

    def func(a, b):
        return np.exp(-a*np.expm1(np.minimum(685., -b*g)))

    m.scalar(lambda a: func(a, 1.), .045, 15., lambda a: .028*lognormal(a, 1.5, 1.00),
             "exact_flat", nodes=36)
    if orders:
        leading = [p for i,j,k,p in orders if i==0]
        flat_gate = max(leading, default=1.) >= .60
    else:
        flat_gate = False
    if flat_gate:
        mass = .043 if m.d == 4 else .028
        m.multidim(lambda k,b: func(k/b,b), [.018, .23], [25., 2.55],
                   [np.geomspace(.043, 17.0, 22), np.geomspace(.27, 2.45, 11)],
                   lambda k,b: mass*lognormal(k/b,1.30,1.03)*lognormal(b,.87,.59)/b,
                   "exact_flat", gate=.061, max_seeds=5)


def discrete_error(m, orders):
    if m.d != 4:
        return
    u = np.exp(m.g)
    poly = np.polynomial.polynomial.polyval
    xinv = np.exp(-m.g)
    p_obs = float(np.median([p for _,_,_,p in orders])) if orders else 1.5

    def frac_log(x):
        return np.divide(np.log1p(x), x, out=np.ones_like(x), where=x != 0)

    def frac_exp(x):
        return np.divide(np.expm1(x), x, out=np.ones_like(x), where=x != 0)

    ps = [p for p in [1, 2, 3, 4] if .36*p < p_obs < 2.5*p]
    for p in ps:
        factorial = math.factorial(p+1)
        def rk_base(lam):
            z = lam*u
            v = np.exp(-z)*poly(z, RK_COEF[p])
            R = np.maximum(-.9999999, -v*z**(p+1)/factorial)
            return u**p*v*frac_log(R)

        def rke(lam, loss):
            s = rk_base(lam)
            return s * frac_exp(np.minimum(loss*s, 120.))

        def rk_prior(lam, loss):
            if lam == 0. or loss == 0.:
                return 0.
            coarse = -loss*factorial / lam**(p+1)
            if not 1.5 < coarse < 650. or coarse*abs(lam) >= 42.:
                return 0.
            n = math.log(coarse)
            return (.024*math.exp(-.5*((n-2.55)/1.21)**2-.5*(lam/.62)**2)
                    /(2.*math.pi*1.21*.62*abs(loss)))

        lm = .93 if p == 1 else (1.53 if p < 4 else 2.15)
        levels = np.geomspace(8.e-6, 3.8, 10)
        lows = [-lm, -9.]
        ups = [1.52, 4.7 if p % 2 == 0 else -.00000002]
        zs = np.r_[-.95*lm, -.65*lm, -.40*lm, -.235*lm, -.12*lm, -.05*lm, -.017*lm,
                    .017, .045, .09, .16, .25, .39, .62, .97, 1.44]
        levels = np.r_[-levels, levels] if p % 2 == 0 else -levels
        m.multidim(rke, lows, ups, [zs, levels], rk_prior,
                   "exact_rk", gate=.009, max_seeds=6)

    for shift, mass in [(0., .009), (.5, .011), (1., .022), (1.5, .006), (2., .007)]:
        def tail(p, k):
            r = np.exp(k)
            return zeta(1.+p, r*xinv+shift)/zeta(1.+p, r+shift)

        m.multidim(tail, [.099, math.log(1.6)], [7.65, math.log(450.)],
                   [np.sort(np.r_[np.geomspace(.135,6.9,19), np.clip(p_obs,.102,7.6)]),
                    np.log([2.1, 5., 12., 32., 85., 220.])],
                   lambda p,k: mass*lognormal(p,1.23,.84)*math.exp(-.5*((k-2.8)/1.31)**2)
                   /(1.31*math.sqrt(2*math.pi)), "exact_series", gate=.004, max_seeds=4)

    # With five observations, the shift in an inverse-power tail is also
    # identifiable when all three nonlinear parameters are well conditioned.
    increments = np.diff(m.post.y)
    if .20 < p_obs < 6.5 and (np.all(increments >= 0.) or np.all(increments <= 0.)):
        def shifted_tail(p, center, h2):
            r = 1./np.sqrt(h2)
            return zeta(1.+p, r*(xinv+center)+.5)/zeta(1.+p, r*(1.+center)+.5)

        def shifted_prior(p, c, h2):
            a = .5+c/math.sqrt(h2)
            if not -.75 < a < 3.85:
                return 0.
            k = -.5*math.log(h2)
            return (.039*lognormal(p,1.30,.84)
                    * math.exp(-.5*((k-2.8)/1.24)**2-.5*((a-.92)/1.04)**2)
                    /(4*math.pi*1.24*1.04*h2**1.5))

        m.multidim(shifted_tail, [.115,-.34, .000006], [7.3,.85,.19],
                   [np.unique(np.r_[np.geomspace(.145,6.8,15),p_obs*np.array([.89,1.,1.11])]),
                    [-.155,-.054,-.012,0.,.015,.046,.095,.18,.33,.6],
                    [.00006, .00065,.004,.017,.061,.155]],
                   shifted_prior, "exact_shifted_series", gate=.0035, max_seeds=7)


def generic(m, orders, standard):
    if m.d != 4:
        return
    g = m.g
    gm = np.column_stack([np.ones(len(g)),g])
    m.scalar(lambda p: np.exp(p*g)[:, None]*gm, .13, 8.3,
             lambda p: .043*lognormal(p,1.55,.83), "exact_log", nodes=46,
             ratios=[[1.,.12], [1.,.4], [1.,.85]])
    pvals, weights = standard
    center = float(np.median([p for i,j,k,p in orders if i==0])) if any(o[0]==0 for o in orders) else 1.5
    for p, mass in zip(pvals, weights):
        if not .48*p < center < 2.65*p or mass < .007:
            continue
        up = np.exp(p*g)
        for k, w in [(1., .53), (2., .34), (.5, .13)]:
            uk = np.exp(k*g)
            m.scalar(lambda a: up/(1.+a*uk), -.86, 2.3,
                     lambda a: .032*mass*w/(2.3+.86), "exact_warp", nodes=15)
            m.scalar(lambda a: up*np.exp(a*uk), -1.95, 2.36,
                     lambda a: .022*mass*w/(2.36+1.95), "exact_warp", nodes=15)


def add_templates(post, orders, standard):
    m = Matcher(post)
    elementary(m)
    vanishing(m, orders)
    discrete_error(m, orders)
    generic(m, orders, standard)
    match_quadrature(m, orders)
