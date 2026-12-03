"""Low-dimensional power models and their local marginal densities."""

import math

import numpy as np
from scipy.optimize import brentq, least_squares


def lognormal(p, center, width):
    if p <= 0:
        return 0.
    z = math.log(p/center)/width
    return math.exp(-.5*z*z)/(p*width*math.sqrt(2.*math.pi))


class Sparse:
    def __init__(self, post):
        self.post = post
        self.g = post.g
        self.d = post.d
        self.w = np.linalg.inv(np.linalg.cholesky(np.eye(self.d)+1.))
        self.ldw = np.linalg.slogdet(self.w)[1]
        self.y = post.y[1:]
        self.yw = self.w @ self.y
        self.noise = post.noise
        self.lognum = math.lgamma(.5*self.d)-.5*self.d*math.log(math.pi)

    def columns(self, p):
        p = np.atleast_1d(p)
        pg = self.g[:, None]*p
        e = np.exp(pg)
        dd = pg[:1] - pg[1:]
        diff = e[1:] * (-np.expm1(dd))
        diff_p = (self.g[1:, None]-self.g[0])*e[1:] - self.g[0]*e[1:]*np.expm1(dd)
        return diff, -e[0], diff_p, -self.g[0]*e[0]

    def atom(self, p, tangent, prob, name):
        D, t, Dp, tp = self.columns(p)
        A = self.w @ D
        c = np.linalg.lstsq(A, self.yw, rcond=1e-14)[0]
        J = np.column_stack([A, self.w @ (Dp * c) @ tangent.T])
        tt = np.r_[t, (tp*c) @ tangent.T]
        self.record(c, A, J, t, tt, prob, name)

    def record(self, c, A, J, t, tt, prob, name, ratios=None, width=0.):
        if prob <= 0:
            return
        k, m = len(c), J.shape[1]
        d = self.d
        if m > d:
            return
        resid = np.linalg.norm(A @ c-self.yw)
        et = max(self.noise, width, 1.5e-16)
        if resid > max(2e-15, 7*et*max(1., np.linalg.norm(c))):
            return
        U, S, V = np.linalg.svd(J, full_matrices=False)
        if S[-1] < 3e-13*S[0]:
            return
        der = ((V @ tt)/S) @ U.T @ self.w
        amp = np.linalg.norm(np.r_[der, 1.-der.sum()])
        if amp * self.noise > .035:
            return
        if ratios is not None:
            ratios = np.atleast_2d(ratios)
            probs = np.ones(len(ratios))/len(ratios)
        elif k == 1:
            ratios, probs = np.ones((1, 1)), [1.]
        elif k == 2:
            ratios, probs = [[1., .12], [1., .40], [1., 1.25]], [.25, .47, .28]
        elif k == 3:
            ratios, probs = [[1., .16, .045], [1., .43, .18], [1., .95, .82]], [.24, .53, .23]
        else:
            return
        ratios = np.array(ratios)
        df = k + d - m
        q = np.sum((c[None, :]/ratios)**2, axis=1) + (resid/et)**2
        logw = (np.log(probs) - np.sum(np.log(ratios), axis=1) - .5*df*np.log(q)
                + math.log(prob) + self.ldw - np.log(S).sum() - (d-m)*math.log(et)
                + math.lgamma(.5*df)-.5*df*math.log(math.pi)-self.lognum)
        # A log-potential with df=d is used at the decision stage. Match its
        # minimum to that of the narrow distribution from the local Jacobian.
        adjust = 1. if d == 3 else 1.21
        if df == 1:
            adjust *= math.e
        elif df == 2:
            adjust *= math.e/2.
        elif df == 4:
            adjust *= 2*math.exp(-.5)
        scale = et*amp*np.sqrt(q)*adjust
        limit = float(t @ c)
        if np.isfinite(limit) and np.all(np.isfinite(logw)):
            self.post.pieces.append((name, np.full(len(logw), limit), scale, logw))

    def pure(self, orders, standard):
        d, w = standard
        for pp, ww in zip(d, w):
            self.atom([pp], np.empty((0, 1)), .035*ww, "exact_power")
        if not orders:
            return
        # The longest baseline minimizes loss of order information to roundoff.
        j, k, l, p = max(orders, key=lambda item: (
            (self.g[item[2]]-self.g[item[0]]) *
            abs((self.post.y[item[2]]-self.post.y[item[1]]) *
                (self.post.y[item[1]]-self.post.y[item[0]]))**.25
        ))
        p0 = p
        for _ in range(5):
            mat, _, dp, _ = self.columns([p])
            a = self.w @ mat[:, 0]
            da = self.w @ dp[:, 0]
            z = np.dot(a, self.yw) / np.dot(a, a)
            r = self.yw-a*z
            da = z*(da-a*np.dot(a, da)/np.dot(a, a))
            den = np.dot(da, da)
            if den == 0:
                break
            u = np.dot(da, r)/den
            if abs(u) <= max(1e-14, self.noise):
                break
            p = max(.045, min(20., p+u))
        if abs(p-p0) < .05*max(1., p):
            self.atom([p], np.ones((1, 1)), .045*lognormal(p, 1.4, .83), "exact_power")

    def fixed(self, standard):
        powers, weights = standard
        for p, wp in zip(powers, weights):
            for gap, wg in [(1., .5), (2., .32), (.5, .17)]:
                self.atom([p, p+gap], np.empty((0, 2)), .045*wp*wg, "exact_fixed")
                if self.d == 4:
                    self.atom([p, p+gap, p+2*gap], np.empty((0, 3)), .023*wp*wg, "exact_fixed")

    def fixed_logs(self, standard):
        for p, w in zip(*standard):
            modes = [([p, p], [0, 1], .033)]
            if self.d == 4:
                modes += [([p, p, p], [0, 1, 2], .018),
                          ([p, p, p+1.], [0, 1, 0], .014),
                          ([p, p, p+2.], [0, 1, 0], .014)]
            for e, l, pr in modes:
                f = (np.exp(self.g[:, None]*e) * (self.g[:, None]**l))
                t = -f[0]
                A = self.w @ (f[1:]-f[0])
                c = np.linalg.lstsq(A, self.yw, rcond=1e-14)[0]
                self.record(c, A, A, t, t, pr*w, "exact_log",
                            [[1.,.14,.035][:len(e)], [1.,.53,.22][:len(e)],
                             [1., .85,.65][:len(e)]])

    def one_free(self, standard):
        # For two powers the residual on any three observations of y-y[0]
        # is the signed volume of their two columns and the observed vector.
        # Root brackets are inexpensive, and the other data verify the root.
        p0, probs = standard
        if self.d == 4:
            index = np.array([0, 2, 3])
            best_score = -np.inf
            for j in range(4):
                ix = np.delete(np.arange(4), j)
                # Spread the chosen points across the positive-level domain.
                gg = self.g[np.r_[0, ix+1]]
                val = np.log(np.minimum(1.5, np.diff(gg))).sum()
                if val > best_score:
                    best_score, index = val, ix
        else:
            index = np.arange(3)
        y = self.y[index]
        gg = self.g[index+1]
        g0 = self.g[0]
        weights = np.minimum(3e4, 1./np.maximum(-np.expm1(g0-gg), 1e-15)**.65)
        y = y * weights

        def columns(p):
            return np.exp(p[..., None]*gg)*(-np.expm1(p[..., None]*(g0-gg))) * weights

        def run(lo, hi, get_p, density, params):
            if hi <= lo:
                return
            nodes = np.geomspace(lo, hi, 51)
            aa, bb = get_p(nodes)
            a, b = columns(aa), columns(bb)
            v = np.cross(a, b) @ y
            with np.errstate(invalid="ignore"):
                brackets = np.nonzero(np.signbit(v[1:]) != np.signbit(v[:-1]))[0]

            def fun(q):
                pa, pb = get_p(np.asarray(q))
                return np.cross(columns(pa), columns(pb)) @ y

            for i in brackets:
                try:
                    root = brentq(fun, nodes[i], nodes[i+1], xtol=4e-15, maxiter=60)
                except (ValueError, RuntimeError):
                    continue
                self.atom(get_p(np.asarray(root)), params,
                          density(root), "exact_one_free")

        for k, mass in [(1., .62), (2., .27), (.5, .11)]:
            run(.11, 9., lambda p: (p, p+k), lambda p: .085*mass*lognormal(p, 1.4, .83),
                np.ones((1, 2)))
        for p, w in zip(p0, probs):
            if w < .009:
                continue
            run(.08, min(13.-p, 6.8), lambda k: (np.full_like(k, p), p+k),
                lambda k: .059*w*lognormal(k, 1.13, .83), np.array([[0., 1.]]))
            run(.11, p-.075, lambda q: (q, np.full_like(q, p)),
                lambda q: .039*w*lognormal(q, 1.25, .87), np.array([[1., 0.]]))

    def two_free(self, orders):
        if self.d != 4:
            return
        p, gap = [v.ravel() for v in np.meshgrid(np.geomspace(.115, 9., 32),
                                                np.geomspace(.075, 6., 30))]
        x = np.stack([p, p+gap], axis=1)
        weight = 1./np.sqrt(np.maximum(-np.expm1(self.g[0]-self.g[1:]), 1e-11))
        y = self.y * weight
        X = np.exp(x[:, None, :]*self.g[None, 1:, None])*(
            -np.expm1(x[:, None, :]*(self.g[0] - self.g[None, 1:, None])))
        Q, _ = np.linalg.qr(X * weight[None, :, None])
        r = y - np.einsum("ijk,ik->ij", Q, np.einsum("ijk,j->ik", Q, y))
        r = np.linalg.norm(r, axis=1)
        seeds = []
        for i in np.argsort(r):
            candidate = np.array([p[i], gap[i]])
            if all(np.linalg.norm(np.log(candidate/s)) > .53 for s in seeds):
                seeds.append(candidate)
            if len(seeds) >= 9:
                break
        if orders:
            o = float(np.median([item[-1] for item in orders]))
            for gap_i in [1., 2.5]:
                seeds.append(np.array([max(.115, min(9., o-.16*gap_i)), gap_i]))

        def fun(s, jac=False):
            p, gap = s
            F, _, dF, _ = self.columns([p, p+gap])
            X = F*weight[:, None]
            c = np.linalg.lstsq(X, y, rcond=1e-14)[0]
            residual = X @ c - y
            if not jac:
                return residual
            xd = dF*weight[:, None]
            J = xd*c
            J -= X @ np.linalg.lstsq(X, J, rcond=1e-14)[0]
            # Differentiate the normal equations as well as the column space.
            corr = np.linalg.lstsq(X.T, xd.T @ residual * np.eye(2), rcond=1e-14)[0]
            J -= corr
            J[:, 0] += J[:, 1]
            return J

        attainable = max(3e-15, self.noise*2.)
        for s in seeds:
            fit = least_squares(fun, s, jac=lambda u: fun(u, True), method="trf",
                                bounds=([.09,.055], [9.2,6.5]),
                                xtol=2e-13, gtol=None, ftol=1e-13, max_nfev=65)
            if np.linalg.norm(fit.fun) < attainable:
                p, gap = fit.x
                prob = .125*lognormal(p, 1.32, .85)*lognormal(gap, 1.08, .82)
                self.atom([p,p+gap], np.eye(2), prob, "exact_two_free")
                return


def add_sparse(post, orders, standard):
    s = Sparse(post)
    s.pure(orders, standard)
    s.fixed(standard)
    s.fixed_logs(standard)
    s.one_free(standard)
    s.two_free(orders)
