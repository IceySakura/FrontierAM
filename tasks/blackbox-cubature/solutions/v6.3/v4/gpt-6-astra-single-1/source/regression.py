import math
from decimal import Decimal, localcontext

import numpy as np
from numpy.polynomial import legendre
from scipy import linalg, optimize

from numerics import check_time, design, indices, regress


class Fourier:
    def __init__(self, components=16, seed=1731):
        self.components = components
        self.rng = np.random.default_rng(seed)
        self.ridge = 1e-9

    def matrix(self, x):
        phase = (x-.5)@self.freqs.T
        return np.column_stack((design(x, self.idx), np.cos(phase), np.sin(phase)))

    def fit(self, x, y, xv, yv):
        z = x-.5
        n, d = z.shape
        self.mean = float(y.mean())
        self.scale = max(float(y.std()), 1e-14)
        yn = (y-self.mean)/self.scale
        self.idx = indices(d, 2)
        base = design(x, self.idx)
        nb = len(self.idx)
        self.freqs = np.empty((0, d))
        self.c = regress(base, yn, self.ridge)
        pred = base@self.c
        bestcv = np.mean((self.predict(xv)-yv)**2)
        best = (self.freqs.copy(), self.c.copy())
        stale = 0

        def joint(vs, grad=True, old=None):
            check_time()
            freq = vs.reshape(-1, d)
            if old is not None:
                freq = np.vstack((old, freq))
            phase = z@freq.T
            co, si = np.cos(phase), np.sin(phase)
            a = np.column_stack((base, co, si))
            c = regress(a, yn, self.ridge)
            r = a@c-yn
            loss = np.mean(r*r)+self.ridge*(c@c)
            if not grad:
                return c, a@c
            m = len(freq)
            deriv = -si*c[None, nb:nb+m]+co*c[None, nb+m:]
            g = 2*(r[:, None]*deriv).T@z/n
            if old is not None:
                g = g[-1:]
            return loss, g.ravel()

        for m in range(self.components):
            check_time()
            residual = yn-pred
            random = self.rng.normal(size=(1024, d))
            if d >= 3:
                for j in range(512):
                    k = int(self.rng.integers(1, min(d, 3)+1))
                    active = self.rng.choice(d, k, False)
                    mask = np.ones(d, dtype=bool)
                    mask[active] = False
                    random[j, mask] = 0
            random /= np.linalg.norm(random, axis=1)[:, None]
            random *= np.exp(self.rng.uniform(np.log(3), np.log(60), (len(random), 1)))
            axis = (np.eye(d)[:, None, :]*np.arange(3, 61, 3)[None, :, None]).reshape(-1, d)
            cc = regress(base, residual)
            h = np.zeros((d, d))
            for ix, c in zip(self.idx, cc):
                nz = np.flatnonzero(ix)
                if len(nz) == 1 and sum(ix) == 2:
                    h[nz[0], nz[0]] += c*np.sqrt(5)*3
                elif len(nz) == 2 and sum(ix) == 2:
                    i, j = nz
                    h[i, j] = h[j, i] = 3*c
            _, eig = np.linalg.eigh(h)
            dirs = (eig.T[:, None, :]*np.arange(3, 49, 3)[None, :, None]).reshape(-1, d)
            cand = np.vstack((axis, dirs, random))
            scores = []
            for lo in range(0, len(cand), 256):
                ph = z@cand[lo:lo+256].T
                co, si = np.cos(ph), np.sin(ph)
                co -= co.mean(axis=0)
                si -= si.mean(axis=0)
                score = (co.T@residual)**2/(np.sum(co*co, axis=0)+1e-10)
                score += (si.T@residual)**2/(np.sum(si*si, axis=0)+1e-10)
                scores.extend(score)
            opts = []
            for i in np.argsort(scores)[-4:]:
                opt = optimize.minimize(
                    joint, cand[i], args=(True, self.freqs), jac=True, method="L-BFGS-B",
                    bounds=[(-90, 90)]*d,
                    options={"maxiter": 90, "ftol": 1e-11, "gtol": 1e-8})
                opts.append(opt)
            opt = min(opts, key=lambda o: o.fun)
            self.freqs = np.vstack((self.freqs, opt.x))
            opt = optimize.minimize(
                joint, self.freqs.ravel(), jac=True, method="L-BFGS-B",
                bounds=[(-90, 90)]*self.freqs.size,
                options={"maxiter": 140, "ftol": 1e-11, "gtol": 1e-8})
            self.freqs = opt.x.reshape(-1, d)
            self.c, pred = joint(opt.x, False)
            cv = np.mean((self.predict(xv)-yv)**2)
            stale += 1
            if cv < bestcv:
                if cv < .99*bestcv:
                    stale = 0
                bestcv = cv
                best = (self.freqs.copy(), self.c.copy())
            if m >= 6 and stale >= 3:
                break
        self.freqs, self.c = best
        return self

    def predict(self, x):
        return self.mean+self.scale*(self.matrix(x)@self.c)

    def refit(self, x, y):
        self.c = regress(self.matrix(x), (y-self.mean)/self.scale, self.ridge)

    def integral(self):
        nb, m = len(self.idx), len(self.freqs)
        kmean = np.prod(np.sinc(self.freqs/(2*np.pi)), axis=1)
        return float(self.mean+self.scale*(self.c[0]+kmean@self.c[nb:nb+m]))


def ridge_basis(z, a, degree):
    norm = max(np.abs(a).sum(), 1e-12)
    t = z@a/norm
    return legendre.legvander(t, degree)[:, 2:], t


def ridge_moments(a, degree):
    a = a/np.abs(a).sum()
    # High-order Legendre moments can cancel severely near coordinate directions.
    with localcontext() as ctx:
        ctx.prec = 45
        mgf = [Decimal(0)]*(degree+1)
        mgf[0] = Decimal(1)
        for value in a:
            value = Decimal(float(value))
            terms = [Decimal(0)]*(degree+1)
            terms[0] = Decimal(1)
            for k in range(2, degree+1, 2):
                terms[k] = value**k/Decimal(math.factorial(k+1))
            out = [Decimal(0)]*(degree+1)
            for k in range(0, degree+1, 2):
                out[k] = sum(mgf[j]*terms[k-j] for j in range(0, k+1, 2))
            mgf = out
        raw = [v*Decimal(math.factorial(k)) for k, v in enumerate(mgf)]
        ans = np.zeros(degree+1)
        for n in range(0, degree+1, 2):
            value = Decimal(0)
            for k in range(n//2+1):
                coefficient = (-1)**k*math.comb(n, k)*math.comb(2*n-2*k, n)
                value += Decimal(coefficient)*raw[n-2*k]
            ans[n] = float(value/Decimal(2**n))
    return ans[2:]


class Projection:
    def __init__(self, components=7, degree=14, seed=193):
        self.components = components
        self.degree = degree
        self.rng = np.random.default_rng(seed)
        self.ridge = 1e-7

    def matrix(self, x):
        z = 2*x-1
        return np.column_stack((np.ones(len(x)), z,
            *(ridge_basis(z, v, self.degree)[0] for v in self.dirs)))

    def fit(self, x, y, xv, yv):
        z = 2*x-1
        n, d = z.shape
        self.d = d
        self.mean = float(y.mean())
        self.scale = max(float(y.std()), 1e-14)
        yn = (y-self.mean)/self.scale
        base = np.column_stack((np.ones(n), z))
        ds = self.degree-1
        self.dirs = np.empty((0, d))
        self.c = regress(base, yn, self.ridge)
        pred = base@self.c
        bestcv = np.mean((self.predict(xv)-yv)**2)
        best = (self.dirs.copy(), self.c.copy())
        stale = 0

        def single(v, residual, grad=False):
            check_time()
            b, t = ridge_basis(z, v, self.degree)
            a = np.column_stack((base, b))
            c = regress(a, residual, self.ridge)
            r = a@c-residual
            loss = np.mean(r*r)+self.ridge*(c@c)
            if not grad:
                return loss
            cc = np.r_[0., 0., c[d+1:]]
            deriv = legendre.legval(t, legendre.legder(cc))
            g = 2*np.mean((r*deriv)[:, None]*(z-t[:, None]*np.sign(v)), axis=0)
            g /= max(np.abs(v).sum(), 1e-12)
            return loss, g

        def joint(vs, grad=True):
            check_time()
            aa = vs.reshape(-1, d)
            bs, ts = zip(*(ridge_basis(z, v, self.degree) for v in aa))
            a = np.column_stack((base, *bs))
            c = regress(a, yn, self.ridge)
            r = a@c-yn
            loss = np.mean(r*r)+self.ridge*(c@c)
            if not grad:
                return c, a@c
            grads = []
            for j, v in enumerate(aa):
                cc = np.r_[0., 0., c[d+1+j*ds:d+1+(j+1)*ds]]
                deriv = legendre.legval(ts[j], legendre.legder(cc))
                g = 2*np.mean((r*deriv)[:, None]*
                    (z-ts[j][:, None]*np.sign(v)), axis=0)/max(np.abs(v).sum(), 1e-12)
                grads.append(g)
            return loss, np.concatenate(grads)

        idx = indices(d, 2)
        poly = design(x, idx)
        for m in range(self.components):
            residual = yn-pred
            cc = regress(poly, residual, 1e-6)
            h = np.zeros((d, d))
            for v, c in zip(idx, cc):
                nz = np.flatnonzero(v)
                if len(nz) == 1 and sum(v) == 2:
                    h[nz[0], nz[0]] += c*np.sqrt(5)*3
                elif len(nz) == 2:
                    i, j = nz
                    h[i, j] = h[j, i] = 3*c
            _, eig = np.linalg.eigh(h)
            cand = np.vstack((np.eye(d), eig.T,
                              self.rng.normal(size=(32 if m else 96, d))))
            cand /= np.linalg.norm(cand, axis=1)[:, None]
            losses = np.array([single(v, residual) for v in cand])
            opts = []
            for i in np.argsort(losses)[:(3 if m else 6)]:
                opt = optimize.minimize(
                    single, cand[i], args=(residual, True), jac=True, method="L-BFGS-B",
                    options={"maxiter": 65, "ftol": 1e-10, "gtol": 1e-7})
                opts.append(opt)
            opt = min(opts, key=lambda o: o.fun)
            v = opt.x/max(np.linalg.norm(opt.x), 1e-12)
            self.dirs = np.vstack((self.dirs, v))
            opt = optimize.minimize(
                joint, self.dirs.ravel(), jac=True, method="L-BFGS-B",
                options={"maxiter": 80 if m < 5 else 50, "ftol": 1e-10, "gtol": 1e-7})
            self.dirs = opt.x.reshape(-1, d)
            self.dirs /= np.maximum(np.linalg.norm(self.dirs, axis=1), 1e-12)[:, None]
            self.c, pred = joint(self.dirs.ravel(), False)
            cv = np.mean((self.predict(xv)-yv)**2)
            stale += 1
            if cv < bestcv:
                if cv < .98*bestcv:
                    stale = 0
                bestcv = cv
                best = (self.dirs.copy(), self.c.copy())
            if m >= 3 and stale >= 2:
                break
        self.dirs, self.c = best
        return self

    def predict(self, x):
        return self.mean+self.scale*(self.matrix(x)@self.c)

    def refit(self, x, y):
        self.c = regress(self.matrix(x), (y-self.mean)/self.scale, self.ridge)

    def adapt_degree(self, x, y, xv, yv):
        if not len(self.dirs):
            return
        original = (self.degree, self.ridge, self.c.copy())
        original_error = float(np.mean((self.predict(xv)-yv)**2))
        best_error = original_error
        best = original
        target = (y-self.mean)/self.scale
        for degree in (10, 18, 22, 26):
            check_time()
            self.degree = degree
            a = self.matrix(x)
            av = self.matrix(xv)
            for ridge in (1e-9, 1e-7, 1e-5):
                c = regress(a, target, ridge)
                error = float(np.mean((self.mean+self.scale*(av@c)-yv)**2))
                if error < best_error:
                    best_error = error
                    best = (degree, ridge, c)
        self.degree, self.ridge, self.c = best if best_error < .5*original_error else original

    def integral(self):
        ds = self.degree-1
        out = self.c[0]
        for j, v in enumerate(self.dirs):
            out += ridge_moments(v, self.degree)@self.c[self.d+1+j*ds:self.d+1+(j+1)*ds]
        return float(self.mean+self.scale*out)
