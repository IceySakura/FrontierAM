import math
import time
from itertools import product
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize
from scipy.stats import qmc
from features import indices, features


class Network:
    def __init__(self, d, ns=0, nt=32, nr=32, seed=17):
        self.d, self.ns, self.nt, self.nr = d, ns, nt, nr
        self.h = self.ns + self.nt + self.nr
        self.ix = indices(d, 2)
        self.p = len(self.ix)
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(self.h, d))
        w /= np.linalg.norm(w, axis=1)[:, None]
        scales = np.concatenate((np.exp(rng.uniform(np.log(1), np.log(25), self.ns)),
                                 np.exp(rng.uniform(np.log(0.5), np.log(5), self.nt)),
                                 np.ones(self.nr)))
        w *= scales[:, None]
        b = rng.normal(size=self.h)
        a = rng.normal(size=self.h) * 0.05 / np.sqrt(self.h)
        self.theta = np.concatenate((w.ravel(), b, a, np.zeros(self.p)))

    def unpack(self, theta):
        h, d = self.h, self.d
        return (theta[:h*d].reshape(h, d), theta[h*d:h*(d+1)],
                theta[h*(d+1):h*(d+2)], theta[h*(d+2):])

    def activation(self, z, derivative=False):
        h = np.empty_like(z)
        end = self.ns+self.nt
        h[:, :self.ns] = np.sin(z[:, :self.ns])
        h[:, self.ns:end] = np.tanh(z[:, self.ns:end])
        h[:, end:] = np.maximum(0, z[:, end:])
        if not derivative:
            return h
        g = np.empty_like(z)
        g[:, :self.ns] = np.cos(z[:, :self.ns])
        g[:, self.ns:end] = 1 - h[:, self.ns:end] ** 2
        g[:, end:] = z[:, end:] > 0
        return h, g

    def fit(self, x, y, iterations=1700, warm=False, seconds=4.5):
        start = time.monotonic()
        old_mean = getattr(self, "mean", 0.0)
        old_scale = getattr(self, "scale", 1.0)
        self.mean = float(y.mean())
        self.scale = max(1e-100, float(y.std()))
        ys = (y - self.mean) / self.scale
        xx = 2 * x - 1
        px = features(x, self.ix)
        n = len(x)
        init = self.theta.copy()
        if warm:
            init[self.h * (self.d + 1):] *= old_scale / self.scale
            init[self.h * (self.d + 2)] += (old_mean - self.mean) / self.scale
        else:
            init[self.h * (self.d + 2):] = lstsq(
                px, ys, cond=1e-9, lapack_driver="gelsy")[0]
        best = [np.inf, init.copy()]

        class StopFit(Exception):
            pass

        def loss(theta):
            if time.monotonic() - start > seconds and np.isfinite(best[0]):
                raise StopFit()
            w, b, a, c = self.unpack(theta)
            act, grad = self.activation(xx @ w.T + b, True)
            err = act @ a + px @ c - ys
            val = np.mean(err ** 2)
            e = err * (2 / n)
            der = grad * (e[:, None] * a)
            dw = der.T @ xx
            db = der.sum(axis=0)
            da = act.T @ e
            dc = px.T @ e
            reg = 1e-9
            val += reg * (np.sum(w*w) + np.sum(a*a))
            dw += 2 * reg * w
            da += 2 * reg * a
            if np.isfinite(val) and val < best[0]:
                best[:] = [val, theta.copy()]
            return val, np.concatenate((dw.ravel(), db, da, dc))
        try:
            opt = minimize(loss, init, jac=True, method="L-BFGS-B",
                           options={"maxiter": iterations, "ftol": 1e-14,
                                    "gtol": 1e-9, "maxcor": 20})
            self.theta = opt.x if np.isfinite(opt.fun) else best[1]
        except (StopFit, ValueError, FloatingPointError):
            self.theta = best[1]

    def predict(self, x):
        w, b, a, c = self.unpack(self.theta)
        return self.mean + self.scale * (
            self.activation((2*x-1) @ w.T + b) @ a + features(x, self.ix) @ c)

    def integrate(self):
        w, b, a, c = self.unpack(self.theta)
        means = np.zeros(self.h)
        means[:self.ns] = np.prod(np.sinc(w[:self.ns]/np.pi), axis=1)*np.sin(b[:self.ns])
        invalid = []
        for j in range(self.ns+self.nt, self.h):
            wi = np.abs(np.asarray(w[j], dtype=np.longdouble))
            bi = np.longdouble(b[j])
            bound = wi.sum()
            if bi >= bound:
                means[j] = float(bi)
                continue
            if bi <= -bound:
                continue
            keep = wi > 1e-6 * max(1e-30, wi.max())
            ww = wi[keep]
            d = len(ww)
            if d == 0:
                means[j] = max(0, float(bi))
                continue
            bits = np.array(list(product((0, 1), repeat=d)), dtype=np.int8)
            z = bi - ww.sum() + 2 * (bits @ ww)
            sign = np.where((d-bits.sum(axis=1)) % 2, -1, 1)
            value = np.sum(sign * np.maximum(0, z) ** (d+1), dtype=np.longdouble)
            value /= math.factorial(d+1) * np.prod(2*ww)
            if not np.isfinite(value) or value < -1e-8 or value > float(bi+bound)+1e-8:
                invalid.append(j)
            else:
                means[j] = max(0, float(value))
        x = qmc.Sobol(self.d, scramble=True, seed=1337).random_base2(18)
        total = np.zeros(self.nt + len(invalid))
        js = list(range(self.ns, self.ns+self.nt)) + invalid
        for start in range(0, len(x), 8192):
            z = (2*x[start:start+8192]-1) @ w[js].T + b[js]
            z[:, :self.nt] = np.tanh(z[:, :self.nt])
            z[:, self.nt:] = np.maximum(0, z[:, self.nt:])
            total += z.sum(axis=0)
        means[js] = total / len(x)
        return float(self.mean + self.scale * (c[0] + means @ a))
