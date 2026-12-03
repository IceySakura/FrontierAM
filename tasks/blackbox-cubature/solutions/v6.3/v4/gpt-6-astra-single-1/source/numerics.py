import itertools
import time

import numpy as np
from scipy import linalg, optimize, special
from scipy.spatial.distance import cdist


class Deadline(Exception):
    pass


END_TIME = float("inf")


def check_time():
    if time.monotonic() > END_TIME:
        raise Deadline()


def indices(d, degree):
    ans = []
    def visit(prefix, left):
        if len(prefix) == d:
            ans.append(tuple(prefix))
            return
        for k in range(left + 1):
            visit(prefix + [k], left - k)
    visit([], degree)
    return np.array(sorted(ans, key=lambda a: (sum(a), a)), dtype=int)


def design(x, idx):
    n, d = x.shape
    p = int(np.max(idx))
    v = np.empty((d, p + 1, n))
    for j in range(d):
        v[j, 0] = 1
        if p:
            z = 2*x[:, j] - 1
            v[j, 1] = z
            for k in range(2, p + 1):
                v[j, k] = ((2*k-1)*z*v[j, k-1] - (k-1)*v[j, k-2])/k
        v[j] *= np.sqrt(2*np.arange(p+1)+1)[:, None]
    a = np.ones((n, len(idx)))
    for j in range(d):
        a *= v[j, idx[:, j]].T
    return a


def regress(a, y, ridge=1e-9):
    gram = a.T @ a
    gram.flat[::len(gram)+1] += len(a)*ridge
    return linalg.solve(gram, a.T @ y, assume_a="pos", check_finite=False)


def kernel(x, z, ls, kind):
    if kind == "rbf":
        return np.exp(-.5*cdist(x/ls, z/ls, metric="sqeuclidean"))
    k = np.ones((len(x), len(z)))
    if kind == "m32":
        for j in range(x.shape[1]):
            r = np.sqrt(3.)*np.abs(x[:, j, None]-z[None, :, j])/ls[j]
            k *= (1+r)*np.exp(-r)
    else:
        for j in range(x.shape[1]):
            r = np.sqrt(5.)*np.abs(x[:, j, None]-z[None, :, j])/ls[j]
            k *= (1+r+r*r/3)*np.exp(-r)
    return k


def kernel_mean(x, ls, kind):
    if kind == "rbf":
        z = np.sqrt(np.pi/2)*ls * (
            special.erf(x/(np.sqrt(2)*ls)) + special.erf((1-x)/(np.sqrt(2)*ls)))
    elif kind == "m32":
        a = np.sqrt(3)/ls
        u, v = a*x, a*(1-x)
        z = (4-(2+u)*np.exp(-u)-(2+v)*np.exp(-v))/a
    else:
        a = np.sqrt(5)/ls
        u, v = a*x, a*(1-x)
        z = (16-(8+5*u+u*u)*np.exp(-u)-(8+5*v+v*v)*np.exp(-v))/(3*a)
    return np.prod(z, axis=1)


def optimize_gp(x, y, kind, maxiter=55):
    n, d = x.shape
    ds = (x[:, None, :]-x[None, :, :])**2
    y = (y-y.mean())/max(y.std(), 1e-14)
    eye = np.eye(n)
    def fun(theta):
        check_time()
        ls = np.exp(theta[:d])
        noise = np.exp(theta[d])
        r2 = ds/(ls*ls)
        if kind == "rbf":
            k = np.exp(-.5*r2.sum(axis=2))
            deriv = r2
        elif kind == "m32":
            r = np.sqrt(3*r2)
            k = np.prod(1+r, axis=2)*np.exp(-r.sum(axis=2))
            deriv = r*r/(1+r)
        else:
            r = np.sqrt(5*r2)
            p = 1+r+r*r/3
            k = np.prod(p, axis=2)*np.exp(-r.sum(axis=2))
            deriv = r*r*(1+r)/(3*p)
        k.flat[::n+1] += noise+1e-12
        cf = linalg.cho_factor(k, check_finite=False)
        alpha = linalg.cho_solve(cf, y, check_finite=False)
        val = .5*y@alpha + np.log(np.diag(cf[0])).sum()
        kinv = linalg.cho_solve(cf, eye, check_finite=False)
        b = kinv-np.outer(alpha, alpha)
        grad = .5*np.einsum("ij,ijd->d", b*k, deriv)
        gn = .5*noise*np.trace(b)
        return val, np.r_[grad, gn]
    p0 = np.r_[np.full(d, np.log(.3)), np.log(.001)]
    res = optimize.minimize(
        fun, p0, jac=True, method="L-BFGS-B",
        bounds=[(np.log(.025), np.log(10))]*d+[(np.log(1e-10), np.log(.3))],
        options={"maxiter": maxiter, "ftol": 1e-7})
    return np.exp(res.x[:d]), np.exp(res.x[d])


def gp_fit(x, y, ls, noise, kind):
    check_time()
    n, d = x.shape
    center = float(np.mean(y))
    scale = max(float(np.std(y)), 1e-14)
    yn = (y-center)/scale
    k = kernel(x, x, ls, kind)
    k.flat[::n+1] += noise+1e-12
    cf = linalg.cho_factor(k, check_finite=False)
    a = np.column_stack((np.ones(n), 2*x-1))
    ai = linalg.cho_solve(cf, a, check_finite=False)
    yi = linalg.cho_solve(cf, yn, check_finite=False)
    g = a.T @ ai
    g.flat[::len(g)+1] += 1e-12
    c = linalg.solve(g, a.T @ yi, assume_a="pos", check_finite=False)
    alpha = yi-ai@c
    est = center+scale*(c[0]+kernel_mean(x, ls, kind)@alpha)
    def predict(z):
        return center+scale*(c[0]+(2*z-1)@c[1:]+kernel(z, x, ls, kind)@alpha)
    return float(est), predict


def blend(estimates, errors):
    if len(estimates) == 1:
        return float(estimates[0]), np.ones(1)
    e = np.asarray(errors)
    cov = e @ e.T/e.shape[1]
    diag = np.maximum(np.diag(cov), 1e-30)
    cov = .97*cov+.03*np.diag(diag)
    cov /= max(float(np.min(diag)), 1e-30)
    n = len(estimates)
    w0 = 1/diag
    w0 /= w0.sum()
    res = optimize.minimize(
        lambda w: (float(w@cov@w), 2*cov@w), w0, jac=True,
        method="SLSQP", bounds=[(0, 1)]*n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum()-1,
                      "jac": lambda w: np.ones(n)}],
        options={"maxiter": 100, "ftol": 1e-10})
    w = res.x if res.success and np.all(np.isfinite(res.x)) else w0
    w = np.maximum(w, 0)
    w /= w.sum()
    return float(w@estimates), w
