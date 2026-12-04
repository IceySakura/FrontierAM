import numpy as np
import time
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import eval_legendre


def polynomial_features(x, degree):
    d = x.shape[1]
    inds = []

    def rec(prefix, left):
        if len(prefix) == d:
            inds.append(prefix)
            return
        for k in range(left + 1):
            rec(prefix + (k,), left - k)

    rec((), degree)
    inds = np.asarray(inds)
    a = np.ones((len(x), len(inds)))
    for j in range(d):
        for k in range(1, degree + 1):
            cols = inds[:, j] == k
            a[:, cols] *= (eval_legendre(k, 2*x[:, j] - 1) *
                           np.sqrt(2*k + 1))[:, None]
    return a


def oned(r, kind, derivative=True):
    if kind == "rbf":
        v = -.5*r
        v *= r
        np.exp(v, out=v)
        if not derivative:
            return v, None
        dv = v*r
        dv *= r
        return v, dv
    if kind == "matern32":
        t = np.sqrt(3.0) * r
        e = -t
        np.exp(e, out=e)
        v = 1+t
        v *= e
        if not derivative:
            return v, None
        dv = t*t
        dv *= e
        return v, dv
    if kind == "matern72":
        t = np.sqrt(7.0) * r
        e = np.exp(-t)
        v = (1+t+.4*t*t+t**3/15)*e
        return v, t*t*(3+3*t+t*t)*e/15 if derivative else None
    if kind == "matern92":
        t = 3 * r
        e = np.exp(-t)
        v = (1+t+3*t*t/7+2*t**3/21+t**4/105)*e
        return v, t*t*(15+15*t+6*t*t+t**3)*e/105 if derivative else None
    t = np.sqrt(5.0) * r
    e = -t
    np.exp(e, out=e)
    a = 1+t
    square = t*t
    v = square/3
    v += a
    v *= e
    if not derivative:
        return v, None
    square *= a
    square *= e
    square /= 3
    return v, square


def primitive(r, kind):
    if kind == "rbf":
        from scipy.special import erf
        return np.sqrt(np.pi / 2) * erf(r / np.sqrt(2))
    if kind == "matern32":
        t = np.sqrt(3) * r
        return (2 - (t + 2) * np.exp(-t)) / np.sqrt(3)
    if kind == "matern72":
        t = np.sqrt(7) * r
        return (3.2-(3.2+2.2*t+.6*t*t+t**3/15)*np.exp(-t))/np.sqrt(7)
    if kind == "matern92":
        t = 3*r
        return (128/35-(128/35+93*t/35+29*t*t/35+2*t**3/15+t**4/105)*np.exp(-t))/3
    t = np.sqrt(5) * r
    return (8 - (t * t + 5 * t + 8) * np.exp(-t)) / (3 * np.sqrt(5))


def kernel(x, z, theta, kind="matern52", grad=False):
    if kind.startswith("rad"):
        return radial_kernel(x, z, theta, kind[3:], grad)
    d = x.shape[1]
    ell = np.exp(theta[:d])
    eta = np.exp(theta[d])
    scale = np.expm1(d * np.log1p(eta))
    components = []
    derivatives = []
    prod = np.ones((len(x), len(z)))
    for j in range(d):
        r = x[:, j, None]-z[None, :, j]
        np.abs(r, out=r)
        r /= ell[j]
        v, dv = oned(r, kind, grad)
        if grad:
            term = 1+eta*v
        else:
            term = v
            term *= eta
            term += 1
        prod *= term
        if grad:
            components.append(eta * v / term)
            derivatives.append(eta * dv / term)
    if not grad:
        prod -= 1
        prod /= scale
        return prod
    k = (prod - 1) / scale
    ds = []
    for value in derivatives:
        value *= prod
        value /= scale
        ds.append(value)
    summed = components[0]
    for value in components[1:]:
        summed += value
    ds.append(prod*summed/scale-k*d*eta/(1+eta)*(scale+1)/scale)
    return k, ds


def kernel_mean(x, theta, kind="matern52"):
    if kind.startswith("rad"):
        return radial_mean(x, theta, kind[3:])
    d = x.shape[1]
    ell = np.exp(theta[:d])
    eta = np.exp(theta[d])
    prod = np.ones(len(x))
    for j in range(d):
        v = ell[j] * (primitive(x[:, j] / ell[j], kind) +
                      primitive((1 - x[:, j]) / ell[j], kind))
        prod *= 1 + eta * v
    return (prod - 1) / np.expm1(d * np.log1p(eta))


def radial_kernel(x, z, theta, kind, grad=False):
    d = x.shape[1]
    ell = np.exp(theta[:d])
    eta = np.exp(theta[d])
    if not grad:
        r2 = np.zeros((len(x), len(z)))
        ka = np.zeros_like(r2)
        for j in range(d):
            rj = x[:, j, None]-z[None, :, j]
            np.square(rj, out=rj)
            rj /= ell[j]**2
            r2 += rj
            np.sqrt(rj, out=rj)
            value, _ = oned(rj, kind, False)
            ka += value
        ka /= d
        np.sqrt(r2, out=r2)
        kr, _ = oned(r2, kind, False)
        ka *= eta
        kr += ka
        kr /= 1+eta
        return kr
    rs = [(x[:, j, None] - z[None, :, j])**2 / ell[j]**2 for j in range(d)]
    r2 = sum(rs)
    r = np.sqrt(r2)
    kr, dr = oned(r, kind)
    add = []
    deriv = []
    for rj in rs:
        v, dv = oned(np.sqrt(rj), kind)
        add.append(v)
        if grad:
            deriv.append(dv)
    ka = sum(add) / d
    k = (kr + eta * ka) / (1 + eta)
    if not grad:
        return k
    factor = np.divide(dr, r2, out=np.zeros_like(dr), where=r2 > 0)
    ds = [(factor * rs[j] + eta / d * deriv[j]) / (1 + eta) for j in range(d)]
    ds.append(eta * (ka - kr) / (1 + eta)**2)
    return k, ds


def radial_mean(x, theta, kind):
    from scipy.special import erf, gamma
    d = x.shape[1]
    ell = np.exp(theta[:d])
    eta = np.exp(theta[d])
    ka = np.zeros(len(x))
    for j in range(d):
        ka += ell[j] * (primitive(x[:, j] / ell[j], kind) +
                        primitive((1 - x[:, j]) / ell[j], kind)) / d
    if kind == "rbf":
        kr = np.ones(len(x))
        for j in range(d):
            kr *= ell[j] * (primitive(x[:, j] / ell[j], kind) +
                            primitive((1 - x[:, j]) / ell[j], kind))
    else:
        nu = {"matern32": 1.5, "matern52": 2.5, "matern72": 3.5, "matern92": 4.5}[kind]
        s = np.linspace(-18, 5, 161)
        t = np.exp(s)
        weights = np.exp(nu * s - t) / gamma(nu) * (s[1] - s[0])
        kr = np.zeros(len(x))
        for tv, w in zip(t, weights):
            sig = ell * np.sqrt(tv / nu)
            vals = np.ones(len(x))
            for j in range(d):
                vals *= sig[j] * np.sqrt(np.pi / 2) * (
                    erf(x[:, j] / (np.sqrt(2) * sig[j])) +
                    erf((1 - x[:, j]) / (np.sqrt(2) * sig[j])))
            kr += w * vals
    return (kr + eta * ka) / (1 + eta)


def fit_hyper(x, y, kind="matern52", maxiter=45, initial=None, trend=0, reml=True,
              deadline=None):
    d = x.shape[1]
    n = len(x)
    y = (y - y.mean()) / max(np.std(y), 1e-12)
    p = polynomial_features(x, trend)
    nfree = n - p.shape[1] if reml else n
    diag = np.diag_indices(n)
    cache = {}

    def objective(theta):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError()
        try:
            k, deriv = kernel(x, x, theta, kind, True)
            noise = np.exp(theta[-1])
            k[diag] += noise + 1e-10
            cf = cho_factor(k, lower=True, check_finite=False)
            solves = cho_solve(cf, np.column_stack((y, p)), check_finite=False)
            ky, kp = solves[:, 0], solves[:, 1:]
            pp = p.T @ kp
            cp = cho_factor(pp, lower=True, check_finite=False)
            beta = cho_solve(cp, p.T @ ky, check_finite=False)
            alpha = ky - kp @ beta
            s = max(float(y @ alpha), 1e-16)
            val = nfree * np.log(s / nfree) + 2 * np.log(np.diag(cf[0])).sum()
            if reml:
                val += 2 * np.log(np.diag(cp[0])).sum()
            ki = cho_solve(cf, np.eye(n), check_finite=False)
            if reml:
                ki -= kp @ cho_solve(cp, kp.T, check_finite=False)
            w = ki - (nfree / s) * np.outer(alpha, alpha)
            grads = [np.sum(w * v) for v in deriv]
            grads.append(noise * np.trace(w))
            if val < cache.get("value", np.inf):
                cache.update(value=val, theta=theta.copy())
            return val, np.asarray(grads)
        except (np.linalg.LinAlgError, ValueError):
            return 1e20, np.zeros(len(theta))

    if initial is None:
        initial = np.r_[np.full(d, np.log(0.4)), np.log(1.0), np.log(1e-5)]
    bounds = [(np.log(0.025), np.log(8))] * d
    bounds += [(np.log(0.005), np.log(100)), (np.log(1e-10), np.log(0.3))]
    try:
        result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": maxiter, "ftol": 1e-7, "maxls": 12})
        return cache.get("theta", result.x), cache.get("value", result.fun)
    except TimeoutError:
        return cache.get("theta", initial), cache.get("value", np.inf)


def integrate(x, y, theta, kind="matern52", predict=None, trend=0, stable=True,
              compare=False):
    k = kernel(x, x, theta, kind)
    k[np.diag_indices(len(x))] += np.exp(theta[-1]) + 1e-10
    cf = cho_factor(k, lower=True, check_finite=False)
    p = polynomial_features(x, trend)
    solves = cho_solve(cf, np.column_stack((y, p)), check_finite=False)
    ky, kp = solves[:, 0], solves[:, 1:]
    pp = p.T @ kp
    cp = cho_factor(pp, lower=True, check_finite=False)
    beta = cho_solve(cp, p.T @ ky, check_finite=False)
    alpha = ky - kp @ beta
    km = kernel_mean(x, theta, kind)
    est = beta[0]+km@alpha
    if stable or compare:
        # Direct cubature weights avoid cancellation between large posterior terms.
        weights = cho_solve(cf, km, check_finite=False)
        target = np.zeros(p.shape[1])
        target[0] = 1
        weights += kp@cho_solve(cp, target-p.T@weights, check_finite=False)
        stable_est = float(y.mean()+weights@(y-y.mean()))
        if compare:
            return float(est), stable_est
        est = stable_est
    if predict is not None:
        pred = polynomial_features(predict, trend) @ beta + kernel(predict, x, theta, kind) @ alpha
        return est, pred
    return est
