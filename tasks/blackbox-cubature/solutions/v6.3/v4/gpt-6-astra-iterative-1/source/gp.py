"""Empirical-Bayes cubature with separable covariance functions."""
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, roots_legendre, gammaln, erf, gammainc, gamma, binom
from kernels import components, one_kernel, one_integrals
from timing import bounded_minimize


def stable_factor(matrix):
    shift = 1e-10 * max(1.0, float(np.mean(np.abs(matrix.diagonal()))))
    for attempt in range(5):
        try:
            return cho_factor(matrix, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            if attempt == 4:
                raise
            matrix.flat[::len(matrix) + 1] += shift
            shift *= 10


def restricted_likelihood(k, y, trend):
    c = cho_factor(k, lower=True, check_finite=False)
    z = solve_triangular(c[0], trend, lower=True, check_finite=False)
    zy = solve_triangular(c[0], y, lower=True, check_finite=False)
    basis, r = np.linalg.qr(z, mode="reduced")
    residual = zy - basis @ (basis.T @ zy)
    alpha = solve_triangular(c[0].T, residual, lower=False, check_finite=False)
    projected = solve_triangular(c[0].T, basis, lower=False, check_finite=False)
    df = len(y) - trend.shape[1]
    rss = max(float(residual @ residual), 1e-20)
    nll = (0.5 * df * np.log(rss / df) + np.log(c[0].diagonal()).sum()
           + np.log(np.maximum(np.abs(r.diagonal()), 1e-30)).sum())
    inverse = cho_solve(c, np.eye(len(y)), check_finite=False)
    gradient_weight = 0.5 * (inverse - projected @ projected.T - df / rss * np.outer(alpha, alpha))
    return nll, gradient_weight


class KernelModel:
    def __init__(self, kind="m52", mode="mix"):
        self.kind = kind
        self.mode = mode

    def matrix(self, x, theta, gradient=False):
        d = x.shape[1]
        ks, dks, qs = components(x, np.exp(theta[:d]), self.kind,
                                centered=False, gradient=gradient)
        prod = np.ones((len(x), len(x)))
        qprod = np.ones(len(x))
        for k, q in zip(ks, qs):
            prod *= k
            qprod *= q
        mix = expit(theta[d + 1]) if self.mode == "mix" else 0.0
        k = (1 - mix) * prod
        q = (1 - mix) * qprod
        if mix:
            k += mix * sum(ks) / d
            q += mix * sum(qs) / d
        grad = []
        if gradient:
            for j in range(d):
                dk = (1 - mix) * prod * dks[j] / np.maximum(ks[j], 1e-280)
                if mix:
                    dk += mix * dks[j] / d
                grad.append(dk)
        noise = np.exp(theta[d])
        k.flat[::len(x) + 1] += noise
        if gradient:
            grad.append(np.eye(len(x)) * noise)
            if self.mode == "mix":
                grad.append(mix * (1 - mix) * (sum(ks) / d - prod))
        return k, q, grad

    def fit(self, x, y, ntrain=512, maxiter=50, start=None):
        d = x.shape[1]
        xx, yy = x[:ntrain], y[:ntrain]
        yy = (yy - np.mean(yy)) / max(np.std(yy), 1e-12)
        bounds = [(np.log(0.025), np.log(100.0))] * d + [(-23.0, -0.01)]
        theta = list(np.full(d, np.log(0.3))) + [-9.0]
        if self.mode == "mix":
            theta += [0.0]
            bounds += [(-9.0, 9.0)]
        if start is not None:
            theta = start
        trend = np.column_stack((np.ones(len(xx)), xx - 0.5)) if getattr(self, "linear_fit", False) else None
        def fun(t):
            try:
                k, _, grad = self.matrix(xx, t, True)
                if trend is not None:
                    nll, gmat = restricted_likelihood(k, yy, trend)
                    return nll, np.array([np.sum(gmat * v) for v in grad])
                c = cho_factor(k, lower=True, check_finite=False)
                s = cho_solve(c, np.column_stack((yy, np.ones(len(yy)))), check_finite=False)
                mean = s[:, 0].sum() / s[:, 1].sum()
                a = s[:, 0] - mean * s[:, 1]
                yy2 = max(float((yy - mean) @ a), 1e-20)
                nll = 0.5 * len(yy) * np.log(yy2 / len(yy)) + np.log(c[0].diagonal()).sum()
                inv = cho_solve(c, np.eye(len(yy)), check_finite=False)
                gmat = 0.5 * (inv - len(yy) / yy2 * np.outer(a, a))
                g = np.array([np.sum(gmat * v) for v in grad])
                return nll, g
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return 1e20, np.zeros(len(t))
        opt = bounded_minimize(fun, theta, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 2e-7, "gtol": 1e-4, "maxls": 12})
        self.theta = opt.x
        self.nll = opt.fun
        self.iterations = opt.nit
        return self

    def _condition(self, factor, x, y):
        if getattr(self, "linear_fit", False):
            p = np.column_stack((np.ones(len(x)), x - 0.5))
            z = solve_triangular(factor[0], p, lower=True, check_finite=False)
            zy = solve_triangular(factor[0], y, lower=True, check_finite=False)
            beta = np.linalg.lstsq(z, zy, rcond=1e-12)[0]
            alpha = cho_solve(factor, y - p @ beta, check_finite=False)
            return beta, alpha
        s = cho_solve(factor, np.column_stack((y, np.ones(len(y)))), check_finite=False)
        mean = s[:, 0].sum() / s[:, 1].sum()
        return np.array([mean]), s[:, 0] - mean * s[:, 1]

    @staticmethod
    def _mean_at(beta, x):
        return beta[0] + (x - 0.5) @ beta[1:] if len(beta) > 1 else beta[0]

    def integrate(self, x, y):
        offset = float(np.mean(y))
        y = y - offset
        k, q, _ = self.matrix(x, self.theta)
        c = stable_factor(k)
        beta, alpha = self._condition(c, x, y)
        return float(offset + beta[0] + q @ alpha)

    def integrate_cv(self, x, y, folds=2):
        offset = float(np.mean(y))
        y = y - offset
        k, q, _ = self.matrix(x, self.theta)
        c = stable_factor(k)
        beta, alpha = self._condition(c, x, y)
        full = float(offset + beta[0] + q @ alpha)
        estimates, losses = [], []
        for val in np.array_split(np.arange(len(y)), folds):
            train = np.setdiff1d(np.arange(len(y)), val)
            kt = k[np.ix_(train, train)]
            ct = stable_factor(kt)
            beta, a = self._condition(ct, x[train], y[train])
            pred = self._mean_at(beta, x[val]) + k[np.ix_(val, train)] @ a
            est = offset + beta[0] + q[train] @ a + np.mean(y[val] - pred)
            estimates.append(est)
            losses.append(np.mean((y[val] - pred) ** 2))
        return full, float(np.mean(estimates)), float(np.mean(losses)), np.asarray(estimates)

    def integrate_poly(self, x, y, degree=2, univariate=None):
        from polynomial import indices, features
        if univariate is None:
            univariate = degree
        ix = indices(x.shape[1], univariate=univariate, pair=degree, total=degree)
        p = np.column_stack((np.ones(len(x)), features(x, ix)))
        k, q, _ = self.matrix(x, self.theta)
        c = stable_factor(k)
        z = solve_triangular(c[0], p, lower=True, check_finite=False)
        mean = float(np.mean(y))
        yy = y - mean
        yz = solve_triangular(c[0], yy, lower=True, check_finite=False)
        beta = np.linalg.lstsq(z, yz, rcond=1e-12)[0]
        alpha = cho_solve(c, yy - p @ beta, check_finite=False)
        return float(mean + beta[0] + q @ alpha)

    def validation_loss(self, x, y, train=1024):
        from design import cross_covariance
        xx, xt, yy = x[:train], x[train:], y[:train]
        offset = float(np.mean(yy))
        yy = yy - offset
        k, _, _ = self.matrix(xx, self.theta)
        c = stable_factor(k)
        beta, a = self._condition(c, xx, yy)
        predicted = self._mean_at(beta, xt) + cross_covariance(self, xt, xx) @ a
        return float(np.mean((predicted - (y[train:] - offset)) ** 2))


class AnovaModel(KernelModel):
    def __init__(self, kind="m52", mode="anova"):
        self.kind = kind
        self.mode = mode

    def matrix(self, x, theta, gradient=False):
        n, d = x.shape
        ks, dks, qs = components(x, np.exp(theta[:d]), self.kind,
                                centered=self.mode != "rawanova", gradient=gradient)
        ts = np.exp(theta[d:2 * d])
        if self.mode == "rawanova":
            factors = [1 + t * kj for t, kj in zip(ts, ks)]
            norm = np.prod(1 + ts)
            k = np.ones((n, n)) / norm
            q = np.ones(n) / norm
            for f, t, qj in zip(factors, ts, qs):
                k *= f
                q *= 1 + t * qj
            grad = []
            if gradient:
                grad = [k * ts[j] * dks[j] / factors[j] for j in range(d)]
                grad += [k * (ts[j] * ks[j] / factors[j] - ts[j] / (1 + ts[j]))
                         for j in range(d)]
            noise = np.exp(theta[-1])
            k.flat[::n + 1] += noise
            if gradient:
                grad.append(np.eye(n) * noise)
            return k, q, grad
        if self.mode in ("order2", "additive"):
            s1 = ts.sum()
            first = sum(t * kj for t, kj in zip(ts, ks))
            ka = first / s1
            norm2 = max((s1 * s1 - ts @ ts) / 2, 1e-30)
            kb = (first * first - sum((t * kj) ** 2 for t, kj in zip(ts, ks))) / (2 * norm2)
            mix = expit(theta[-2]) if self.mode == "order2" else 0.0
            k = (1 - mix) * ka + mix * kb
            grad = []
            if gradient:
                dl, dw = [], []
                for j in range(d):
                    dl.append((1 - mix) * ts[j] * dks[j] / s1
                              + mix * ts[j] * dks[j] * (first - ts[j] * ks[j]) / norm2)
                    dw.append((1 - mix) * ts[j] * (ks[j] - ka) / s1
                              + mix * (ts[j] * ks[j] * (first - ts[j] * ks[j])
                                       - kb * ts[j] * (s1 - ts[j])) / norm2)
                grad = dl + dw
                if self.mode == "order2":
                    grad.append(mix * (1 - mix) * (kb - ka))
            noise = np.exp(theta[-1])
            k.flat[::n + 1] += noise
            if gradient:
                grad.append(np.eye(n) * noise)
            return k, np.zeros(n), grad
        factors = [1 + t * k for t, k in zip(ts, ks)]
        if getattr(self, "stable_assembly", True):
            norm = np.expm1(np.log1p(ts).sum())
            norm_prod = 1 + norm
            k = np.zeros((n, n))
            for t, kj in zip(ts, ks):
                k += t * kj * (1 + k)
            k /= norm
        else:
            norm_prod = np.prod(1 + ts)
            norm = norm_prod - 1
            product = np.ones((n, n))
            for factor in factors:
                product *= factor
            k = (product - 1) / norm
        grad = []
        if gradient:
            left = [np.ones((n, n))]
            for f in factors[:-1]:
                left.append(left[-1] * f)
            right = np.ones((n, n))
            dlength = [None] * d
            dweight = [None] * d
            for j in range(d - 1, -1, -1):
                other = left[j] * right / norm
                dlength[j] = other * ts[j] * dks[j]
                dweight[j] = other * ts[j] * ks[j] - k * (norm_prod / norm * ts[j] / (1 + ts[j]))
                right *= factors[j]
            grad = dlength + dweight
        noise = np.exp(theta[-1])
        k.flat[::n + 1] += noise
        if gradient:
            grad.append(np.eye(n) * noise)
        return k, np.zeros(n), grad

    def fit(self, x, y, ntrain=512, maxiter=60, start=None):
        d = x.shape[1]
        xx, yy = x[:ntrain], y[:ntrain]
        yy = (yy - np.mean(yy)) / max(np.std(yy), 1e-12)
        wide = getattr(self, "wide_bounds", False)
        bounds = ([(np.log(0.025), np.log(3.0))] * d
                  + [(-18.0, 6.0) if wide else (-8.0, 3.0)] * d
                  + [(-25.0 if wide else -23.0, -0.01)])
        theta = list(np.full(d, np.log(0.3))) + list(np.full(d, -1.0)) + [-9.0]
        if self.mode == "rawanova":
            bounds = ([(np.log(0.025), np.log(100.0))] * d
                      + [(-8.0, 8.0)] * d + [(-23.0, -0.01)])
        if self.mode == "order2":
            bounds.insert(-1, (-12.0, 8.0))
            theta.insert(-1, -2.0)
        if start is not None:
            theta = start
        trend = np.column_stack((np.ones(len(xx)), xx - 0.5)) if getattr(self, "linear_fit", False) else None
        def fun(t):
            try:
                k, _, grad = self.matrix(xx, t, True)
                if trend is not None:
                    nll, gmat = restricted_likelihood(k, yy, trend)
                    return nll, np.array([np.sum(gmat * v) for v in grad])
                c = cho_factor(k, lower=True, check_finite=False)
                s = cho_solve(c, np.column_stack((yy, np.ones(len(yy)))), check_finite=False)
                mean = s[:, 0].sum() / s[:, 1].sum()
                a = s[:, 0] - mean * s[:, 1]
                yy2 = max(float((yy - mean) @ a), 1e-20)
                nll = 0.5 * len(yy) * np.log(yy2 / len(yy)) + np.log(c[0].diagonal()).sum()
                inv = cho_solve(c, np.eye(len(yy)), check_finite=False)
                gmat = 0.5 * (inv - len(yy) / yy2 * np.outer(a, a))
                g = np.array([np.sum(gmat * v) for v in grad])
                return nll, g
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return 1e20, np.zeros(len(t))
        opt = bounded_minimize(fun, theta, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 2e-7, "gtol": 1e-4, "maxls": 12})
        self.theta = opt.x
        self.nll = opt.fun
        self.iterations = opt.nit
        return self


class RadialModel(KernelModel):
    def __init__(self, kind="m52", mode="mix"):
        super().__init__(kind, mode)

    def matrix(self, x, theta, gradient=False):
        n, d = x.shape
        ell = np.exp(theta[:d])
        distances = [(x[:, None, j] - x[None, :, j]) ** 2 / ell[j] ** 2 for j in range(d)]
        r2 = sum(distances)
        r = np.sqrt(5 * r2)
        ex = np.exp(-r)
        base = (1 + r + r * r / 3) * ex
        deriv = 5 / 3 * (1 + r) * ex
        mix = expit(theta[d + 1]) if self.mode == "mix" else 0.0
        ks, dks, qs = [], [], []
        if mix:
            for j in range(d):
                k, dk = one_kernel(np.sqrt(distances[j]) * ell[j], ell[j], "m52")
                ks.append(k)
                dks.append(dk)
                qs.append(one_integrals(x[:, j], ell[j], "m52")[0])
        k = (1 - mix) * base
        if mix:
            k += mix * sum(ks) / d
        grad = []
        if gradient:
            for j in range(d):
                g = (1 - mix) * deriv * distances[j]
                if mix:
                    g += mix * dks[j] / d
                grad.append(g)
        noise = np.exp(theta[d])
        k.flat[::n + 1] += noise
        if gradient:
            grad.append(np.eye(n) * noise)
            if self.mode == "mix":
                grad.append(mix * (1 - mix) * (sum(ks) / d - base))
            q = np.zeros(n)
        else:
            nodes, weights = roots_legendre(160)
            s = (nodes + 1) * 10.5 - 16.0
            t = np.exp(s)
            weights = weights * 10.5 * np.exp(2.5 * s - t - gammaln(2.5))
            qm = np.ones((n, len(t)))
            for j in range(d):
                le = ell[j] * np.sqrt(t / 2.5)
                b = 1 / (np.sqrt(2) * le)
                qm *= le * np.sqrt(np.pi / 2) * (erf(x[:, j, None] * b)
                                               + erf((1 - x[:, j, None]) * b))
            q = (1 - mix) * (qm @ weights)
            if mix:
                q += mix * sum(qs) / d
        return k, q, grad


class CompositeModel(KernelModel):
    def __init__(self, kind="m52", mode="composite"):
        self.kind = kind
        self.mode = mode

    def matrix(self, x, theta, gradient=False):
        n, d = x.shape
        ell = np.exp(theta[:d])
        distances = [(x[:, None, j] - x[None, :, j]) ** 2 / ell[j] ** 2 for j in range(d)]
        r = np.sqrt(5 * sum(distances))
        ex = np.exp(-r)
        k = (1 + r + r * r / 3) * ex
        derivative = 5 / 3 * (1 + r) * ex
        ks, dks, _ = components(x, np.exp(theta[d:2 * d]), self.kind,
                               centered=True, gradient=gradient)
        amplitudes = np.exp(theta[2 * d:3 * d])
        for a, kj in zip(amplitudes, ks):
            k += a * kj
        grad = []
        if gradient:
            grad = [derivative * distance for distance in distances]
            grad += [a * dk for a, dk in zip(amplitudes, dks)]
            grad += [a * kj for a, kj in zip(amplitudes, ks)]
        noise = np.exp(theta[-1])
        k.flat[::n + 1] += noise
        if gradient:
            grad.append(np.eye(n) * noise)
            q = np.zeros(n)
        else:
            nodes, weights = roots_legendre(160)
            s = (nodes + 1) * 10.5 - 16.0
            t = np.exp(s)
            weights = weights * 10.5 * np.exp(2.5 * s - t - gammaln(2.5))
            qm = np.ones((n, len(t)))
            for j in range(d):
                le = ell[j] * np.sqrt(t / 2.5)
                b = 1 / (np.sqrt(2) * le)
                qm *= le * np.sqrt(np.pi / 2) * (erf(x[:, j, None] * b)
                                               + erf((1 - x[:, j, None]) * b))
            q = qm @ weights
        return k, q, grad

    def fit(self, x, y, ntrain=512, maxiter=50, start=None):
        d = x.shape[1]
        xx, yy = x[:ntrain], y[:ntrain]
        yy = (yy - np.mean(yy)) / max(np.std(yy), 1e-12)
        bounds = ([(np.log(0.025), np.log(5.0))] * d
                  + [(np.log(0.015), np.log(3.0))] * d
                  + [(-12.0, 7.0)] * d + [(-23.0, -0.01)])
        theta = list(np.full(2 * d, np.log(0.3))) + list(np.full(d, -2.0)) + [-9.0]
        if start is not None:
            theta = start
        def fun(t):
            try:
                k, _, grad = self.matrix(xx, t, True)
                c = cho_factor(k, lower=True, check_finite=False)
                s = cho_solve(c, np.column_stack((yy, np.ones(len(yy)))), check_finite=False)
                mean = s[:, 0].sum() / s[:, 1].sum()
                a = s[:, 0] - mean * s[:, 1]
                yy2 = max(float((yy - mean) @ a), 1e-20)
                nll = 0.5 * len(yy) * np.log(yy2 / len(yy)) + np.log(c[0].diagonal()).sum()
                inv = cho_solve(c, np.eye(len(yy)), check_finite=False)
                gmat = 0.5 * (inv - len(yy) / yy2 * np.outer(a, a))
                g = np.array([np.sum(gmat * v) for v in grad])
                return nll, g
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return 1e20, np.zeros(len(t))
        opt = bounded_minimize(fun, theta, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 2e-7, "gtol": 1e-4, "maxls": 12})
        self.theta = opt.x
        self.nll = opt.fun
        self.iterations = opt.nit
        return self


class PowerModel(KernelModel):
    def __init__(self, kind="m52", mode="power2"):
        self.kind = kind
        self.mode = mode
        self.power = int(mode[-1])

    def powered_integral(self, x, ell, p):
        if self.kind == "rbf":
            return one_integrals(x, ell / np.sqrt(p), "rbf")[0]
        a = (np.sqrt(5) if self.kind == "m52" else np.sqrt(3)) / ell
        polynomial = np.array([1., 1., 1 / 3]) if self.kind == "m52" else np.array([1., 1.])
        coefficients = np.array([1.])
        for j in range(p):
            coefficients = np.convolve(coefficients, polynomial)
        out = np.zeros(len(x))
        for degree, c in enumerate(coefficients):
            factor = c * gamma(degree + 1) / (a * p ** (degree + 1))
            out += factor * (gammainc(degree + 1, p * a * x)
                             + gammainc(degree + 1, p * a * (1 - x)))
        return out

    def matrix(self, x, theta, gradient=False):
        n, d = x.shape
        ell = np.exp(theta[:d])
        ks, dks, _ = components(x, ell, self.kind, centered=False, gradient=gradient)
        base = sum(ks) / d
        k = base ** self.power
        grad = []
        if gradient:
            factor = self.power * base ** (self.power - 1) / d
            grad = [factor * dk for dk in dks]
            q = np.zeros(n)
        else:
            moments = [np.ones(n)] + [np.zeros(n) for j in range(self.power)]
            for axis in range(d):
                qs = [np.ones(n)] + [self.powered_integral(x[:, axis], ell[axis], r)
                                     for r in range(1, self.power + 1)]
                moments = [sum(binom(r, j) * moments[r - j] * qs[j] for j in range(r + 1))
                           for r in range(self.power + 1)]
            q = moments[-1] / d ** self.power
        noise = np.exp(theta[d])
        k.flat[::n + 1] += noise
        if gradient:
            grad.append(np.eye(n) * noise)
        return k, q, grad


class MixedAnovaModel(KernelModel):
    def __init__(self, kind="m32", mode="mixedanova"):
        self.kind = kind
        self.mode = mode

    def matrix(self, x, theta, gradient=False):
        n, d = x.shape
        ell = np.exp(theta[:d])
        smooth, ds, _ = components(x, ell, "rbf", centered=True, gradient=gradient)
        rough, dr, _ = components(x, ell * 0.5, self.kind, centered=True, gradient=gradient)
        tau = expit(theta[2 * d:3 * d])
        ts = np.exp(theta[d:2 * d])
        ks = [(1 - t) * s + t * r for t, s, r in zip(tau, smooth, rough)]
        factors = [1 + t * k for t, k in zip(ts, ks)]
        norm_prod = np.prod(1 + ts)
        norm = norm_prod - 1
        prod = np.ones((n, n))
        for f in factors:
            prod *= f
        k = (prod - 1) / norm
        grad = []
        if gradient:
            left = [np.ones((n, n))]
            for f in factors[:-1]:
                left.append(left[-1] * f)
            right = np.ones((n, n))
            dl, dw, dm = [None] * d, [None] * d, [None] * d
            for j in range(d - 1, -1, -1):
                other = left[j] * right / norm
                dk = (1 - tau[j]) * ds[j] + tau[j] * dr[j]
                dl[j] = other * ts[j] * dk
                dw[j] = other * ts[j] * ks[j] - k * (norm_prod / norm * ts[j] / (1 + ts[j]))
                dm[j] = other * ts[j] * tau[j] * (1 - tau[j]) * (rough[j] - smooth[j])
                right *= factors[j]
            grad = dl + dw + dm
        noise = np.exp(theta[-1])
        k.flat[::n + 1] += noise
        if gradient:
            grad.append(np.eye(n) * noise)
        return k, np.zeros(n), grad

    def fit(self, x, y, ntrain=512, maxiter=60, start=None):
        d = x.shape[1]
        xx, yy = x[:ntrain], y[:ntrain]
        yy = (yy - np.mean(yy)) / max(np.std(yy), 1e-12)
        bounds = ([(np.log(0.025), np.log(3.0))] * d
                  + [(-12.0, 3.0)] * d + [(-15.0, 8.0)] * d + [(-25.0, -0.01)])
        theta = list(np.full(d, np.log(0.3))) + list(np.full(d, -1.0)) + list(np.full(d, -4.0)) + [-12.0]
        if start is not None:
            theta = start
        def fun(t):
            try:
                k, _, grad = self.matrix(xx, t, True)
                c = cho_factor(k, lower=True, check_finite=False)
                s = cho_solve(c, np.column_stack((yy, np.ones(len(yy)))), check_finite=False)
                mean = s[:, 0].sum() / s[:, 1].sum()
                a = s[:, 0] - mean * s[:, 1]
                yy2 = max(float((yy - mean) @ a), 1e-20)
                nll = 0.5 * len(yy) * np.log(yy2 / len(yy)) + np.log(c[0].diagonal()).sum()
                inv = cho_solve(c, np.eye(len(yy)), check_finite=False)
                gmat = 0.5 * (inv - len(yy) / yy2 * np.outer(a, a))
                g = np.array([np.sum(gmat * v) for v in grad])
                return nll, g
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return 1e20, np.zeros(len(t))
        opt = bounded_minimize(fun, theta, method="L-BFGS-B", jac=True, bounds=bounds,
                               options={"maxiter": maxiter, "ftol": 2e-7, "gtol": 1e-4, "maxls": 12})
        self.theta, self.nll, self.iterations = opt.x, opt.fun, opt.nit
        return self
