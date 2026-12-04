"""Gaussian-process approximation with a learned full input metric."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import roots_legendre
from scipy.stats import qmc
from timing import bounded_minimize
from gp import stable_factor


class MetricModel:
    def __init__(self, kind="m52"):
        self.kind = kind

    def unpack(self, theta, d):
        l = np.zeros((d, d))
        l[np.diag_indices(d)] = np.exp(theta[:d])
        l[np.tril_indices(d, -1)] = theta[d:-1]
        return l

    def kernel(self, r2):
        if self.kind == "rbf":
            k = np.exp(-0.5 * r2)
            return k, k
        r = np.sqrt(5 * r2)
        ex = np.exp(-r)
        return (1 + r + r * r / 3) * ex, 5 / 3 * (1 + r) * ex

    def fit(self, x, y, ntrain=512, maxiter=70, start=None):
        xx, yy = x[:ntrain], y[:ntrain]
        n, d = xx.shape
        yy = (yy - yy.mean()) / max(yy.std(), 1e-12)
        dif = xx[:, None, :] - xx[None, :, :]
        ni, nj = np.tril_indices(d, -1)
        bounds = [(-2.3, 3.7)] * d + [(-35, 35)] * len(ni) + [(-23, -0.01)]
        theta = np.r_[np.full(d, np.log(3)), np.zeros(len(ni)), -9.0]
        if start is not None:
            theta = start
        def objective(theta):
            l = self.unpack(theta, d)
            u = dif @ l
            k, dk = self.kernel(np.sum(u * u, axis=2))
            noise = np.exp(theta[-1])
            k.flat[::n + 1] += noise
            try:
                c = cho_factor(k, lower=True, check_finite=False)
                sol = cho_solve(c, np.column_stack((yy, np.ones(n))), check_finite=False)
                mean = sol[:, 0].sum() / sol[:, 1].sum()
                a = sol[:, 0] - mean * sol[:, 1]
                yy2 = max(float((yy - mean) @ a), 1e-20)
                loss = n / 2 * np.log(yy2 / n) + np.log(c[0].diagonal()).sum()
                inv = cho_solve(c, np.eye(n), check_finite=False)
                gmat = 0.5 * (inv - n / yy2 * np.outer(a, a))
                gn = np.trace(gmat) * noise
                gd = -gmat * dk
                gl = np.einsum("ab,abi,abj->ij", gd, dif, u, optimize=True)
                grad = np.r_[np.diag(gl) * np.diag(l), gl[ni, nj], gn]
                return loss, grad
            except (np.linalg.LinAlgError, ValueError):
                return 1e20, np.zeros(len(theta))
        opt = bounded_minimize(objective, theta, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": maxiter, "ftol": 2e-7, "gtol": 1e-4, "maxls": 15})
        self.theta, self.nll, self.iterations = opt.x, opt.fun, opt.nit
        return self

    def integrate(self, x, y, power=16, order=32, return_mse=False):
        n, d = x.shape
        offset = float(np.mean(y))
        y = y - offset
        l = self.unpack(self.theta, d)
        tx = x @ l
        k, _ = self.kernel(cdist(tx, tx, "sqeuclidean"))
        k.flat[::n + 1] += np.exp(self.theta[-1])
        c = stable_factor(k)
        sol = cho_solve(c, np.column_stack((y, np.ones(n))), check_finite=False)
        m = sol[:, 0].sum() / sol[:, 1].sum()
        a = sol[:, 0] - m * sol[:, 1]
        if d <= 3:
            nodes, weights = roots_legendre(order)
            z = np.array(np.meshgrid(*([(nodes + 1) / 2] * d), indexing="ij")).reshape(d, -1).T
            w = weights / 2
            for j in range(d - 1):
                w = np.multiply.outer(w, weights / 2)
            w = w.ravel()
        else:
            z0 = qmc.Sobol(d, scramble=True, seed=287).random_base2(power - 1)
            z = np.vstack((z0, 1 - z0))
            w = np.full(len(z), 1 / len(z))
        result = offset + m
        estimates = []
        for start in range(0, len(z), 512):
            zz = z[start:start + 512] @ l
            kk, _ = self.kernel(cdist(zz, tx, "sqeuclidean"))
            pred = kk @ a
            result += w[start:start + len(zz)] @ pred
            estimates.extend(pred)
        info = {"mean": offset + m, "alpha_norm": float(np.linalg.norm(a)), "quad_values": np.array(estimates)}
        if return_mse:
            half = n // 2
            cc = stable_factor(k[:half, :half].copy())
            s = cho_solve(cc, np.column_stack((y[:half], np.ones(half))), check_finite=False)
            mm = s[:, 0].sum() / s[:, 1].sum()
            aa = s[:, 0] - mm * s[:, 1]
            info["mse"] = float(np.mean((y[half:] - mm - k[half:, :half] @ aa) ** 2))
        return float(result), info

    def validation_loss(self, x, y, train=1024):
        offset = float(np.mean(y[:train]))
        y = y - offset
        l = self.unpack(self.theta, x.shape[1])
        tx = x @ l
        k, _ = self.kernel(cdist(tx[:train], tx[:train], "sqeuclidean"))
        k.flat[::train + 1] += np.exp(self.theta[-1])
        c = stable_factor(k)
        s = cho_solve(c, np.column_stack((y[:train], np.ones(train))), check_finite=False)
        m = s[:, 0].sum() / s[:, 1].sum()
        a = s[:, 0] - m * s[:, 1]
        cross, _ = self.kernel(cdist(tx[train:], tx[:train], "sqeuclidean"))
        return float(np.mean((y[train:] - m - cross @ a) ** 2))
