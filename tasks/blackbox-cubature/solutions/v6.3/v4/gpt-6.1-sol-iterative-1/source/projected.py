import time
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from kernels import kernel, kernel_mean, polynomial_features
from projection import positive_power_mean


def linear_projected_mean(x, direction):
    weights = np.abs(direction/np.abs(direction).sum())
    weights = weights[weights > 1e-16].astype(np.longdouble)
    u = (x-.5)@direction/np.abs(direction).sum()+.5
    t = np.maximum(u, 1-u).astype(np.longdouble)
    c = .5+.5*weights.sum()-t
    locations = np.zeros(1, dtype=np.longdouble)
    signs = np.ones(1, dtype=np.longdouble)
    for w in weights:
        locations = np.r_[locations, locations+w]
        signs = np.r_[signs, -signs]
    d = len(weights)
    terms = np.maximum(c[:, None]-locations[None, :], 0)**(d+1)
    denom = math.factorial(d+1)*np.prod(weights)
    tail = (terms@signs)/denom
    error = np.finfo(np.longdouble).eps*np.sum(terms, axis=1)/denom
    mean = np.asarray(1.5-t-2*tail, dtype=float)
    for idx in np.flatnonzero(error > 2e-15):
        hinge = positive_power_mean(np.asarray(direction)/np.abs(direction).sum(),
                                     .5-float(t[idx]), 1)
        mean[idx] = 1.5-float(t[idx])-2*float(hinge)
    return mean


def projected_mean(x, direction, ell):
    scale = np.abs(direction).sum()
    weights = np.abs(direction)/scale
    u = (x-.5)@direction/scale+.5
    period = max(4., 1+10*ell)
    count = int(np.ceil(10*period/(2*np.pi*ell)))
    frequency = np.arange(count+1)
    omega = 2*np.pi*frequency/period
    coefficient = (np.sqrt(2*np.pi)*ell/period *
                   np.exp(-.5*(ell*omega)**2) *
                   np.prod(np.sinc(frequency[:, None]*weights[None, :]/period), axis=1))
    value = np.full(len(x), coefficient[0])
    for start in range(1, len(coefficient), 256):
        stop = min(len(coefficient), start+256)
        value += 2*np.cos((u[:, None]-.5)*omega[None, start:stop])@coefficient[start:stop]
    return value


def unpack(theta, initial, masks):
    ng = len(initial)
    ell = np.exp(theta[:ng])
    amp = np.exp(theta[ng:2*ng])
    dirs = initial.copy()
    index = 2*ng
    for j, mask in enumerate(masks):
        dirs[j, mask] = theta[index:index+mask.sum()]
        index += mask.sum()
    return ell, amp, dirs


def fit_projected(x, y, base_theta, directions, maxiter=70, trend=2,
                   deadline=None, prune=.025, initial_amplitudes=None, kind="rbf",
                   pivot=False, freeze=False):
    n, d = x.shape
    directions = np.asarray(directions)
    ng = len(directions)
    masks = [np.abs(w) > prune*np.max(np.abs(w)) for w in directions]
    initial_dirs = np.array([np.where(mask, w, 0) for w, mask in zip(directions, masks)])
    if freeze:
        masks = [np.zeros(d, dtype=bool) for _ in directions]
    if pivot:
        for j, mask in enumerate(masks):
            idx = int(np.argmax(np.abs(initial_dirs[j])))
            initial_dirs[j] /= abs(initial_dirs[j, idx])
            mask[idx] = False
    yy = (y-y.mean())/max(np.std(y), 1e-12)
    p = polynomial_features(x, trend)
    nf = n-p.shape[1]
    kb = kernel(x, x, base_theta)
    z = x-.5
    cache = {}

    def objective(theta):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError()
        try:
            ell, amps, dirs = unpack(theta, initial_dirs, masks)
            scale = 1+amps.sum()
            parts = []
            differences = []
            for w, e in zip(dirs, ell):
                l1 = np.abs(w).sum()
                u = z@w/l1
                diff = (u[:, None]-u[None, :])
                if kind == "linear":
                    parts.append(np.maximum(1-np.abs(diff), 0))
                else:
                    diff /= e
                    parts.append(np.exp(-.5*diff*diff))
                differences.append(diff)
            k = kb.copy()
            for a, kr in zip(amps, parts):
                k += a*kr
            k /= scale
            clean = k.copy()
            noise = np.exp(theta[-1])
            k[np.diag_indices(n)] += noise+1e-12
            cf = cho_factor(k, lower=True, check_finite=False)
            sol = cho_solve(cf, np.column_stack((yy, p)), check_finite=False)
            ky, kp = sol[:, 0], sol[:, 1:]
            cp = cho_factor(p.T@kp, lower=True, check_finite=False)
            beta = cho_solve(cp, p.T@ky, check_finite=False)
            alpha = ky-kp@beta
            s = max(float(yy@alpha), 1e-16)
            value = nf*np.log(s/nf)+2*np.log(np.diag(cf[0])).sum()
            value += 2*np.log(np.diag(cp[0])).sum()
            ki = cho_solve(cf, np.eye(n), check_finite=False)
            ki -= kp@cho_solve(cp, kp.T, check_finite=False)
            weight = ki-nf/s*np.outer(alpha, alpha)
            grad = []
            for j in range(ng):
                grad.append(0. if kind == "linear" else
                            np.sum(weight*(amps[j]/scale*parts[j]*differences[j]**2)))
            for j in range(ng):
                grad.append(np.sum(weight*(amps[j]/scale*(parts[j]-clean))))
            for j in range(ng):
                w = dirs[j]
                l1 = np.abs(w).sum()
                diff = differences[j]
                if kind == "linear":
                    common = -amps[j]/scale*np.sign(diff)
                    unscaled = diff
                else:
                    common = -amps[j]/scale*parts[j]*diff/ell[j]
                    unscaled = diff*ell[j]
                for kdim in np.flatnonzero(masks[j]):
                    du = (x[:, kdim, None]-x[None, :, kdim])/l1
                    du -= unscaled*np.sign(w[kdim])/l1
                    grad.append(np.sum(weight*common*du))
            grad.append(noise*np.trace(weight))
            if value < cache.get("value", np.inf):
                cache.update(value=value, theta=theta.copy())
            return float(value), np.asarray(grad)
        except (np.linalg.LinAlgError, ValueError):
            return 1e20, np.zeros(len(theta))

    if initial_amplitudes is None:
        initial_amplitudes = np.full(ng, 10.)
    initial = np.r_[np.full(ng, 0. if kind == "linear" else np.log(.12)),
                    np.log(np.clip(initial_amplitudes, 1e-4, 1e7)),
                    np.concatenate([w[m] for w, m in zip(initial_dirs, masks)]), np.log(1e-6)]
    bounds = ([(0., 0.)]*ng if kind == "linear" else
              [(np.log(.008), np.log(2.))]*ng)
    bounds += [(np.log(1e-5), np.log(1e8))]*ng
    if pivot:
        bounds += [(max(-1.8, v-.3), min(1.8, v+.3))
                   for w, mask in zip(initial_dirs, masks) for v in w[mask]]
    else:
        bounds += [(-2., 2.)]*(len(initial)-2*ng-1)
    bounds += [(np.log(1e-12), np.log(.3))]
    try:
        result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": maxiter, "ftol": 2e-8, "maxls": 12})
        theta = cache.get("theta", result.x)
    except TimeoutError:
        theta = cache.get("theta", initial)
    ell, amps, dirs = unpack(theta, initial_dirs, masks)
    return {"base_theta": base_theta, "ell": ell, "amps": amps, "dirs": dirs,
            "noise": np.exp(theta[-1]), "trend": trend,
            "nll": cache.get("value", np.inf), "kind": kind}


def projected_kernel(x, z, model):
    k = kernel(x, z, model["base_theta"])
    for w, ell, amp in zip(model["dirs"], model["ell"], model["amps"]):
        l1 = np.abs(w).sum()
        u = (x-.5)@w/l1
        v = (z-.5)@w/l1
        diff = u[:, None]-v[None, :]
        if model.get("kind") == "linear":
            k += amp*np.maximum(1-np.abs(diff), 0)
        else:
            k += amp*np.exp(-.5*(diff/ell)**2)
    return k/(1+model["amps"].sum())


def projected_kernel_mean(x, model):
    m = kernel_mean(x, model["base_theta"])
    for w, ell, amp in zip(model["dirs"], model["ell"], model["amps"]):
        if model.get("kind") == "linear":
            m += amp*linear_projected_mean(x, w)
        else:
            m += amp*projected_mean(x, w, ell)
    return m/(1+model["amps"].sum())


def integrate_projected(x, y, model, predict=None):
    n = len(x)
    k = projected_kernel(x, x, model)
    k[np.diag_indices(n)] += model["noise"]+1e-12
    cf = cho_factor(k, lower=True, check_finite=False)
    p = polynomial_features(x, model["trend"])
    sol = cho_solve(cf, np.column_stack((y, p)), check_finite=False)
    ky, kp = sol[:, 0], sol[:, 1:]
    cp = cho_factor(p.T@kp, lower=True, check_finite=False)
    beta = cho_solve(cp, p.T@ky, check_finite=False)
    alpha = ky-kp@beta
    estimate = beta[0]+projected_kernel_mean(x, model)@alpha
    if predict is not None:
        pred = polynomial_features(predict, model["trend"])@beta+projected_kernel(predict, x, model)@alpha
        return estimate, pred
    return estimate
