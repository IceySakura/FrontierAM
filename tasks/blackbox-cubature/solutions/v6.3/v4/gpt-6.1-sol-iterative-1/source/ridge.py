import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from kernels import polynomial_features
from projection import cubic_profile_integral


def discover_directions(x, y, seed, count=3, degree=3, deadline=None,
                         return_models=False, initial=None):
    z = x-.5
    n, d = x.shape
    p = polynomial_features(x, degree)
    q, rbase = np.linalg.qr(p, mode="reduced")
    ystd = max(np.std(y), 1e-12)
    yy = (y-y.mean())/ystd
    yp = yy-q@(q.T@yy)
    residual = yp.copy()
    rng = np.random.default_rng(seed)
    nbasis = 24
    knots = np.r_[np.zeros(4), np.linspace(0, 1, nbasis-2)[1:-1], np.ones(4)]
    spline = BSpline(knots, np.eye(nbasis), 3)
    dspline = spline.derivative()
    directions = np.empty((0, d))
    errors = []
    models = []
    for step in range(count if initial is None else 1):
        if deadline is not None and time.monotonic() > deadline:
            break
        if initial is None:
            covariance = z.T@(residual[:, None]*z)/n
            _, eig = np.linalg.eigh(covariance)
            candidates = np.vstack((np.eye(d), eig.T, rng.normal(size=(64, d))))
            candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
            best = None
            for w in candidates:
                u = z@w/np.abs(w).sum()+.5
                h = spline(u)
                h -= q@(q.T@h)
                aa = h.T@h
                aa.flat[::len(aa)+1] += n*1e-8
                coef = np.linalg.solve(aa, h.T@residual)
                pred = h@coef
                reduction = 2*residual@pred-pred@pred
                if best is None or reduction > best[0]:
                    best = reduction, w.copy()
            directions = np.vstack((directions, best[1]))
        else:
            directions = np.array(initial, dtype=float)
        cache = {}

        def objective(flat):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError()
            w = flat.reshape(-1, d)
            scale = np.abs(w).sum(axis=1)
            u = z@w.T/scale[None, :]+.5
            h = np.concatenate([spline(u[:, j]) for j in range(len(w))], axis=1)
            hp = h-q@(q.T@h)
            aa = hp.T@hp
            aa.flat[::len(aa)+1] += n*1e-8
            cf = cho_factor(aa, lower=True, check_finite=False)
            coef = cho_solve(cf, hp.T@yp, check_finite=False)
            r = yp-hp@coef
            loss = r@r+n*1e-8*(coef@coef)
            grad = []
            for j in range(len(w)):
                slope = dspline(u[:, j])@coef[j*nbasis:(j+1)*nbasis]
                g = -2*r*slope
                grad.append((g@z-(g@(u[:, j]-.5))*np.sign(w[j]))/scale[j])
            if loss < cache.get("loss", np.inf):
                cache.update(loss=loss, w=w.copy(), residual=r.copy(), coef=coef.copy())
            return float(loss), np.array(grad).ravel()

        try:
            minimize(objective, directions.ravel(), jac=True, method="L-BFGS-B",
                     options={"maxiter": 55, "ftol": 2e-9, "maxls": 12})
        except (TimeoutError, np.linalg.LinAlgError):
            if not cache:
                directions = directions[:-1]
                break
        directions = cache["w"]
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        residual = cache["residual"]
        errors.append(float(np.mean(residual*residual)))
        if return_models:
            u = z@directions.T/np.abs(directions).sum(axis=1)[None, :]+.5
            h = np.concatenate([spline(u[:, j]) for j in range(len(directions))], axis=1)
            hc = cache["coef"]*ystd
            pc = solve_triangular(rbase, q.T@(y-h@hc), check_finite=False)
            models.append({"directions": directions.copy(), "knots": knots,
                           "nbasis": nbasis, "degree": degree, "hc": hc, "pc": pc})
    if return_models:
        return directions, errors, models
    return directions, errors


def predict_surrogate(x, model):
    w = model["directions"]
    u = (x-.5)@w.T/np.abs(w).sum(axis=1)[None, :]+.5
    spline = BSpline(model["knots"], np.eye(model["nbasis"]), 3)
    h = np.concatenate([spline(u[:, j]) for j in range(len(w))], axis=1)
    return polynomial_features(x, model["degree"])@model["pc"]+h@model["hc"]


def integrate_surrogate(model):
    result = model["pc"][0]
    width = model["nbasis"]
    for j, w in enumerate(model["directions"]):
        result += cubic_profile_integral(w, model["knots"], model["hc"][j*width:(j+1)*width])
    return result
