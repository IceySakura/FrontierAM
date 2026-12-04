import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from kernels import polynomial_features


def activations(u, knots, beta, derivative=False):
    t = u[:, None]-knots[None, :]
    h = np.maximum(t, 0)
    s = .5+.5*np.tanh(beta*t)
    a = np.stack((s, h, h*h, h*h*h), axis=-1)
    if derivative:
        da = np.stack((2*beta*s*(1-s), (t > 0).astype(float), 2*h, 3*h*h), axis=-1)
        return a.reshape(len(u), -1), da
    return a.reshape(len(u), -1)


def fit_free(x, y, initial, degree=3, nknots=12, maxiter=40, deadline=None):
    z = x-.5
    n, d = x.shape
    ng = len(initial)
    base = polynomial_features(x, degree)
    q, rbase = np.linalg.qr(base, mode="reduced")
    std = max(np.std(y), 1e-12)
    yy = (y-y.mean())/std
    yp = yy-q@(q.T@yy)
    directions = np.asarray(initial)
    u0 = z@directions.T/np.abs(directions).sum(axis=1)[None, :]+.5
    knots = np.quantile(u0, np.linspace(.04, .96, nknots), axis=0).T
    params = np.column_stack((directions, knots))
    models = []
    # Continuation permits smooth early fits before sharpening discontinuities.
    for beta in (30, 120, 480, 1920):
        cache = {}

        def objective(flat):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError()
            p = flat.reshape(ng, d+nknots)
            w, c = p[:, :d], p[:, d:]
            scale = np.abs(w).sum(axis=1)
            u = z@w.T/scale[None, :]+.5
            hs, ds = [], []
            for j in range(ng):
                a, da = activations(u[:, j], c[j], beta, True)
                hs.append(a)
                ds.append(da)
            h = np.concatenate(hs, axis=1)
            hp = h-q@(q.T@h)
            aa = hp.T@hp
            aa.flat[::len(aa)+1] += n*1e-10
            cf = cho_factor(aa, lower=True, check_finite=False)
            coef = cho_solve(cf, hp.T@yp, check_finite=False)
            residual = yp-hp@coef
            loss = residual@residual+n*1e-10*(coef@coef)
            gradients = []
            for j in range(ng):
                cj = coef[j*nknots*4:(j+1)*nknots*4].reshape(nknots, 4)
                slopes = np.sum(ds[j]*cj[None, :, :], axis=2)
                delta = -2*residual[:, None]*slopes
                g = delta.sum(axis=1)
                gw = (g@z-(g@(u[:, j]-.5))*np.sign(w[j]))/scale[j]
                gradients.append(np.r_[gw, -delta.sum(axis=0)])
            if loss < cache.get("loss", np.inf):
                cache.update(loss=loss, params=p.copy(), hc=coef.copy())
            return float(loss), np.array(gradients).ravel()

        bounds = ([(-2, 2)]*d+[(.005, .995)]*nknots)*ng
        try:
            minimize(objective, params.ravel(), jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": maxiter, "ftol": 2e-10, "maxls": 12})
        except (TimeoutError, np.linalg.LinAlgError, ValueError):
            if not cache:
                break
        params = cache["params"]
        w, c = params[:, :d], params[:, d:]
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        params[:, :d] = w
        u = z@w.T/np.abs(w).sum(axis=1)[None, :]+.5
        h = np.concatenate([activations(u[:, j], c[j], beta) for j in range(ng)], axis=1)
        hc = cache["hc"]*std
        pc = solve_triangular(rbase, q.T@(y-h@hc), check_finite=False)
        models.append({"directions": w.copy(), "knots": c.copy(), "beta": beta,
                       "hc": hc, "pc": pc, "degree": degree})
        if deadline is not None and time.monotonic() > deadline:
            break
    return models


def predict_free(x, model):
    w = model["directions"]
    u = (x-.5)@w.T/np.abs(w).sum(axis=1)[None, :]+.5
    h = np.concatenate([activations(u[:, j], model["knots"][j], model["beta"])
                         for j in range(len(w))], axis=1)
    return polynomial_features(x, model["degree"])@model["pc"]+h@model["hc"]


def integrate_free(model):
    ngrid = 131072
    freq = np.arange(ngrid//2+1)
    grid = np.arange(ngrid)/ngrid
    width = model["knots"].shape[1]*4
    total = model["pc"][0]
    for j, w in enumerate(model["directions"]):
        weights = np.abs(w)/np.abs(w).sum()
        char = np.prod(np.sinc(freq[:, None]*weights[None, :]), axis=1)
        char[1::2] *= -1
        density = np.fft.irfft(char, n=ngrid)*ngrid
        hc = model["hc"][j*width:(j+1)*width]
        value = activations(grid, model["knots"][j], model["beta"])@hc
        endpoint = activations(np.array([1.]), model["knots"][j], model["beta"])@hc
        value[0] = (value[0]+endpoint[0])/2
        total += density@value/ngrid
    return total
