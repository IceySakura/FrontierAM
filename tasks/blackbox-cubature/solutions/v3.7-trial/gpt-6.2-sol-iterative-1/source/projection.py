"""Coupled integration in a learned structural plane and its complement."""

import math
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from controls import hermite


def _ridge(X, y, reg):
    H = X.T @ X
    H.flat[::len(H)+1] += reg
    return np.linalg.solve(H, X.T @ y)


def _kernel_fit(train, y, width, reg):
    x = train/width
    K = np.exp(-.5*cdist(x, x, "sqeuclidean"))
    K.flat[::len(K)+1] += reg
    coef = cho_solve(cho_factor(K, lower=True, check_finite=False), y, check_finite=False)
    h = 1.+width*width
    weights = np.prod(width/np.sqrt(h))*np.exp(-.5*np.sum(train*train/h, axis=1))
    mean = float(weights @ coef)

    def predict(z):
        out = np.empty(len(z))
        for i in range(0, len(z), 1024):
            out[i:i+1024] = np.exp(-.5*cdist(z[i:i+1024]/width, x, "sqeuclidean")) @ coef
        return out

    return mean, predict


def _powers(n):
    while n:
        m = 1 << (n.bit_length()-1)
        yield m
        n -= m


def paired_projection(s, rot, base_mean, base, rank, active, sobol):
    """Accept the projected split only when reflected differences are small."""
    d, k = s.d, rank
    if not 2 <= k <= min(4, d-2) or s.remaining < 10500:
        return None

    def triangle(t):
        p = t.copy()
        p[:, k:] = 0.
        m = 2.*p-t
        n = len(t)
        a = np.vstack((p, t, m))
        y = (s.query(a @ rot.T)-base(a)).reshape(3, n)
        return y[0], .5*(y[1]+y[2])-y[0], y[1]

    t = sobol(s.rng, 128, d)
    f0, delta, r0 = triangle(t)
    vp, vd, vf = np.var(f0), np.var(delta), np.var(r0)
    if (vf <= 1e-19 or vd > .029*vf or vp > 1.45*vf
            or time.monotonic()-s.started > 11.):
        return None

    # Learn a zero-mean-adjusted Hermite control for the small complement term.
    coeff = _ridge(hermite(t), delta, max(4., .19*d))
    n = s.remaining
    # The noise in the complement is inexpensive to model. Reserve at least
    # one complete block of 512 outer points for it.
    nd = int(np.clip(n/(3.+np.sqrt(3.*max(vp, 1e-19)/max(vd, 1e-19))), 512, min(2048, n//7)))
    np0 = n-3*nd
    total = 0.
    for m in _powers(nd):
        x = sobol(s.rng, m, d)
        _, gain, _ = triangle(x)
        total += np.sum(gain-hermite(x) @ coeff)
    complement = coeff[0]+total/nd

    # Model the projected residual on this low-dimensional Gaussian. Decide
    # bandwidth on the independent 128-point pilot, then cross-fit the two sets.
    proj = t[:, :k]
    scale = np.clip((max(active[0],1e-15)/np.maximum(active[:k],.035*active[0]+1e-15))**.18,1.,2.4)
    best = np.mean((f0[96:]-np.mean(f0[:96]))**2)
    selected = None
    for length in (.25,.44,.68,1.08):
        w = scale*length
        for alpha in (.0025,.042):
            _, pr = _kernel_fit(proj[:96], f0[:96], w, alpha)
            err = np.mean((f0[96:]-pr(proj[96:]))**2)
            if err < .94*best:
                best = err
                selected = w,alpha

    zz, yy = [], []
    for m in _powers(np0):
        x = sobol(s.rng, m, k)
        q = np.zeros((m,d))
        q[:, :k] = x
        y = s.query(q @ rot.T)-base(q)
        zz.append(x)
        yy.append(y)
    if selected is None or len(zz)==1 or time.monotonic()-s.started > 17.:
        return float(base_mean+complement+sum(y.sum() for y in yy)/np0)
    x1,y1 = zz[0],yy[0]
    x2,y2 = np.vstack(zz[1:]),np.concatenate(yy[1:])
    if len(x2) < 384:
        return float(base_mean+complement+(y1.sum()+y2.sum())/np0)
    w,a = selected
    def corrected(source, values, target, truth):
        n0 = min(len(values),1568)
        mm,cv = _kernel_fit(source[:n0],values[:n0],w,a)
        return len(truth)*mm + np.sum(truth-cv(target))
    est = (corrected(x2,y2,x1,y1)+corrected(x1,y1,x2,y2))/np0
    return float(base_mean+complement+est)
