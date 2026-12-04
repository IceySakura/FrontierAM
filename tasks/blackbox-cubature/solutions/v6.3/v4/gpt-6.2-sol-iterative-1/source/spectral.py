"""Rotated Fourier-extension control variates with analytic cube means."""

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve


@dataclass
class Trend:
    frequencies: np.ndarray
    scales: np.ndarray
    coef: np.ndarray
    center: float

    def evaluate(self, x):
        z = (x-.5)@self.frequencies.T
        return (np.cos(z) @ self.coef[::2] + np.sin(z) @ self.coef[1::2] + self.center)

    def integral(self):
        m = np.sinc(self.frequencies/(2*np.pi)).prod(axis=1)
        return float(self.center + m @ self.coef[::2])


def gradient_samples(oracle, x, y=None, h=.00017, correction=None):
    n, d = x.shape
    points = x[:,None,:] + h*np.eye(d)[None,:,:]
    points = points.reshape(-1, d)
    p = oracle(points)
    if correction is not None:
        p -= correction(points)
    if y is None:
        y = oracle(x)
        if correction is not None:
            y -= correction(x)
    return (p.reshape(n,d)-y[:,None])/h


def curvature_samples(oracle,x,y,g,correction=None,h=.00017):
    """Share the forward gradient probes in second differences."""
    n,d = x.shape
    i,j = np.triu_indices(d,1)
    e = np.eye(d)*h
    off = np.r_[-e,e[i]+e[j]]
    points = (x[:,None,:]+off[None,:,:]).reshape(-1,d)
    vals = oracle(points)
    if correction is not None:
        vals -= correction(points)
    vals = vals.reshape(n,-1)
    out = np.empty((n,d,d))
    a = np.arange(d)
    out[:,a,a] = ((vals[:,:d]-y[:,None])+h*g)/(h*h)
    val = ((vals[:,d:]-y[:,None])-h*(g[:,i]+g[:,j]))/(h*h)
    out[:,i,j] = out[:,j,i] = val
    return out


def eigensystem(grads):
    norm = np.linalg.norm(grads, axis=1)
    usual = np.median(norm)
    if usual <= 1e-14 or not np.isfinite(grads).all():
        return None
    # Prevent a probe straddling a discontinuity from controlling the basis.
    scale = np.minimum(1, 3.5*usual/np.maximum(norm, usual*.001))
    g = grads*scale[:,None]
    gram = g.T @ g / len(g)
    v, u = np.linalg.eigh(gram)
    return np.sqrt(np.maximum(0,v[::-1])), u[:, ::-1].copy()


def modes(axis_cost, count):
    """Enumerate small signed lattice vectors by weighted frequency."""
    d = len(axis_cost)
    queue = [(0., (0,)*d)]
    seen = {queue[0][1]}
    vec = []
    cost = []
    while queue and len(vec)<count:
        c, a = heapq.heappop(queue)
        if any(a):
            vec.append(a)
            cost.append(c)
        num = sum(v!=0 for v in a)
        sign_allowed = num > 0
        if num==1 and max(abs(v) for v in a) >= 60:
            continue
        for j in range(d):
            signs = [1, -1] if sign_allowed and a[j]==0 and any(a[:j]) else [1]
            for s in signs:
                b = list(a)
                b[j] += s if a[j] >= 0 else -1
                b = tuple(b)
                if b not in seen:
                    seen.add(b)
                    k = sum(abs(v)*w for v,w in zip(b,axis_cost))
                    # Prefer smooth lower-order interactions slightly.
                    k *= 1 + .08*max(0,sum(v!=0 for v in b)-1)
                    heapq.heappush(queue,(k,b))
    return np.asarray(vec), np.asarray(cost)


def frequencies(eig, period, count, rank=None):
    v, u = eig
    if rank is None:
        rank = len(v)
    v, u = v[:rank], u[:, :rank]
    width = np.sum(abs(u), axis=0)
    freq = (2*np.pi/period)*u/width
    ratio = np.maximum(.018, v/max(v[0],1e-17))
    w = 1/(width*ratio**.69)
    w /= np.min(w)
    ids, cost = modes(w, count)
    return ids @ freq.T, 1/np.sqrt(1+(cost/3.5)**4)


def features(x, omega, scale):
    z = (x-.5) @ omega.T
    f = np.empty((len(x),2*len(omega)), dtype=float)
    f[:, ::2] = np.cos(z)*scale
    f[:, 1::2] = np.sin(z)*scale
    return f


def fit_grid(f, y, tr, va, lambdas):
    """Fit a ridge path. Validate on a contiguous low-discrepancy block."""
    g = f[tr].copy()
    yc = y[tr].mean()
    fc = g.mean(axis=0)
    g -= fc
    gram = g.T @ g
    n = gram.shape[0]
    rhs = g.T @ (y[tr]-yc)
    best = None
    for reg in lambdas:
        k = gram.copy()
        k.flat[::n+1] += reg*len(g)
        try:
            l = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
            beta = cho_solve((l,True),rhs,check_finite=False)
        except np.linalg.LinAlgError:
            continue
        c = float(yc-fc@beta)
        res = f[va]@beta+c-y[va]
        err = np.mean(res**2)**.5
        if best is None or err < best[0]:
            best = err, reg, beta, c
    return best


def learn(x, y, n_uniform, eig, deadline=None):
    if eig is None or eig[0][0] <= 0:
        return None
    eigenvalues, axes = eig
    d = len(eigenvalues)
    nfit = min(n_uniform-256, 1120)
    if nfit < 620:
        return None
    tr = np.r_[np.arange(nfit), np.arange(n_uniform,len(x))]
    va = slice(nfit, n_uniform)
    best = None
    rank_est = max(1,np.sum(eigenvalues > .0015*eigenvalues[0]))
    count = min(415, nfit//3)
    group = [(1.30, min(d, rank_est), count), (1.66, min(d, rank_est), count)]
    rank2 = max(1,np.sum(eigenvalues > .045*eigenvalues[0]))
    if rank2 < rank_est and rank2 <= 4:
        group += [(1.31, rank2, min(count, 320))]
    for period, rank, modes_n in group:
        om, sc = frequencies(eig, period, modes_n, rank)
        if len(om)==0:
            continue
        f = features(x, om, sc)
        vals = fit_grid(f,y,tr,va,(1e-11,2e-9,4e-7,8e-5,.008))
        if vals is None:
            continue
        rmse, reg, coef, c = vals
        if best is None or rmse < best[0]:
            best = rmse, om, sc, f, reg
    if best is None:
        return None
    err, om, sc, f, reg = best
    fc = f.mean(axis=0)
    yc = y.mean()
    g = f-fc
    k = g.T@g
    k.flat[::k.shape[0]+1] += reg*len(y)
    lf = cholesky(k,lower=True,overwrite_a=True,check_finite=False)
    coef = cho_solve((lf,True),g.T@(y-yc),check_finite=False)
    return Trend(om,sc,coef*np.repeat(sc,2),float(yc-fc@coef)), err
