"""Two-dimensional integration with validation and optional edge subtraction."""

from functools import lru_cache
from math import isqrt

import numpy as np
from scipy.special import roots_legendre

from edges import Jump, contribution, crossings, find_planes_2d, follow_parallel
from kinks import scout_kinks, find_kinks, follow_kinks
from localpeak import detect as detect_peak, integrate_2d as integrate_peak
from regions import integrate as integrate_regions, parallel_gauss


@lru_cache(maxsize=128)
def gauss(n):
    t, w = roots_legendre(n)
    return (1+t)*.5, w*.5


def tensor(t, u=None):
    if u is None:
        u = t
    return np.stack(np.meshgrid(t, u, indexing="ij"), axis=-1).reshape(-1, 2)


def integrate(oracle, budget, seed):
    if budget < 1000:
        t, w = gauss(isqrt(budget))
        return w @ oracle(tensor(t)).reshape(len(t), len(t)) @ w
    t = np.linspace(0, 1, 17)
    f = oracle(tensor(t)).reshape(len(t), len(t))
    if hasattr(oracle,"save"):
        w0 = np.r_[1,np.tile([4,2],len(t)//2-1),4,1]/(3*(len(t)-1))
        oracle.save(w0@f@w0)
    sd = np.std(f)
    if sd <= 1e-14*max(1, abs(np.mean(f))):
        return np.mean(f)
    a = np.zeros((2*len(t), 2))
    a[:len(t), 1] = t
    a[len(t):, 0] = t
    blocks = np.r_[f.T, f]
    axes = np.repeat([0, 1], len(t))
    cr = crossings(oracle, axes, a, t, blocks, sd, max_candidates=42)
    rng = np.random.default_rng(seed)
    models = find_planes_2d(oracle, cr, sd, rng)
    follow_parallel(oracle, models, sd, rng, reserve=785, samples=63)
    if not models and oracle.left >= 1420:
        box = detect_peak(oracle,tensor(t),f.ravel(),lambda p:0.)
        if box is not None:
            return integrate_peak(oracle,box)
    if oracle.left >= 1300:
        fixed = list(models)
        def correction(p):
            return contribution(fixed, p)
        residual = (f.ravel()-correction(tensor(t))).reshape(f.shape)
        if not models:
            indices = np.r_[np.round(np.linspace(2,len(t)-3,6)).astype(int),
                             len(t)+np.round(np.linspace(2,len(t)-3,5)).astype(int)]
            t2 = np.linspace(0,1,2*len(t)-1)
            pts = np.broadcast_to(a[indices,None], (len(indices),len(t)-1,2)).copy()
            pts[np.arange(len(indices)),:,axes[indices]] = t2[None,1::2]
            y = np.empty((len(indices),len(t2)))
            y[:,::2] = np.r_[residual.T,residual][indices]
            y[:,1::2] = oracle(pts.reshape(-1,2)).reshape(pts.shape[:2])
            sk = scout_kinks(oracle,t2,y,a[indices],axes[indices],correction,sd,count=25)
        else:
            sk = scout_kinks(oracle,t,np.r_[residual.T,residual],a,axes,correction,sd,count=20)
        models.extend(find_kinks(oracle,sk,sd,correction,rng,reserve=860))
    if models and oracle.left >= 1100:
        fixed = list(models)
        models.extend(follow_kinks(oracle,fixed,sd,lambda p:contribution(fixed,p),rng))
    if len(models)>=5 and all(isinstance(m,Jump) for m in models):
        n = models[0].normal
        if all(abs(m.normal@n)>.999998 for m in models):
            est = parallel_gauss(oracle,models)
            if est is not None:
                return est
    if models and any(getattr(m,"varying",False) for m in models):
        def correction(p):
            return contribution(models,p)
        est = integrate_regions(oracle, models, correction, sd)
        if est is not None:
            return est + sum(m.integral() for m in models)
    n = isqrt(oracle.left)
    nx = ny = n
    zz = (f.ravel()-contribution(models,tensor(t))).reshape(f.shape)
    rough = np.array([np.quantile(abs(np.diff(zz,n=4,axis=j)),.94) for j in range(2)])
    rough += .0012*sd
    ratio = np.clip((rough[0]/rough[1])**.12,.83,1.20)
    if abs(np.log(ratio))>.081:
        nx = max(1,int(np.sqrt(oracle.left*ratio)))
        ny = oracle.left//nx
    q, w = gauss(nx)
    r, v = gauss(ny)
    p = tensor(q,r)
    values = oracle(p)-contribution(models, p)
    return w @ values.reshape(nx,ny) @ v + sum(m.integral() for m in models)
