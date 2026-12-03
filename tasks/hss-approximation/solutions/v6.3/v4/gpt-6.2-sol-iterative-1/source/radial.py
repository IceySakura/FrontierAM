"""Optional radial-kernel candidate, fitted only to oracle columns."""

import numpy as np
from scipy.optimize import minimize_scalar


_GRID = np.geomspace(1e-5, 50.0, 3000)


def _ker(t, kind, param):
    t = np.maximum(t, 0.0)
    if kind == "rq":
        return np.power(1.0+t, -param)
    if kind == "rbf":
        return np.exp(-t)
    r = np.sqrt(t)
    if kind == "m05":
        return np.exp(-r)
    if kind == "m15":
        return (1+r)*np.exp(-r)
    if kind == "m25":
        return (1+r+r*r/3)*np.exp(-r)
    return (1+r+0.4*r*r+r*r*r/15)*np.exp(-r)


def _dist(col, amp, kind, param):
    q = np.clip(col/amp,1e-15,1.0)
    if kind == "rq":
        return np.expm1(-np.log(q)/param)
    if kind == "rbf":
        return -np.log(q)
    if kind == "m05":
        return np.log(q)**2
    y = _ker(_GRID**2,kind,param)
    return np.interp(-np.log(q),-np.log(y),_GRID**2)


def radial_fit(y, ids):
    n, ns = y.shape
    diag = y[ids,np.arange(ns)]
    off = np.ones_like(y, dtype=bool)
    off[ids,np.arange(ns)] = False
    lo = float(np.max(y[off]))*(1+1e-9)
    hi = max(lo*1.001,float(np.median(diag))*1.03)
    if hi <= 0 or not np.isfinite(hi) or np.sum(y[off]>0) < 0.97*np.sum(off):
        return None, np.inf
    norm2 = float(np.sum(y[off]**2))
    data = y.copy()
    data[~off] = 0.0
    hs = max(3, ns//2)
    order = np.argsort(np.mean(data,axis=0))
    train = order[::2]
    hold = order[1::2]

    def model(amp, kind, power, dims, train_ix, test_ix=None, full=False):
        anchor = ids[train_ix]
        m = len(anchor)
        dt = _dist(data[:,train_ix],amp,kind,power)
        dt[anchor,np.arange(m)] = 0.0
        da = dt[anchor]
        avg = da.mean(axis=0)
        gram = -0.5*(da-avg-avg[:,None]+avg.mean())
        e,w = np.linalg.eigh((gram+gram.T)*0.5)
        e,w = e[-dims:],w[:,-dims:]
        points = -0.5 * ((dt-dt.mean(axis=1,keepdims=True)-avg+avg.mean()) @
                         (w / np.sqrt(np.maximum(e,1e-12))))
        if full:
            left = points
            right = points
        else:
            left = points
            right = points[ids[test_ix]]
        dis = np.maximum(np.sum(left**2,axis=1)[:,None]+np.sum(right**2,axis=1)[None,:]-2*left@right.T,0.0)
        model = amp*_ker(dis,kind,power)
        if full:
            model[np.diag_indices(n)] = np.median(diag)
            model[ids,ids] = diag
            return model
        return float(np.sum(((model-data[:,test_ix])*off[:,test_ix])**2))

    best = None
    value = np.inf
    amps = np.linspace(lo,hi,4)
    kernels = [("m05",1.),("m15",1.),("m25",1.),("m35",1.),("rbf",1.)]
    kernels += [("rq", t) for t in (0.3,0.5,0.8,1.0,1.5,2.5,4.0,8.0)]
    for kind,power in kernels:
        for dim in range(1,min(4,hs-1)+1):
            for amp in amps:
                s = model(amp,kind,power,dim,train,hold)
                if s < value:
                    value = s
                    best = amp,kind,power,dim
    if best is None:
        return None,np.inf
    amp,kind,power,dim = best
    if value > 0.3 * norm2:
        return None,float(np.sqrt(value/max(norm2,1e-300)))
    if hi-lo > 1e-6*hi:
        opt = minimize_scalar(lambda a: model(a,kind,power,dim,train,hold),
                              method="bounded",bounds=(lo,hi),
                              options={"xatol":hi*1e-8,"maxiter":24})
        if opt.fun < value:
            amp,value = opt.x,opt.fun
    if kind == "rq":
        opt = minimize_scalar(lambda x: model(amp,kind,np.exp(x),dim,train,hold),
                              method="bounded",bounds=(np.log(max(0.2,power/2)),
                                                       np.log(min(30.,power*2))),
                              options={"xatol":.001,"maxiter":16})
        if opt.fun < value:
            power,value = np.exp(opt.x),opt.fun
    inds = np.arange(ns)
    a = model(amp,kind,power,dim,inds,full=True)
    residual = np.linalg.norm((a[:,ids]-data)*off)/max(np.sqrt(norm2),1e-300)
    return (a+a.T)*0.5, float(max(residual,np.sqrt(value/max(np.sum(data[:,hold]**2),1e-300))))
