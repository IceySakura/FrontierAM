"""Residual-checked radial kernel reconstruction from landmark columns."""

from __future__ import annotations

import numpy as np


def links():
    r = np.r_[np.linspace(0.,.2,1025), np.linspace(.201,50.,4096)]
    z = np.exp(-r)
    out = [("exp", r, z), ("m32", r, (1.+r)*z),
           ("m52", r, (1.+r+r*r/3)*z),
           ("m72", r, (1.+r+.4*r*r+r*r*r/15)*z),
           ("gauss", r, np.exp(-r*r))]
    out += [(float(a), None, None) for a in (.25,.4,.6,.8,1.,1.25,1.5,2.,3.,4.,6.,10.)]
    return out


def to_dist(a, scale, link):
    opt, r, v = link
    z = np.clip(a/scale,5.e-9,1.)
    if isinstance(opt,float):
        return np.expm1(np.minimum(24., -np.log(z)/opt))
    if opt == "gauss":
        return -np.log(z)
    if opt == "exp":
        return (-np.log(z))**2
    return np.interp(z, v[::-1], r[::-1])**2


def from_dist(d, scale, link):
    opt, _, _ = link
    if isinstance(opt,float):
        return scale*np.exp(-opt*np.log1p(d))
    if opt=="gauss":
        return scale*np.exp(-d)
    r=np.sqrt(d)
    z=scale*np.exp(-r)
    if opt=="m32":
        z*=1.+r
    elif opt=="m52":
        z*=1.+r+r*r/3.
    elif opt=="m72":
        z*=1.+r+.4*r*r+r*r*r/15.
    return z


def distance(x,z):
    y=x @ z.T
    y *= -2.
    y += np.sum(x*x,axis=1)[:,None]
    y += np.sum(z*z,axis=1)[None,:]
    return np.maximum(y,0.,out=y)


def fit_coords(d, landmarks):
    aa = d[landmarks].copy()
    np.fill_diagonal(aa,0.)
    m=aa.mean(axis=0)
    g=-.5*(aa-m[:,None]-m[None,:]+m.mean())
    e,u=np.linalg.eigh((g+g.T)*.5)
    e,u=e[::-1].copy(),u[:,::-1].copy()
    if e[0] <= 0.:
        return None
    q=-.5*(d-d.mean(axis=1)[:,None]-m[None,:]+m.mean())
    x=(q @ u) / np.sqrt(e.clip(e[0]*1.e-12))[None,:]
    x[landmarks] = u*np.sqrt(e.clip(0.))[None,:]
    return x, e


def landmarks(rng,n,count):
    # Stratification works whether the spatial ordering is good or arbitrary.
    j=np.arange(count)
    start=j*n//count
    return start+rng.integers(0,(j+1)*n//count-start)


def radial_candidate(cols, ids, x, y):
    """Return a dense radial proxy and an independent sketched residual ratio."""
    nc=ids.size
    n=cols.shape[0]
    if nc < 8 or not np.all(np.isfinite(cols)):
        return None, 1.
    train=ids[:nc-3]
    test=ids[nc-3:]
    z=cols[:,:nc-3]
    z0=cols[ids,np.arange(nc)]
    dscale=float(np.median(z0))
    if dscale <= 0 or (cols < -1.e-6 * dscale).mean() > .015:
        return None, 1.
    no_diag = np.ones_like(cols,dtype=bool)
    no_diag[ids,np.arange(nc)] = False
    peak=float(np.max(cols[no_diag]))
    if peak <= .05*dscale or peak > 1.15*dscale:
        return None, 1.
    if np.max(np.abs(z0-dscale))>.4*dscale:
        return None, 1.
    scales=np.unique(np.array([dscale, max(peak,dscale*.999), .5*(dscale+peak),
                               peak*1.00001,peak*1.002,peak*1.01,
                               peak*1.03,dscale*1.002,dscale*.995]).clip(peak*.999))
    poss=[]
    truth=cols[:,nc-3:].copy()
    keep=np.ones_like(truth,dtype=bool)
    keep[test,np.arange(3)]=False
    norm=max(float(np.vdot(truth[keep],truth[keep])),1.e-300)
    ls=links()
    for link in ls:
        for c in scales:
            ds=to_dist(z,c,link)
            x0e=fit_coords(ds,train)
            if x0e is None:
                continue
            xy, ev=x0e
            for dd in range(1, min(5, train.size)):
                if ev[dd-1] < 1.e-10 * ev[0]:
                    break
                zz=xy[:,:dd]
                pr=from_dist(distance(zz,zz[test]),c,link)
                e=float(np.sum((pr[keep]-truth[keep])**2))/norm
                poss.append((e,c,dd,link))
    if not poss:
        return None, 1.
    poss.sort(key=lambda x:x[0])
    if poss[0][0]>.08:
        return None, 1.
    err_best=float('inf')
    best=None
    scale_y=max(float(np.vdot(y,y)),1.e-300)
    for _, c, dd, link in poss[:9]:
        fe=fit_coords(to_dist(cols,c,link),ids)
        if fe is None:
            continue
        xfull,e=fe
        coord=xfull[:,:dd]
        if e[dd-1]<e[0]*1.e-12:
            continue
        a=from_dist(distance(coord,coord),c,link)
        diagonal=float(np.median(z0-c))
        ii=np.arange(n)
        a[ii,ii]+=diagonal
        diff=y-a@x
        res=float(np.vdot(diff,diff))/scale_y
        if res<err_best:
            best,err_best=a,res
    return best,err_best
