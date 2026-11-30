"""A radial-coordinate fallback for strongly shell-dependent smooth data."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import gammainc, gammaincinv

from common import Quadratic, basis, block_average, gaussian, log, unit


def radial_smooth(s,x,y,n,xg,g):
    d = s.d
    if d<12 or n<260 or s.remaining<4600:
        return None
    r = np.linalg.norm(x[:n],axis=1)
    f = y[:n]
    cross = float(np.mean((r-r.mean())*(f-f.mean()))/max(1.e-14,r.std()*f.std()))
    if cross>-.64:
        return None
    # Order the sphere coordinates by the tangential derivative, not its
    # large radial component. The radial coordinate is already stratified.
    zz=unit(xg)
    gg=g-np.sum(g*zz,axis=1)[:,None]*zz
    V=basis(gg)
    cv=Quadratic(x[:n],f,lam=.031)
    residual=f-cv(x[:n])
    p=gammainc(d*.5,.5*r*r)
    nc=max(8,min(18,n//52))
    bins=np.minimum(nc-1, (p*nc).astype(int))
    knot=(np.arange(nc)+.5)/nc
    val=np.bincount(bins,weights=residual,minlength=nc)/np.maximum(1,np.bincount(bins,minlength=nc))
    val=.20*np.r_[val[:1],val[:-1]]+.60*val+.20*np.r_[val[1:],val[-1:]]
    Q=PchipInterpolator(np.r_[0.,knot,1.],np.r_[val[0],val,val[-1]],extrapolate=False)
    mu=cv.center+float(Q.integrate(0.,1.))

    def run(u):
        R=np.sqrt(2*gammaincinv(.5*d,np.clip(u[:,0],1.e-15,1-1.e-15)))
        z=(R[:,None]*unit(gaussian(u[:,1:])))@V.T
        a=s.query(z)
        b=a-cv(z)-Q(u[:,0])+mu
        s.backup=float(np.mean(b))
        return b

    log("shell-dependent control",round(cross,4))
    return block_average(s,run,d+1,s.remaining,exponent=1.12)
