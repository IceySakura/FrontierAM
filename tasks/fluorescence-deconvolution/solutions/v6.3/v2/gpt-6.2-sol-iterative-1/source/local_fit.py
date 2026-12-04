"""Low-dimensional adjustments of position, linewidth and contrast."""
import time

import numpy as np
from scipy import ndimage

from features import poisson_features


def interpolate(n,m):
    x=np.linspace(0.,m-1,n,dtype=np.float32)
    return np.maximum(0.,1.-np.abs(x[:,None]-np.arange(m,dtype=np.float32))).astype(np.float32)


class Basis:
    def __init__(self,x,levels=5):
        n=x.shape[0]
        Q=self.Q=interpolate(n,levels)
        self.Q2=Q*Q
        self.N=levels
        smooth=ndimage.gaussian_filter(x,.88)
        z0=ndimage.gaussian_filter(x,.58)
        gg=np.gradient(z0)
        floor=ndimage.minimum_filter(ndimage.gaussian_filter(x,2.3),size=5)
        sig=np.maximum(x-floor,0)
        self.F=np.stack((sig,x-smooth,*gg)).astype(np.float32)
        A=np.zeros((len(self.F),levels,levels,levels),dtype=np.float32)
        self.up_order=np.einsum_path('ia,jb,kc,fabc->fijk',Q,Q,Q,A,optimize='optimal')[0]
        self.dn_order=np.einsum_path('ia,jb,kc,fijk->fabc',Q,Q,Q,self.F,optimize='optimal')[0]
        self.penalty=np.array([31.,11.0,7.5,7.5,7.5],dtype=np.float32)[:,None,None,None]

    def up(self,c):
        q=self.Q
        return np.sum(self.F*np.einsum('ia,jb,kc,fabc->fijk',q,q,q,c,optimize=self.up_order),axis=0)

    def adj(self,y):
        q=self.Q
        return np.einsum('ia,jb,kc,fijk->fabc',q,q,q,self.F*y[None],optimize=self.dn_order)

    def diag(self,field,attenuation):
        q=self.Q2
        z=np.einsum('ia,jb,kc,fijk->fabc',q,q,q,self.F**2*field[None],optimize=self.dn_order)
        return z*attenuation[:,None,None,None]


def adjust(x,y,aux,strength=.60,prior=1.,levels=5,niter=11,stop=1e30,return_delta=False):
    if time.monotonic()+.125>stop:
        return x if not return_delta else (x,np.zeros_like(x),None)
    op,inv,g,s,pilot,b,v,base,sharp,mid,lam,q=aux
    pred=np.maximum(op(x),0)
    p,pv=poisson_features(y,pred,g,s)
    vr=np.median(pv)
    w=1./np.maximum(pv,vr*.51)
    slope=.79*p+.21*b-pred
    model=Basis(x,levels)
    penalty=prior*model.penalty
    atten=np.array([np.sum(op(f)**2)/max(np.sum(f*f),1e-10) for f in model.F],dtype=np.float32)
    dd=1/(.7*model.diag(op(w,True),atten)+penalty)

    def system(p):
        return model.adj(op(w*op(model.up(p)),True))+penalty*p

    target=model.adj(op(w*slope,True))
    r=target.copy()
    b=r*dd
    init=np.zeros_like(r)
    rz=np.sum(r*b)
    for i in range(niter):
        if time.monotonic()+.024>stop:
            break
        Ap=system(b)
        alpha=rz/max(1e-16,float(np.sum(b*Ap)))
        init += alpha*b
        r -= alpha*Ap
        z=r*dd
        d=np.sum(r*z)
        b = z + (d/max(1e-16,float(rz)))*b
        rz=d
    init[0]=np.clip(init[0],-.28,.42)
    init[1]=np.clip(init[1],-.29,.45)
    init[2:]=np.clip(init[2:],-.64,.64)
    if not np.isscalar(strength):
        a,b,d=strength
        init *= np.array([a,b,d,d,d],dtype=np.float32)[:,None,None,None]
        strength=1.
    change=model.up(init)
    out=np.maximum(x+strength*change,0.)
    return (out,change,init) if return_delta else out
