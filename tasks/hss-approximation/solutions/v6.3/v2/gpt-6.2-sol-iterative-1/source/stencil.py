"""Periodic offset splines, estimated by least squares on forward sketches."""

from __future__ import annotations

import numpy as np


def smooth_neighbors(x, y, n):
    """Check whether estimates of a few near diagonals agree locally."""
    blocks = min(24,n//8)
    ind = np.arange(n)
    val = []
    for shift in (1,-1,2,-2,3,-3):
        c = np.einsum('ij,ij->i', y, x[(ind+shift)%n])
        groups = ind*blocks//n
        count = np.bincount(groups,minlength=blocks)
        sums = np.bincount(groups,weights=c,minlength=blocks)
        val.append(float(np.sum(sums**2/count))/max(float(c@c),1.e-200))
    return float(np.median(val))


def offset_frame(n, radius):
    di = np.arange(1, radius+1).tolist()
    j = radius
    while j < n//2:
        j = min(n//2, j + max(2, min(max(3,n//150), (j-radius)//10+2)))
        di.append(j)
    offsets = np.unique(np.r_[0, di, n-np.array(di), n]).astype(int)
    nd = len(offsets)-1
    frame = np.zeros((n,nd))
    for i in range(nd):
        a,b=offsets[i:i+2]
        f=np.arange(b-a)/max(1,b-a)
        frame[a:b,i] = 1.-f
        frame[a:b,(i+1)%nd] = f
    # The diagonal is fitted separately, without any smoothness restriction.
    frame[0] = 0.
    frame=frame[:,1:]
    frame /= np.sqrt(np.sum(frame*frame,axis=0))
    return frame


def stencil_candidate(x, y, n, k, knots, radius, iterations=30):
    """Fit a row-varying cyclic stencil, eliminating unrestricted diagonals."""
    basis = offset_frame(n, radius)
    nd, s = basis.shape[1], x.shape[1]
    xf = np.fft.rfft(x,axis=0)
    bf = np.conj(np.fft.rfft(basis,axis=0))
    design = np.empty((n,nd,s))
    for i in range(0,nd,20):
        f=np.fft.irfft(bf[:,i:i+20,None]*xf[:,None,:],n=n,axis=0)
        design[:,i:i+20]=f
    inv=np.reciprocal(np.maximum(np.einsum('ij,ij->i',x,x),1.e-200))
    # Uneliminated coefficients are needed only when estimating the final diagonal.
    cross = (design @ x[:,:,None])[...,0]*inv[:,None]
    design -= cross[:,:,None]*x[:,None,:]
    d0 = np.einsum('ij,ij->i',x,y)*inv
    objective = y-d0[:,None]*x

    r = np.arange(n)*knots/n
    ia=np.floor(r).astype(int)
    ib=(ia+1)%knots
    wb=r-ia
    wa=1.-wb
    scales=np.sqrt(np.bincount(ia,wa**2,minlength=knots)+np.bincount(ib,wb**2,minlength=knots))
    wa,wb=wa/scales[ia],wb/scales[ib]

    def interp(c):
        return wa[:,None]*c[ia]+wb[:,None]*c[ib]

    def adj(a):
        z=(design @ a[:,:,None])[...,0]
        out=np.zeros((knots,nd))
        np.add.at(out,ia,wa[:,None]*z)
        np.add.at(out,ib,wb[:,None]*z)
        return out

    def pr(c):
        return (interp(c)[:,None,:]@design)[:,0,:]

    res=adj(objective)
    p=res.copy()
    coef=np.zeros_like(p)
    delta=float(np.vdot(res,res))
    threshold=delta*1.e-14
    for _ in range(iterations):
        if delta<=max(threshold,1.e-200):
            break
        lhs=adj(pr(p))+.002*s*p
        aa=delta/max(1.e-200,float(np.vdot(p,lhs)))
        coef+=aa*p
        res-=aa*lhs
        dd=float(np.vdot(res,res))
        p=res+(dd/delta)*p
        delta=dd
    e=objective-pr(coef)
    ratio=float(np.vdot(e,e))/max(1.e-200,float(np.vdot(objective,objective)))
    coeff=interp(coef)
    dd=coeff@basis.T
    ii=np.arange(n)
    dense=dd[ii[:,None], (ii[None,:]-ii[:,None])%n]
    dense[ii,ii]=d0 - np.einsum('ij,ij->i',cross,coeff)
    return dense,ratio
