"""Direct cubature of dominant low-order coordinate interactions."""

import itertools
import math
import numpy as np

from design import gauss
from profile import profile_fit


class AxisControl:
    def __init__(self,axis,prof):
        self.axis=axis
        self.prof=prof
        self.mean=prof.value

    def control(self,x):
        return self.prof(x[...,self.axis])


def vandermonde(x,n):
    x=2*x-1
    A=np.empty((n,len(x)))
    A[0]=1.
    if n>1:
        A[1]=x
    for i in range(1,n-1):
        A[i+1]=((2*i+1)*x*A[i]-i*A[i-1])/(i+1)
    return A.T*np.sqrt(2*np.arange(n)+1)


class PairControl:
    def __init__(self, ij, g1, g2, Z):
        self.a,self.b=ij
        A=vandermonde(g1[0],len(g1[0]))
        B=vandermonde(g2[0],len(g2[0]))
        self.co=(A*g1[1][:,None]).T@Z@(B*g2[1][:,None])
        self.mean=float(self.co[0,0])

    def control(self,x):
        shape=x.shape[:-1]
        x=x.reshape(-1,x.shape[-1])
        A=vandermonde(x[:,self.a],self.co.shape[0])
        B=vandermonde(x[:,self.b],self.co.shape[1])
        return ((A@self.co)*B).sum(axis=1).reshape(shape)


def anchored_controls(q, g, h, planes, limit, scale):
    if limit<160 or len(h)<3:
        return []
    d=q.d
    imp=np.sqrt(np.mean(g*g,axis=0))
    imax=max(imp.max(),1e-20)
    norms=np.linalg.norm(h,axis=(1,2))
    cap=np.maximum(1.,norms/max(3*np.median(norms),1e-20))
    hh=h/cap[:,None,None]
    H=np.mean(hh*hh,axis=0)**.5
    diag=H.diagonal()
    peaks=np.argsort(-imp)
    use=np.flatnonzero(imp>.22*imax)
    if len(use)>max(4,(d+1)//2) and d>3:
        return []
    if len(use)==d and np.min(imp)>imax*.78:
        return []
    potential=[]
    for i,j in itertools.combinations(use,2):
        score=H[i,j]
        if score > max(1.2*scale,.085*np.max(H),.12*min(diag[i],diag[j])):
            potential.append((score,i,j))
    potential.sort(reverse=True)
    if len(potential)>3 and potential[3][0]>.62*potential[0][0]:
        return []
    main_axes=list(peaks[:min(len(use),4)])
    if not main_axes:
        return []
    fixed=[p for p in planes if p.jump and p.variation<.07]
    def value(x):
        y=q(x)
        for p in fixed:
            y=y-p.control(x)
        return y
    # An interior anchor away from all verified interfaces keeps the control
    # small where the rest of the coordinates vary.
    trial=.25+.5*q.sobol(10)
    if planes:
        score=np.ones(len(trial))
        for p in planes:
            score*=.1+np.minimum(1.,abs(p.cut(trial))/(np.linalg.norm(p.normal)*.14))
        c=trial[np.argmax(score)]
    else:
        c=trial[0]
    used=q.used
    center=value(c[None])[0]
    first={}
    out=[]
    maxaxis=int(limit*(.58 if potential else .96))
    for i in main_axes:
        quota=(maxaxis//len(main_axes))*np.clip((imp[i]/imax)**.2,.75,1.12)
        quota=int(min(quota,maxaxis-(q.used-used)))
        if quota<16:
            break
        cuts=[0.,1.]
        for p in planes:
            if p.normal[i] and not any(p is z for z in fixed):
                u=c[i]-p.cut(c)/p.normal[i]
                if .0001<u<.9999:
                    cuts.append(u)
        def f(t):
            z=np.broadcast_to(c,(len(t),d)).copy()
            z[:,i]=t
            return value(z)-center
        pr=profile_fit(q,f,cuts,quota,tol=1e-9*max(imp[i],scale))
        if pr is not None:
            first[i]=pr
            out.append(AxisControl(i,pr))
    pps=[(s,i,j) for s,i,j in potential[:3] if i in first and j in first and s>=potential[0][0]*.28]
    remaining=limit-(q.used-used)
    scales=np.array([s**.50 for s,_,_ in pps])
    sizes=(remaining-.5*len(pps))*scales/max(1e-20,scales.sum())
    for (s,i,j),size in zip(pps,sizes):
        size=min(q.left,limit-(q.used-used),int(size))
        if size<45:
            continue
        a0=np.clip((diag[i]+imp[i])/(diag[j]+imp[j]+1e-25),.25,4.)**.42
        n1=max(5,min(19,math.isqrt(int(size*a0))))
        n2=max(5,min(19,size//n1))
        if n1*n2>size:
            continue
        r1,r2=gauss(n1),gauss(n2)
        cells=np.broadcast_to(c,(n1,n2,d)).copy()
        cells[...,i]=r1[0][:,None]
        cells[...,j]=r2[0][None,:]
        vals=value(cells)-center-first[i](cells[...,i])-first[j](cells[...,j])
        out.append(PairControl((i,j),r1,r2,vals))
    return out
