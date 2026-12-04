"""Streaming preconditioned projections with a compressed positive shape."""
from __future__ import annotations

import math
import struct

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from level import ball


HEAD = struct.Struct("<3dHHHH")
_BITS = 16
_KEEP = .948
_WEIGHT = 3.0
_RELAX = 1.0
_RESET = 75
_MAX = 1.6
_CAP = 54
_AGG_ADAPT = True


def _pack(f0,fb,scale,last,cur,age,x,b,A,ss):
    return b"".join((HEAD.pack(f0,fb,scale,last,cur,age,len(A)),x.tobytes(),
                     b.tobytes(),A.tobytes(),ss.tobytes()))


def init_at(d,M_bytes,x):
    if M_bytes<HEAD.size+16*d:
        return x,b""
    return x,_pack(0.,float("inf"),0.,0,0,0,x,x,np.empty((0,d),"<i2"),np.empty(0,"<f4"))


def init_state(d,T,M_bytes):
    return init_at(d,M_bytes,np.zeros(d))


def step(d,T,M_bytes,t,f,g,state):
    if not state:
        return np.zeros(d),b""
    f0,fb,scale,last,cur,age,n=HEAD.unpack_from(state)
    x,b=np.frombuffer(state,"<f8",2*d,HEAD.size).reshape(2,d)
    if t==1:
        f0=f
    if f<fb:
        b,fb,last=x,f,t
    if t==T:
        return b,b""
    gn=float(np.linalg.norm(g))
    typ = "i1" if _BITS == 8 else "<i2"
    if fb<=max(1e-16,.90e-8*f0) or gn<1e-24:
        return b,_pack(f0,fb,0.,last,t,0,b,b,np.empty((0,d),typ),np.empty(0,"<f4"))
    start=HEAD.size+16*d
    w=np.dtype(typ).itemsize*d
    Q=np.frombuffer(state,typ,n*d,start).reshape(n,d)
    ss=np.frombuffer(state,"<f4",n,start+n*w)
    A=Q.astype(np.float64)*ss[:,None]
    k=min(_CAP,(M_bytes-start)//(w+4))
    if _RESET and t-last>=_RESET and t-cur>=_RESET:
        # Transfer the newly measured halfspace to the measured incumbent.
        f=max(0.,f+float(g@(b-x)))
        x=b
        A *= .20
        cur=t
    u = g/gn
    if len(A):
        H = A@A.T
        H.flat[::len(A)+1] += 1.
        p = u - cho_solve(cho_factor(H,lower=True,check_finite=False),
                          A@u,check_finite=False)@A
    else:
        p = u
    r = max(1e-18,float(p@u))
    s = -_RELAX*(f/gn/r)*p
    ln = float(np.linalg.norm(s))
    s *= min(1.,_MAX/max(1e-30,ln))
    nxt=ball(x+s)
    W = _WEIGHT
    if _AGG_ADAPT and scale:
        W *= float(np.clip((gn/scale)**.5,.20,5.))
    A = np.vstack((math.sqrt(_KEEP)*A,math.sqrt(min(2e6,W/r))*u))
    if len(A)>k:
        if k:
            eig,U=np.linalg.eigh(A@A.T)
            keep=np.flatnonzero(eig>1e-11)[-k:]
            A=U[:,keep].T@A
            rsc=np.sqrt(np.minimum(1.,2e6/np.maximum(1e-11,eig[keep])))
            A*=rsc[:,None]
        else:
            A=A[:0]
    klim=(1<<(_BITS-1))-1
    ds=(np.maximum(np.max(np.abs(A),axis=1),1e-30)/klim).astype("<f4") if len(A) else np.empty(0,"<f4")
    Q=np.rint(A/ds[:,None]).clip(-klim,klim).astype(typ)
    return nxt,_pack(f0,fb,max(.99*scale,gn),last,cur,age,nxt,b,Q,ds)
