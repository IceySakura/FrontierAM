"""Exact-current support projection with a small high-precision active tier."""
from __future__ import annotations

import math
import struct

import numpy as np

from level import ball, _qp


_HEAD = struct.Struct("<ddHHHH")
_CAP = 10
_BETA = 1.
_CLIP = 1.7
_PRIORITY = .07
_LOW = 0
_MEM = 0
_BAND = False


def _pack(f0,fb,last,ctr,best,dlt,A,c,W,age):
    return b"".join((_HEAD.pack(f0,fb,last,ctr,len(A),0),best.tobytes(),dlt.tobytes(),
                     A.tobytes(),c.tobytes(),W.tobytes(),age.tobytes()))


def init_at(d,M_bytes,x):
    if M_bytes < 12*d+_HEAD.size:
        return x,b""
    return x,_pack(0.,float("inf"),0,0,x,np.zeros(d,"<f4"),
                  np.empty((0,d),"<f8"),np.empty(0,"<f8"),np.empty(0,"<f4"),np.empty(0,"<i2"))


def init_state(d,T,M_bytes):
    return init_at(d,M_bytes,np.zeros(d))


def _prune(A, c, W, age, i, cap, gns, t):
    if len(A) <= cap:
        return A,c,W,age
    rec = (1+t-age.astype(np.int32))
    score = W+_PRIORITY/rec
    if _LOW:
        score += _LOW*gns
    score[i] = float("inf")
    keep = np.arange(len(A)) != int(score.argmin())
    return A[keep],c[keep],W[keep],age[keep]


def step(d,T,M_bytes,t,f,g,state):
    if not state:
        return np.zeros(d),b""
    f0, fb, last, ctr,n,_ = _HEAD.unpack_from(state)
    h = _HEAD.size
    best = np.frombuffer(state,"<f8",d,h)
    dlt = np.frombuffer(state,"<f4",d,h+8*d)
    x = ball(best+dlt)
    p = h+12*d
    A = np.frombuffer(state,"<f8",n*d,p).reshape(n,d)
    p += n*d*8
    c = np.frombuffer(state,"<f8",n,p).copy()
    p += n*8
    W = np.frombuffer(state,"<f4",n,p).copy()
    age = np.frombuffer(state,"<i2",n,p+4*n)
    if t == 1:
        f0 = f
    if f < fb:
        c += A@(x-best)
        best,fb,last=x,f,t
    if t == T:
        return best,b""
    gn = float(np.linalg.norm(g))
    if gn <= 1e-25 or fb <= max(1e-17,.9e-8*f0):
        return best,_pack(f0,fb,last,ctr,best,np.zeros(d,"<f4"),A[:0],c[:0],W[:0],age[:0])
    cap = min(_CAP, (M_bytes-h-12*d)//(8*d+14))
    u = g/gn
    if cap <= 0:
        s = -min(_CLIP,_BETA*f/gn)*u
        nxt = ball(x+s)
        dlt=(nxt-best).astype("<f4")
        return ball(best+dlt),_pack(f0,fb,last,ctr,best,dlt,A[:0],c[:0],W[:0],age[:0])
    r = f/gn + float(u@(best-x))
    overlap = A@u
    j = int(np.argmax(overlap)) if len(A) else -1
    if j>=0 and overlap[j]>1.-1e-14:
        A,age = A.copy(),age.copy()
        A[j],c[j],age[j] = u,r,t
    else:
        j = n
        A,c,W,age = (np.vstack([A,u]),np.append(c,r),np.append(W,np.float32(0)),
                     np.append(age,t).astype("<i2"))
    rhs = c+A@(x-best)
    if _BAND:
        opp = (A @ u) < -1+1e-12
        if np.any(opp):
            q = int(np.flatnonzero(opp)[0])
            if rhs[j]+rhs[q] > 1e-13:
                rhs[q] = -rhs[j]
    if _MEM and t-last>_MEM:
        rhs[np.arange(len(rhs)) != j] = np.minimum(rhs[np.arange(len(rhs)) != j], 0)
    s,w = _qp(A,rhs,2e-12)
    sn = float(np.linalg.norm(s))
    nxt = ball(x+s*min(_BETA,_CLIP/max(1e-60,sn)))
    sc = max(1e-40,float(w.max()))
    W = np.maximum(W*.90,w/sc).astype("<f4")
    A,c,W,age = _prune(A,c,W,age,j,cap,np.maximum(rhs,0),t)
    dlt = (nxt-best).astype("<f4")
    return ball(best+dlt),_pack(f0,fb,last,ctr,best,dlt,A,c,W,age)
