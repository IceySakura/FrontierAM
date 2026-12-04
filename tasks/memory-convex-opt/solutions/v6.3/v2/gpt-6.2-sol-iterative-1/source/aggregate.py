"""Level projection using an explicit, recursively aggregated affine model."""
from __future__ import annotations

import math
import struct

import numpy as np

from level import _qp, ball


HEAD = struct.Struct("<5dHHHH")
ROW = np.dtype([("c","<f8"),("inv","<f4"),("s","<f4"),("w","<f4"),("t","<u2")])
_BITS = 16
_LEVEL = .02
_RHO = .70
_RESET = 60
_RANGE = .95
_REG = 2e-11
_CAP = 128


def _pack(vals,ints,x,c,b,a,A,S):
    dv = (x-c).astype("<f4")
    db = (b-c).astype("<f4")
    return ball(c+dv), b"".join((HEAD.pack(*vals,*ints,len(A)),c.tobytes(),dv.tobytes(),
                                db.tobytes(),a.astype("<f4").tobytes(),A.tobytes(),S.tobytes()))


def init_at(d,M_bytes,x):
    if HEAD.size+20*d>M_bytes:
        return x,b""
    return _pack((0.,float("inf"),float("inf"),0.,0.),(0,0,0),x,x,x,
                 np.zeros(d,"<f4"),np.empty(0,ROW),np.empty(0,"<i2"))


def init_state(d,T,M_bytes):
    return init_at(d,M_bytes,np.zeros(d))


def _project(c,A,b,reg):
    s,w = _qp(A,b,reg)
    y = c+s
    n2 = float(y@y)
    if n2 < 1.00000001:
        return ball(y),w
    for _ in range(3):
        u = y/math.sqrt(n2)
        Aa,bb = np.vstack((A,u)),np.append(b,float(u@c)-1.)
        s, ww = _qp(Aa,bb,reg)
        y = c+s
        n2 = float(y@y)
        if n2 < 1.00000001:
            return ball(y),ww[:len(A)]
    return ball(y),ww[:len(A)]


def step(d,T,M_bytes,t,f,g,state):
    if not state:
        return np.zeros(d),b""
    f0,fc,fb,ac,ai,clock,stag,inuse,n = HEAD.unpack_from(state)
    h = HEAD.size
    c = np.frombuffer(state,"<f8",d,h)
    dx,db,ag = np.frombuffer(state,"<f4",3*d,h+8*d).reshape(3,d)
    x,best = ball(c+dx),ball(c+db)
    if t==1:
        f0 = f
    if f < fb:
        best,fb,stag = x,f,0
    else:
        stag += 1
    if t==T:
        return best,b""
    gn = float(np.linalg.norm(g))
    typ = "i1" if _BITS==8 else "<i2"
    off = h+20*d
    if gn<=1e-24 or fb<=max(1e-17,.9e-8*f0):
        return _pack((f0,fb,fb,0.,0.),(0,0,0),best,best,best,ag,np.empty(0,ROW),
                     np.empty((0,d),typ))
    curr = np.frombuffer(state,ROW,n,off).copy()
    S = np.frombuffer(state,typ,n*d,off+n*ROW.itemsize).reshape(n,d)
    A = S.astype(np.float64)*curr["s"][:,None]
    dx = x-c
    if n:
        curr["c"] -= np.maximum(0.,curr["c"]+A@dx-f*curr["inv"])
    if inuse:
        ac -= max(0.,ac+float(ag@dx)-f*ai)
    clock += 1
    if t==1 or fb<_RHO*fc or clock>_RESET:
        curr["c"] += A@(best-c)
        ac += float(ag@(best-c)) if inuse else 0.
        if stag>=_RESET*2 and clock>_RESET:
            inuse,ac,ai = 0,0.,0.
        c,fc,clock = best,fb,0
    cen = c
    u = g/gn
    qmax = 127 if _BITS==8 else 32767
    sc = np.float32(np.max(np.abs(u))/qmax)
    quant = np.rint(u/sc).clip(-qmax,qmax).astype(typ)
    rr = f/gn+float(u@(c-x))
    repeat = np.flatnonzero(np.all(S==quant,axis=1))
    if len(repeat):
        a = int(repeat[0])
        S=S.copy()
        S[a],A[a],curr[a] = quant,u,(rr,1./gn,sc,curr["w"][a],t)
    else:
        a=len(S)
        A,S=np.vstack((A,u)),np.vstack((S,quant))
        curr=np.concatenate((curr,np.array([(rr,1./gn,sc,0.,t)],dtype=ROW)))
    lev = _LEVEL*fc
    r = curr["c"]-lev*curr["inv"]+A@(cen-c)
    if inuse:
        B, hbb = np.vstack((A,ag)),np.append(r,ac-lev*ai+float(ag@(cen-c)))
    else:
        B, hbb = A,r
    out,w = _project(cen,B,hbb,_REG)
    ss=out-x
    if float(ss@ss)<max(2.e-30,(f/gn)**2*2e-9):
        out=ball(x-max(0.,f-lev)*u/gn)
    act=w[:len(A)]
    curr["w"]=np.maximum(_RANGE*curr["w"],act/max(1e-40,float(act.max())))
    cap=max(0,min(_CAP,(M_bytes-off)//(ROW.itemsize+d*np.dtype(typ).itemsize)))
    if len(A)>cap:
        anew=w@B
        anrm=float(np.linalg.norm(anew))
        if anrm>1e-25:
            ac=(float(act@curr["c"])+(w[-1]*ac if inuse else 0.))/anrm
            ai=(float(act@curr["inv"])+(w[-1]*ai if inuse else 0.))/anrm
            ag=anew/anrm
            inuse=1
        pr=curr["w"]+.09/(1+t-curr["t"].astype(np.int32))
        pr[a]=2.
        keep=np.argsort(pr)[-cap:] if cap else np.empty(0,dtype=int)
        S,curr=S[keep],curr[keep]
    return _pack((f0,fc,fb,ac,ai),(clock,stag,inuse),out,c,best,ag,curr,S)
