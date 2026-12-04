"""Probe and eliminate linear oracle equations in a packed orthogonal chart."""
from __future__ import annotations

import math
import struct

import numpy as np

from eliminate import _decode, _encode, _prefix
from level import ball


HEAD = struct.Struct("<dddHHHH")
_WIDTH = 6.
_FREQ = 3
_FREE = 1
_MAX_ANGLE = .015
_NEG = .7
_KEEP = False


def _pack(vals,ints,best,y,sc,buf):
    return b"".join((HEAD.pack(*vals,*ints,len(sc)),best.tobytes(),y.tobytes(),sc.tobytes(),buf))


def init_at(d,M_bytes,x):
    if M_bytes < HEAD.size+16*d:
        return x,b""
    return x,_pack((0.,float("inf"),0.),(0,0,0),x,x,np.empty(0,"<f4"),b"")


def init_state(d,T,M_bytes):
    return init_at(d,M_bytes,np.zeros(d))


def _inverse(H,dd,t):
    for i in range(len(H)-1,-1,-1):
        row = H[i,i:]
        w = t[i:]
        w -= dd[i]*float(w@row)*row
    return t


def _q(y,d,t,r,H,dd):
    if r<=0:
        return y
    rng = np.random.default_rng([13567,t,d])
    v = rng.standard_normal(d)
    if _FREE:
        v[:len(H)] = 0.
        v = _inverse(H,dd,v)
    v *= r/max(1e-24,float(np.linalg.norm(v)))
    return ball(y+v)


def step(d,T,M_bytes,t,f,g,state):
    if not state:
        return np.zeros(d),b""
    f0,fb,rr,last,age,epoch,k = HEAD.unpack_from(state)
    start = HEAD.size
    b,y = np.frombuffer(state,"<f8",2*d,start).reshape(2,d)
    sc = np.frombuffer(state,"<f4",k,start+16*d)
    buf = state[start+16*d+4*k:]
    bits,off,cap = _prefix(d,M_bytes-4*d)
    H = _decode(buf,sc,d,off,bits)
    dd = 2./np.einsum("ij,ij->i",H,H)
    x = _q(y,d,t,rr,H,dd)
    if t==1:
        f0=f
    if f < fb:
        b,fb,last = x,f,t
    if t==T:
        return b,b""
    if fb <= max(.9e-8*f0,1e-17):
        return b,_pack((f0,fb,0.),(last,0,0),b,b,sc[:0],b"")
    gn = float(np.linalg.norm(g))
    if gn < 1e-26:
        return b,_pack((f0,fb,0.),(last,0,0),b,b,sc[:0],b"")
    decay = float(np.sqrt(max(fb/max(f0,1e-30),1e-16)))
    f_cut = f + float(g@(y-x))
    if rr==0 and f>5.*max(fb,1e-30) and age>max(10,d//5):
        f_cut += float(g@(b-y))
        y = b
        age = d
    if k >= cap or age >= max(12,2*d//3):
        keep = (k//3 if _KEEP and epoch%4!=0 else 0)
        buf,sc,H,dd = buf[:int(off[keep])],sc[:keep],H[:keep],dd[:keep]
        k,age,epoch = keep,0,epoch+1
    p = g.copy()
    for j in range(k):
        h = H[j,j:]
        w = p[j:]
        w -= dd[j]*float(h@w)*h
    un = float(np.linalg.norm(p[k:]))
    angle = _MAX_ANGLE if bits>=8 else .045
    rec = f_cut if (rr==0 or f_cut>=0) else _NEG*f_cut
    possible = (k<cap and un>angle*gn and abs(rec)/un<.85 and abs(rec)>1e-25)
    if possible:
        hnew = p[k:] / (p[k] + math.copysign(un,p[k]))
        code,scale = _encode(hnew,bits)
        p[:k] = 0.
        p[k:] *= -rec/(un*un)
        yp = ball(y+_inverse(H,dd,p))
        sc = np.append(sc,scale).astype("<f4")
        buf = buf+code
        H = _decode(buf,sc,d,off,bits)
        dd = 2./np.einsum("ij,ij->i",H,H)
        age=0
    elif rr==0 and f_cut>0:
        yp = ball(y - min(.6,f_cut/gn)*g/gn)
        age+=1
    else:
        yp=y
        age+=1
    if _FREQ and t % _FREQ != 0 and rr==0 and len(sc)<d and t-last<2*d:
        radius = min(.22, max(.018*decay,_WIDTH*max(fb,.02*f)/gn))
    else:
        radius = 0.
    q = _q(yp,d,t+1,radius,H,dd)
    return q,_pack((f0,fb,radius),(last,age,epoch),b,yp,sc,buf)
