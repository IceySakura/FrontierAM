"""Planar accelerated projection, with an optional bounded cutting model."""
from __future__ import annotations

import math
import struct

import numpy as np

from level import _qp


HEAD = struct.Struct("<5d8H")
ROW = np.dtype([("c","<f8"),("unit","<f4"),("scale","<f4"),("w","<f4"),("time","<u2")])
_GRID = 1
_K = 3
_LEVEL = .15
_RATE = .16
_RADIUS = .05
_BITS = 16
_RESET = .55
_CAP = 128
_LOC = 0.
_MERGE = 0.
_ADAPT = 0
_PRIOR = .12
_ACT = .88
_METRIC = 0.
_METRIC_AFTER = .15
_METRIC_EVAL = .02
_SCALE_CURV = 0.
_LATE_PREC = 0.
_LATE_RIDGE = 2e-10
_LATE_BITS = 32
_TIGHT_BITS = 12
_VALID_GAPS = False


def ball(x, R=1.):
    nn = float(x@x)
    return x if nn <= R*R else x*((R*(1.-2e-15))/math.sqrt(nn))


def _plane(d):
    return np.random.default_rng(17403+1231*d).uniform(-1.,1.,size=(2,d))/math.ceil(math.sqrt(d))


def _jitter(d,t,j,q,delta):
    if delta <= 0.:
        return np.zeros(d)
    r = np.random.default_rng([10807+t, d]).uniform(size=2)
    a,b = divmod(j,q)
    w = 2.*(np.array((a,b))+r)/q-1.
    return delta*(w@_plane(d))


def _query(X,d,t,j,k,q,delta):
    tau = 2./(k+1.)
    return ball((1.-tau)*X[0]+tau*X[1]+_jitter(d,t,j,q,delta))


def _pack(floats,ints,X,Z,rows,Q):
    return b"".join((HEAD.pack(*floats,*ints,len(rows)), X[2].tobytes(),
                     (X[:2]-X[2]).astype("<f4").tobytes(), Z.tobytes() if ints[1] else b"",
                     rows.tobytes(),Q.tobytes()))


def _pivots(state,d,delta):
    b = np.frombuffer(state,"<f8",d,HEAD.size)
    xy = np.frombuffer(state,"<f4",2*d,HEAD.size+8*d).reshape(2,d)
    R = 1.-2*delta
    return np.array((ball(b+xy[0],R),ball(b+xy[1],R),b))


def _dtype(bits):
    return {8: "i1", 12: "u1", 16: "<i2", 20: "u1", 32: "<f4"}[bits]


def _width(d,bits):
    return (bits//4)*((d+1)//2) if bits in (12,20) else d


def _expand(Q, scales, d, bits):
    if bits==12:
        w = Q.astype(np.uint16)
        data = np.empty((len(Q),2*((d+1)//2)),dtype=np.int16)
        data[:,::2] = (w[:,::3] | ((w[:,1::3]&15)<<8)).astype(np.int16)-2047
        data[:,1::2] = ((w[:,1::3]>>4) | (w[:,2::3]<<4)).astype(np.int16)-2047
        return data[:,:d].astype(np.float64)*scales[:,None]
    if bits==20:
        w = Q.astype(np.int32)
        data = np.empty((len(Q),2*((d+1)//2)),dtype=np.int32)
        data[:,::2] = (w[:,::5] | (w[:,1::5]<<8) | ((w[:,2::5]&15)<<16))-524287
        data[:,1::2] = ((w[:,2::5]>>4) | (w[:,3::5]<<4) | (w[:,4::5]<<12))-524287
        return data[:,:d].astype(np.float64)*scales[:,None]
    return Q.astype(np.float64)*scales[:,None]


def _compress(A,bits):
    if bits==32:
        return A.astype("<f4"),np.ones(len(A),"<f4")
    scale = np.maximum(np.max(np.abs(A),axis=1),1e-30)/((1<<(bits-1))-1)
    if bits==12:
        data = np.rint(A/scale[:,None]).astype(np.int16)+2047
        if A.shape[1]&1:
            data = np.pad(data,((0,0),(0,1)),constant_values=2047)
        a,b = data[:,::2],data[:,1::2]
        out = np.empty((len(A),3*data.shape[1]//2),dtype="u1")
        out[:,::3] = a&255
        out[:,1::3] = (a>>8) | ((b&15)<<4)
        out[:,2::3] = b>>4
        return out,scale.astype("<f4")
    if bits==20:
        data = np.rint(A/scale[:,None]).astype(np.int32)+524287
        if A.shape[1]&1:
            data = np.pad(data,((0,0),(0,1)),constant_values=524287)
        a,b = data[:,::2],data[:,1::2]
        out = np.empty((len(A),5*data.shape[1]//2),dtype="u1")
        out[:,::5] = a&255
        out[:,1::5] = (a>>8)&255
        out[:,2::5] = (a>>16) | ((b&15)<<4)
        out[:,3::5] = (b>>4)&255
        out[:,4::5] = b>>12
        return out,scale.astype("<f4")
    return np.rint(A/scale[:,None]).astype(_dtype(bits)),scale.astype("<f4")


def _metric_projection(A, rhs, f0, fb, bits, late_ridge):
    if not _METRIC or len(A)<4 or fb>=_METRIC_AFTER*f0:
        return _qp(A,rhs,late_ridge if bits>=20 else 2.e-9)
    eigen, v = np.linalg.eigh(A @ A.T)
    ii = eigen > _METRIC_EVAL*max(float(eigen[-1]),1e-20)
    U = v[:,ii]
    Q = U.T@A/np.sqrt(eigen[ii])[:,None]
    eta = math.sqrt(_METRIC)
    Z = A-(1.-eta)*(U@(U.T@A))
    dd,w = _qp(Z,rhs,max(2.e-13,2.e-9*_METRIC))
    return dd-(1.-eta)*((Q@dd)@Q),w


def init_at(d,M_bytes,x):
    if M_bytes < HEAD.size + 20*d:
        return x,b""
    X = np.array((x,x,x))
    return x,_pack((0.,float("inf"),float("inf"),0.,1.),(1,0,0,0,0,0,_GRID),
                  X,np.zeros(d,"<f4"),np.empty(0,ROW),np.empty(0,np.int8))


def init_state(d,T,M_bytes):
    return init_at(d,M_bytes,np.zeros(d))


def step(d,T,M_bytes,t,f,g,state,*,quadratic=False):
    if not state:
        return np.zeros(d),b""
    f0,fb,fa,delta,L,k,j,last,stale,_,bits_saved,q,n = HEAD.unpack_from(state)
    epoch_limit = 8 if quadratic else _K
    late_switch = .00015 if quadratic else _LATE_PREC
    late_bits = 20 if quadratic else _LATE_BITS
    late_ridge = 2e-11 if quadratic else _LATE_RIDGE
    adapt = 25 if quadratic else _ADAPT
    old = bits_saved or (_TIGHT_BITS if _TIGHT_BITS and M_bytes<=64*d else _BITS)
    typ = _dtype(old)
    X = _pivots(state,d,delta)
    Xs = X[2]
    xq = _query(X,d,t,j,k,q,delta)
    if t == 1:
        f0 = f
    if f < fb:
        prev = Xs.copy()
        fb,last,X[2] = f,t,xq
    else:
        prev = Xs
    if t == T:
        return X[2],b""
    if fb <= max(1e-17,.9e-8*f0):
        X[0]=X[1]=X[2]
        return X[2],_pack((f0,fb,fb,0.,1.),(1,0,last,0,0,0,q),
                         X,np.zeros(d,"<f4"),np.empty(0,ROW),np.empty(0,np.int8))
    start = HEAD.size+16*d
    Z = np.frombuffer(state,"<f4",d,start).astype(np.float64) if j else np.zeros(d)
    off = start+(4*d if j else 0)
    R = 1.-2*delta
    rows = np.frombuffer(state,ROW,n,off).copy()
    old_width = _width(d,old)
    Q = np.frombuffer(state,typ,n*old_width,off+n*ROW.itemsize).reshape(n,old_width)
    A = _expand(Q,rows["scale"],d,old)
    bits = max(old,late_bits) if late_switch and fb<late_switch*f0 else old
    if bits!=old:
        if n:
            Q,rows["scale"] = _compress(A,bits)
        else:
            Q = np.empty((0,_width(d,bits)),dtype=_dtype(bits))
    typ = _dtype(bits)
    slot = ROW.itemsize+_width(d,bits)*np.dtype(typ).itemsize
    cap = min(_CAP,(M_bytes-start)//slot)
    if len(A):
        rows["c"] += A@(X[2]-prev)
        rows["c"] -= np.maximum(rows["c"] + A@(xq-X[2])- f * rows["unit"],0.)
    gn = float(np.linalg.norm(g))
    r = max(1.e-40,gn)
    u = g/r
    uq,us = _compress(u[None,:],bits)
    scale,Qup = us[0],uq[0]
    proper = None
    ins = n
    if cap > 0 and gn > 1e-18:
        reps = np.flatnonzero(np.all(Q==Qup,axis=1))
        if not len(reps) and n and _MERGE:
            ii = int(np.argmax(A@u))
            if np.linalg.norm(A[ii]-u) < _MERGE:
                reps = np.array([ii])
        s = f/r+float(u@(X[2]-xq))
        if _VALID_GAPS:
            astored = _expand(uq,us,d,bits)[0]
            proper = f/r + float(astored@(X[2]-xq)) - 2.*float(np.linalg.norm(astored-u))
        if len(reps):
            ins = int(reps[0])
            Q = Q.copy()
            A[ins],Q[ins],rows[ins] = u,Qup,(s,1./r,scale,rows["w"][ins],t)
        else:
            rows = np.concatenate((rows,np.array([(s,1./r,scale,0.,t)],dtype=ROW)))
            Q,A = np.vstack((Q,Qup)),np.vstack((A,u))
    Z += g
    j += 1
    w = None
    if t == 1 or j >= q*q:
        reset = (t == 1 or fb < _RESET*fa or k >= epoch_limit or t-last >= 40 and
                 (t-last)%17 == 0)
        if reset:
            fa = fb
            L = max(1e-12,_RATE * max(gn,1e-7)**2 / max(fa,1e-17))
            delta = min(.04,_RADIUS*fa/max(gn,1e-7))
            R = 1.-2*delta
        alpha = k/(4*L)
        cc = ball(X[1]-alpha/(1 if t==1 else q*q)*Z,R)
        if len(A):
            v = cc-X[2]
            b = rows["c"] + A@v - _LEVEL * fa * rows["unit"]
            dq,w = _metric_projection(A,b,f0,fb,bits,late_ridge)
            dd = float(np.linalg.norm(dq))
            if _LOC and dd>_LOC*fb:
                dq *= (_LOC*fb)/dd
            if _SCALE_CURV:
                cutoff = max(1e-11, _SCALE_CURV*math.sqrt(max(fb,0.)))
                if dd>cutoff:
                    dq *= cutoff/dd
            Y = ball(cc+dq,R)
        else:
            Y = cc
        tau = 2./(k+1.)
        X[0] = ball((1.-tau)*X[0]+tau*Y,R)
        X[1] = Y
        if reset:
            # A failed epoch restarts from a measured incumbent. A serious
            # improvement already anchors the new level through its cuts.
            if t-last >= max(8,2*epoch_limit*q*q) or t == 1:
                X[0] = X[1] = Y
            k = 1
        else:
            k += 1
        j = 0
        Z.fill(0.)
        if adapt and _GRID == 1:
            q = 2 if q == 1 and t-last >= adapt and (t-last)%7<=2 else 1
    if w is not None:
        rows["w"] = np.maximum(_ACT*rows["w"],w/max(1e-40,float(w.max())))
    if proper is not None:
        rows["c"][ins] = proper
    if j:
        cap = min(cap,(M_bytes-start-4*d)//slot)
    if len(rows)>cap:
        imp = rows["w"]+_PRIOR/(1+t-rows["time"].astype(np.int32))
        if ins < len(rows):
            imp[ins] = 2.
        keep = np.argsort(imp)[-cap:] if cap > 0 else np.empty(0,dtype=int)
        keep.sort()
        rows,Q=rows[keep],Q[keep]
    result = _pack((f0,fb,fa,delta,L),(k,j,last,0,0,bits,q),X,Z.astype("<f4"),rows,Q)
    return _query(_pivots(result,d,delta),d,t+1,j,k,q,delta),result
