"""Verified local model of an elliptical norm plus an orthogonal envelope."""
from __future__ import annotations

import math
import struct

import numpy as np

import eliminate
import level


_TIMES = np.array([-.27, -.135, .135, .27, .40])
_INNER_RADIUS = .90
_FIT = struct.Struct("<6d")
_CAL = struct.Struct("<3dHH")
_PAIR = struct.Struct("<2d")
_BASE = struct.Struct("<2d")
_CG = struct.Struct("<5dH")


def begin(d, f0, g0, diff):
    a = float(np.linalg.norm(diff))
    if a < 1e-14:
        return None
    v = diff / a
    V = np.zeros((4,d))
    V[0], V[1] = v, g0
    return _TIMES[0]*v, b"f" + _FIT.pack(f0, 0., 0., 0., 0., 0.) + V.tobytes()


def _quadratic_fit(F, V):
    times = np.r_[0., _TIMES]
    t = np.column_stack((times**2,times,np.ones(6)))
    u = np.linalg.qr(t,mode="reduced")[0]
    a = F-u@(u.T@F)
    b = F*F-u@(u.T@(F*F))
    if float(a@a) < (1e-7*max(F[0],1e-5))**2:
        return None
    c = float((a@b)/(2*(a@a)))
    r = F-c
    if min(r) < 1e-8 or c < -5e-10:
        return None
    K = np.linalg.lstsq(t,r*r,rcond=None)[0]
    if K[0] <= 1e-8 or np.linalg.norm(t@K-r**2) > 4e-11*max(float(np.max(r)**2),.03):
        return None
    tsel = times[[0,1,4]]
    rho = r[[0,1,4]]
    G = V[1:]
    try:
        a, bv, ac = np.linalg.solve(np.column_stack((np.ones(3),tsel,rho)),rho[:,None]*G)
    except np.linalg.LinAlgError:
        return None
    if (not np.all(np.isfinite(bv)) or abs(float(ac@V[0])) > 2e-8 or
            abs(float(bv@V[0])-K[0]) > 5e-9 or np.linalg.norm(ac) > 1.01 or
            abs(float(a@V[0])-.5*K[1]) > 5e-9):
        return None
    return float(K[0]), float(.5*K[1]), bv


def _chord(y, v, ell):
    r = 1. - float(y@y)
    vv = float(y@v)
    sig = 1. if ell >= 0. else -1.
    hh = math.sqrt(max(0.,r+vv*vv)) - sig*vv
    return sig*min(.37,.965*max(0.,hh))


def _component(f0, f1, g0, g1, h, ell, kv, bv):
    diff = f1-f0
    if diff <= 1e-7 or abs(h) < 1e-4:
        return None
    sr = (2.*h*ell+h*h*kv)/diff
    C = .5*(f0+f1-sr)
    G = ((f1-C)*g1-(f0-C)*g0-h*bv)/diff
    if (not math.isfinite(C) or C < -1e-7 or C > f0+1e-8 or
            not np.all(np.isfinite(G)) or float(G@G) > 1.1):
        return None
    return max(C,0.), G


def _inner_point(d, data):
    base = np.frombuffer(data,"<f8",d,eliminate._HEAD.size)
    delta = np.frombuffer(data,"<f4",d,eliminate._HEAD.size+8*d)
    return _INNER_RADIUS*level.ball(base+delta)


def _norm_stage(stage, M, d, t, T, f, g, s):
    if stage == b"f":
        j = t-4
        F = np.array(_FIT.unpack_from(s,1))
        V = np.frombuffer(s,"<f8",4*d,1+_FIT.size).reshape(4,d).copy()
        if j < 0 or j >= len(_TIMES):
            return None
        F[j+1] = f
        if j == 0 or j == 3:
            V[2 if j == 0 else 3] = g
        if j+1 < len(_TIMES):
            return _TIMES[j+1]*V[0], b"f"+_FIT.pack(*F)+V.tobytes()
        fit = _quadratic_fit(F,V)
        if fit is None:
            return None
        kv, ell0, bv = fit
        warm = min(120,d//2+24)
        n = (T-t-warm-4)//2
        if n < 10:
            return None
        rem = M-1-_CAL.size-_PAIR.size-20*d
        v = V[0]
        x, E = eliminate.init_at(d,rem,np.zeros(d))
        if not E:
            return None
        return _INNER_RADIUS*x,b"a"+_CAL.pack(F[0],kv,ell0,n,1)+v.tobytes()+bv.tobytes()+E

    if stage in (b"a",b"b"):
        f_start, kv, ell0, n, j = _CAL.unpack_from(s,1)
        pref = 1+_CAL.size+16*d
        v, bv = np.frombuffer(s,"<f8",2*d,1+_CAL.size).reshape(2,d)
        if stage == b"a":
            E = s[pref:]
            y = _inner_point(d,E)
            ell = ell0+float(bv@y)
            h = _chord(y,v,ell)
            return y+h*v, b"b"+s[1:pref]+_PAIR.pack(f,h)+g.astype("<f4").tobytes()+E
        f0,h = _PAIR.unpack_from(s,pref)
        g0 = np.frombuffer(s,"<f4",d,pref+_PAIR.size)
        E = s[pref+_PAIR.size+4*d:]
        y = _inner_point(d,E)
        ans = _component(f0,f,g0,g,h,ell0+float(bv@y),kv,bv)
        if ans is None:
            return None
        C,G = ans
        rem = M-1-_CAL.size-_PAIR.size-20*d
        x, En = eliminate.step(d,n,rem,j,C,_INNER_RADIUS*G,E)
        if j == n or C <= f_start * 2e-9:
            if j != n:
                x, _ = eliminate.step(d,j,rem,j,C,_INNER_RADIUS*G,E)
            return _INNER_RADIUS*x, b"v"+s[1:pref]+(_INNER_RADIUS*x).tobytes()
        return _INNER_RADIUS*x, b"a"+_CAL.pack(f_start,kv,ell0,n,j+1)+s[1+_CAL.size:pref]+En

    if stage in (b"v",b"w"):
        f_start,kv,ell0,_,_ = _CAL.unpack_from(s,1)
        pref = 1+_CAL.size
        v,bv,y = np.frombuffer(s,"<f8",3*d,pref).reshape(3,d)
        ell = ell0+float(bv@y)
        v_end = pref+24*d
        if stage == b"v":
            h = _chord(y,v,ell)
            return y+h*v, b"w"+s[1:v_end]+_BASE.pack(f,h)+g.tobytes()
        f0,h = _BASE.unpack_from(s,v_end)
        g0 = np.frombuffer(s,"<f8",d,v_end+_BASE.size)
        ans = _component(f0,f,g0,g,h,ell,kv,bv)
        if ans is None:
            return y,b""
        C,G = ans
        bp = (f0-C)*(g0-G)
        if float(bp@bp) < 1e-23:
            return y,b""
        # C, original best value, step displacement, initial residual norm, f(0).
        X = np.array([y,G,bp,-bp,-bp,np.zeros(d),y])
        return _cg_probe(X,C,f0,float(np.linalg.norm(bp)),f_start,0)

    if stage in (b"c",b"k"):
        return _cg_step(stage,t,T,d,f,g,s)
    return None


def _cg_probe(X,C,fb,r0,fs,it):
    y, p = X[0], X[4]
    pp = float(np.linalg.norm(p))
    if pp < 1e-16:
        return X[6],b""
    if float(y@p) < 0:
        hh = .107 / pp
    else:
        hh = -.107 / pp
    return y+hh*p, b"c"+_CG.pack(C,fb,hh,r0,fs,it)+X.tobytes()


def _cg_step(stage,t,T,d,f,g,s):
    C,fb,h,r0,fs,it = _CG.unpack_from(s,1)
    X = np.frombuffer(s,"<f8",7*d,1+_CG.size).reshape(7,d).copy()
    y,a,k,r,p,u,best = X
    if stage == b"k":
        if f < fb:
            fb, X[6] = f, level.ball(y+u)
        if t >= T-1 or f <= C+max(5e-12,1e-9*fs) or it >= min(115,d//2+9):
            return X[6],b""
        return _cg_probe(X,C,fb,r0,fs,it)
    xx = y+h*p
    if f < fb:
        fb,X[6] = f,xx
    if t == T:
        return X[6],b""
    Bp = ((f-C)*(g-a)-k)/h
    pp = float(p@Bp)
    rr = float(r@r)
    if not pp > 1e-9*(p@p) or rr < 1e-30:
        return level.ball(y+u), b"k"+_CG.pack(C,fb,0.,r0,fs,65530)+X.tobytes()
    dy = (rr/pp)*p
    if float(dy@dy) > 1.5:
        return X[6],b""
    X[5] += dy
    X[3] -= (rr/pp)*Bp
    rnext = float(X[3]@X[3])
    X[4] = X[3]+(rnext/rr)*p
    it += 1
    if (it % 8 == 0 or it >= min(115,d//2+9) or
            rnext < (1e-8*r0)**2 or t == T-1):
        return level.ball(y+X[5]), b"k"+_CG.pack(C,fb,0.,r0,fs,it)+X.tobytes()
    return _cg_probe(X,C,fb,r0,fs,it)


def step(d,T,M,t,f,g,state):
    return _norm_stage(state[:1],M,d,t,T,f,g,state)
