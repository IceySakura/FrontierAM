"""Offline finite-state oracle stepper with local structure checks."""

from __future__ import annotations

import struct
import zlib

import numpy as np

import aggregate
import affine
import eliminate
import elliptic
import level
import planar
import precond
import sense


_INNER = struct.Struct("<BH")
_POLY = struct.Struct("<BHdd")
_SUB = (None, level, None, eliminate, None, affine, None, planar, aggregate, sense, precond, planar)
_H = 2.**-16
_CURVATURE_SPAN = 8
_LINEAR_TOL = 7e-11
_QUAD_TOL = 7e-11
_CHECKPOINT = True
_CURVED_MODE = 7
_GENERAL_MODE = 11
_QUADRATIC_MODE = 7
_NORM_MODEL = True
_POLY_WARM = True
_LARGE_POLY_MODE = 1
_AFFINE_MODE = 8
_WARM_MODE = 5
_RECOVERY = 10


def _direction(d):
    v = np.random.default_rng(101+37*d).standard_normal(d)
    return v/np.linalg.norm(v)


def _start(d, M, t, mode, x):
    x, s = _SUB[mode].init_at(d, M-_INNER.size, x)
    return x, _INNER.pack(mode,t+1) + s


def _anchor(g):
    norm = float(np.linalg.norm(g))
    return (-.18/norm)*g if norm > 1e-25 else np.zeros_like(g)


def _warm_start(d,T,M,f,g):
    n = float(np.linalg.norm(g))
    room = M-_POLY.size-4*28
    m = _SUB[_WARM_MODE]
    _, st = m.init_at(d,room,np.zeros(d))
    x,st = m.step(d,T-1,room,1,f,g,st)
    return x,_POLY.pack(6,2,n,n)+struct.pack("<I",zlib.crc32(g))+st


def _warm_step(d,T,M,t,f,g,state):
    _, j, lo, hi = _POLY.unpack_from(state)
    hist = state[_POLY.size:_POLY.size+4*(j-1)]
    data = state[_POLY.size+4*(j-1):]
    room = M-_POLY.size-4*28
    gnorm = float(np.linalg.norm(g))
    lo,hi = min(lo,gnorm),max(hi,gnorm)
    h = struct.pack("<I",zlib.crc32(g))
    m = _SUB[_WARM_MODE]
    if j >= min(28,max(16,d//5)):
        H = np.frombuffer(hist+h,"<u4")
        repeat = len(H)-len(np.unique(H))
        if hi > 4.0*lo or repeat >= 3:
            if _AFFINE_MODE == 5 and _WARM_MODE == 5:
                x,st = affine.step(d,T-1,room,j,f,g,data)
                return x,_INNER.pack(5,2)+st
            x,_ = m.step(d,j,room,j,f,g,data)
            return _start(d,M,t,_AFFINE_MODE,x)
        x,_ = m.step(d,j,room,j,f,g,data)
        mode = 3 if eliminate._bits(d,M-_INNER.size) >= 8 else _LARGE_POLY_MODE
        return _start(d,M,t,mode,x)
    x,st = m.step(d,T-1,room,j,f,g,data)
    return x,_POLY.pack(6,j+1,lo,hi)+hist+h+st


def init_state(d, T, M_bytes):
    return np.zeros(d, dtype=np.float64), (b"\0" if M_bytes else b"")


def step(d, T, M_bytes, t, f, g, state):
    if not state or M_bytes < 28*d+100:
        return np.zeros(d), b""
    mode = state[0]
    if mode == 6:
        if t == T:
            return np.zeros(d),b""
        return _warm_step(d,T,M_bytes,t,f,g,state)
    if mode == 4:
        result = elliptic.step(d,T,M_bytes-1,t,f,g,state[1:])
        if result is None:
            return _start(d,M_bytes,t,_CURVED_MODE,np.zeros(d)) if t<T else (np.zeros(d),b"")
        x, s = result
        if s and t<T:
            return x, b"\4" + s
        if t<T:
            return _start(d,M_bytes,t,_CURVED_MODE,x)
        return x,b""
    if mode:
        _, begin = _INNER.unpack_from(state)
        stale = state[_INNER.size:]
        j = t-begin+1
        checkpoint = max(8,min(2*d+1,(T-begin)//3))
        early = max(8,min(2*d+1,(T-begin)//5))
        if mode in (1,3,8) and _CHECKPOINT and j in (early,checkpoint) and t<T:
            if mode == 3:
                f_start, f_best, *_ = eliminate._HEAD.unpack_from(stale)
            else:
                hdr = level.HEAD if mode == 1 else aggregate.HEAD
                f_start, _, f_best, *_ = hdr.unpack_from(stale)
            if min(f,f_best) > f_start * (.055 if j == checkpoint else .11):
                best,_ = _SUB[mode].step(d,j,M_bytes-_INNER.size,j,f,g,stale)
                return _start(d,M_bytes,t,9 if d<=84 else _RECOVERY,best)
        if mode == 11:
            x, s = planar.step(d,T-begin+1,M_bytes-_INNER.size,j,f,g,stale,quadratic=True)
        else:
            x, s = _SUB[mode].step(d,T-begin+1,M_bytes-_INNER.size,j,f,g,stale)
        return x, (_INNER.pack(mode,begin)+s if t<T else b"")
    if t == T:
        return np.zeros(d), b""
    v = _direction(d)
    if t == 1:
        return _H*v, b"\0"+struct.pack("<d",f)+g.tobytes()
    fs = struct.unpack_from("<d",state,1)[0]
    a = np.frombuffer(state,"<f8",d,9)
    if t == 2:
        if np.linalg.norm(g-a) < _LINEAR_TOL:
            if _POLY_WARM and T > 35:
                return _warm_start(d,T,M_bytes,fs,a.copy())
            return _start(d,M_bytes,t,3,np.zeros(d))
        return (_CURVATURE_SPAN*_H)*v, state+g.tobytes()
    b = np.frombuffer(state,"<f8",d,9+8*d)
    if t == 3:
        if np.linalg.norm((g-a)-_CURVATURE_SPAN*(b-a)) > _QUAD_TOL:
            if _NORM_MODEL and T > 125 and M_bytes >= 56*d+100:
                trial = elliptic.begin(d,fs,a,b-a)
                if trial is not None:
                    x, s = trial
                    return x, b"\4" + s
            return _start(d,M_bytes,t,_CURVED_MODE,np.zeros(d))
        return _anchor(a), state
    c = _anchor(a)
    if t == 4:
        return c + _H*v, state+g.tobytes()
    prev = np.frombuffer(state,"<f8",d,9+16*d)
    is_global_quad = np.linalg.norm((g-prev)-(b-a)) <= 3.*_QUAD_TOL
    return _start(d,M_bytes,t,_QUADRATIC_MODE if is_global_quad else _GENERAL_MODE,
                  c if f < fs else np.zeros(d))
