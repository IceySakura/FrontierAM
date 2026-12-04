"""Packed orthogonal elimination of locally consistent oracle equations."""

from __future__ import annotations

import math
import struct

import numpy as np

from level import ball


_HEAD = struct.Struct("<dddHHHH")
_MAX_MOVE = .99
_RESTART_F = 12.
_SCALE_CUTOFF = 3e-4
_STEP = 1.
_PACKING = 0
_MIX = 0
_CORRECT = 0.
_PARTIAL = False
_STREAK = 4
_Q_STALL = 0


def _bits(d, m):
    if _PACKING:
        return _PACKING
    room = m - _HEAD.size - 12*d - 4*d
    count = d*(d-1)//2
    if room >= 2*count:
        return 16
    if room >= count:
        return 8
    if room >= (count + d)//2:
        return 4
    return 2


def _prefix(d, m):
    b = _bits(d, m)
    blocks = [((d-i-1)*b+7)//8 for i in range(d)]
    cum = np.r_[0, np.cumsum(blocks)]
    cap = int(np.searchsorted(cum + 4*np.arange(d+1), m - _HEAD.size - 12*d, side="right"))-1
    return b, cum, min(d, max(0, cap))


def _decode(vs, scales, d, offsets, b):
    k = len(scales)
    H = np.zeros((k, d), dtype=np.float64)
    if not k:
        return H
    for j in range(k):
        H[j, j] = 1.
        count = d-j-1
        v = vs[int(offsets[j]):int(offsets[j+1])]
        if b == 16:
            row = np.frombuffer(v, "<i2")
        elif b == 8:
            row = np.frombuffer(v, "i1")
        elif b == 4:
            uu = np.frombuffer(v, "u1")
            row = np.empty(len(uu)*2, dtype=np.int8)
            row[::2] = (uu & 15).astype(np.int8)-7
            row[1::2] = (uu >> 4).astype(np.int8)-7
        else:
            uu = np.frombuffer(v, "u1")
            row = np.empty(len(uu)*4, dtype=np.int8)
            for shift in range(4):
                row[shift::4] = ((uu >> (2*shift)) & 3).astype(np.int8)-1
        H[j, j+1:] = row[:count] * scales[j]
    return H


def _encode(v, b):
    if len(v) <= 1:
        return b"", 0.
    qmax = (1 << (b-1))-1
    scale = np.float32(float(np.max(np.abs(v[1:]))) / qmax)
    if scale <= 1e-30:
        q = np.zeros(len(v)-1, dtype=np.int16)
        scale = np.float32(0.)
    else:
        q = np.rint(v[1:]/scale).clip(-qmax, qmax).astype(np.int16)
    if b == 16:
        return q.astype("<i2").tobytes(), scale
    if b == 8:
        return q.astype("i1").tobytes(), scale
    nv = 8//b
    qp = np.zeros((len(q)+nv-1)//nv*nv, dtype=np.uint8)
    qp[:len(q)] = q+qmax
    buf = qp[::nv].copy()
    for shift in range(1, nv):
        buf |= qp[shift::nv] << (b*shift)
    return buf.tobytes(), scale


def _pack(x, best, f0, fb, fa, last, epoch, stalled, scales, data):
    delta = (x-best).astype("<f4")
    return ball(best+delta), b"".join([_HEAD.pack(f0,fb,fa,last,epoch,stalled,len(scales)),
                                      best.tobytes(),delta.tobytes(),scales.tobytes(),data])


def init_at(d, M_bytes, x):
    if _HEAD.size+12*d > M_bytes:
        return x, b""
    return _pack(x,x,0.,float("inf"),float("inf"),0,0,0,np.empty(0,dtype="<f4"),b"")


def init_state(d, T, M_bytes):
    return init_at(d,M_bytes,np.zeros(d))


def step(d, T, M_bytes, t, f, g, state):
    if not state:
        return np.zeros(d),b""
    f0, fb, fa, last, epoch, stalled, k = _HEAD.unpack_from(state)
    best = np.frombuffer(state,"<f8",d,_HEAD.size)
    x = ball(best + np.frombuffer(state,"<f4",d,_HEAD.size+8*d))
    sc = np.frombuffer(state,"<f4",k,_HEAD.size+12*d)
    data = state[_HEAD.size+12*d+4*k:]
    if t == 1:
        f0, fa = f, f
    if f < fb:
        best, fb, last = x, f, t
    if t == T:
        return best, b""
    if fb <= max(1e-16, f0*.9e-8):
        return _pack(best,best,f0,fb,fb,last,epoch,0,sc[:0],b"")
    b, off, cap = _prefix(d,M_bytes)
    reset = k >= cap or (k and stalled > _STREAK) or (k > 6 and f > _RESTART_F*fa) or (k > 3 and t-last > 2*d)
    if reset:
        if not _PARTIAL or not k or epoch%4==3:
            return _pack(best,best,f0,fb,fb,last,epoch+1,0,sc[:0],b"")
        k = k//2
        data,sc = data[:int(off[k])],sc[:k]
        epoch += 1
        stalled = 0
        fa = max(f,fb)
    H = _decode(data, sc, d, off, b)
    denom = 2./np.einsum("ij,ij->i", H, H)
    w = g.copy()
    for j in range(k):
        h = H[j, j:]
        ww = w[j:]
        ww -= (denom[j]*float(h@ww))*h
    u = w[k:]
    gn = float(np.linalg.norm(g))
    un = float(np.linalg.norm(u))
    if gn < 1e-30:
        return _pack(best,best,f0,fb,fb,last,epoch,stalled,sc,data)
    theta = _SCALE_CUTOFF if not _CORRECT else max(
        _SCALE_CUTOFF,_CORRECT*(1. if b<=4 else .23))
    take = un >= gn*theta and f/un < _MAX_MOVE
    if _MIX and t % _MIX == 0:
        take = False
    if not take:
        if _CORRECT and k and un<gn*.55:
            w[k:] = 0.
            pnorm = float(np.linalg.norm(w))
            ww = w * (-min(.20,f/max(pnorm,1e-30))/max(pnorm,1e-30))
            for j in range(k-1,-1,-1):
                h = H[j,j:]
                ss = ww[j:]
                ss -= (denom[j]*float(h@ss))*h
            nxt = ball(x+ww)
        else:
            nxt = ball(x - min(.20,f/gn) * (g/gn))
        return _pack(nxt,best,f0,fb,fa,last,epoch,stalled+1,sc,data)
    u0 = math.copysign(un,float(u[0]))
    new_h = u / (u[0] + u0)
    qh, qsc = _encode(new_h,b)
    unew = np.zeros(d)
    unew[k:] = -_STEP*(f/un)*(u/un)
    for j in range(k-1,-1,-1):
        h = H[j,j:]
        ww = unew[j:]
        ww -= (denom[j]*float(h@ww))*h
    x_new = ball(x+unew)
    return _pack(x_new,best,f0,fb,fa,last,epoch,0,np.append(sc,qsc).astype("<f4"),data+qh)
