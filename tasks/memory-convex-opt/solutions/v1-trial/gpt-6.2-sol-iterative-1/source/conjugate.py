"""Rank-building level projection in an implicitly stored orthogonal basis."""
from __future__ import annotations

import math
import struct

import numpy as np

from bundle_core import _ball

HEADER = struct.Struct("<ddiHH")
_SCALE = struct.Struct("<f")


def _width(n: int, bits: int) -> int:
    return n if bits == 8 else (n + 1) // 2


def _decode(k: int, buf: bytes, d: int, bits: int):
    ws = []
    off = 0
    for i in range(k):
        n = d - i - 1
        h = _SCALE.unpack_from(buf, off)[0]
        off += _SCALE.size
        v = np.empty(n + 1)
        v[0] = 1.0
        p = np.frombuffer(buf, np.uint8, count=_width(n, bits), offset=off)
        if bits == 8:
            v[1:] = p.view(np.int8) * h
        else:
            v[1::2] = ((p & 15).astype(np.int16) - 7) * h
            v[2::2] = ((p[:n//2] >> 4).astype(np.int16) - 7) * h
        off += len(p)
        v *= math.sqrt(2.0 / float(v @ v))
        ws.append(v)
    return ws


def _encode(g, norm, bits):
    u = g / norm
    tail = u[1:] / (u[0] + math.copysign(1.0, u[0]))
    h = max(float(np.max(np.abs(tail), initial=0.0)) / (127 if bits == 8 else 7), 1e-30)
    data = _SCALE.pack(h)
    h = _SCALE.unpack(data)[0]
    q = np.rint(tail / h).astype(np.int8)
    if bits == 8:
        data += q.tobytes()
    else:
        nibble = (q + 7).astype(np.uint8)
        packed = nibble[::2].copy()
        packed[:len(q)//2] |= nibble[1::2] << 4
        data += packed.tobytes()
    w = np.empty(len(u))
    w[0], w[1:] = 1.0, q * h
    w *= math.sqrt(2.0 / float(w @ w))
    return w, data


def points(d, state):
    fb, f0, last, rank, resets = HEADER.unpack_from(state)
    x, c = np.frombuffer(state, dtype="<f8", count=2*d, offset=HEADER.size).reshape(2, d)
    return fb, f0, last, rank, resets, x, c


def start(fb, f0, t, x, c):
    return HEADER.pack(fb, f0, t, 0, 0) + x.tobytes() + c.tobytes()


def step(d, M, t, f, g, state):
    fb, f0, last, rank, resets, x, c = points(d, state)
    if f < fb:
        if f < fb * .997:
            last = t
        c, fb = x, f
    if min(f, fb) <= max(0., f0*2e-10):
        return c, HEADER.pack(fb, f0, t, 0, resets) + c.tobytes()*2

    budget = M - HEADER.size - 16*d
    bits = 8 if budget >= .48*d*d else 4
    enc = state[HEADER.size+16*d:]

    def restart():
        return c, HEADER.pack(fb, f0, t, 0, resets+1) + c.tobytes()*2

    if (rank >= d or len(enc) + _SCALE.size + _width(d-rank-1, bits) > budget
            or t-last > max(20, int(1.3*d))):
        return restart()
    ws = _decode(rank, enc, d, bits)
    b = g.copy()
    # Transform new gradient into the coordinates of the current basis.
    for i, w in enumerate(ws):
        b[i:] -= (w @ b[i:]) * w
    pnorm = float(np.linalg.norm(b[rank:]))
    thresh = .004 if rank >= d//5 and t-last <= 9 else .012
    if pnorm < max(1e-25, thresh*float(np.linalg.norm(g))):
        return restart()
    w, record = _encode(b[rank:], pnorm, bits)
    q = np.zeros(d)
    q[rank:] = -w[0]*w
    q[rank] += 1.0
    denom = float(q @ b)
    if abs(denom) < .5*pnorm:
        return restart()
    for i in range(rank-1, -1, -1):
        v = ws[i]
        q[i:] -= (v @ q[i:]) * v
    jump = f / denom
    radius = min(.85, 2.0*max(fb/max(f0, 1e-30), 1e-14)**.4)
    if abs(jump) > radius:
        if rank > 1:
            return restart()
        jump = math.copysign(radius, jump)
    z = x - jump*q
    if float(z @ z) > 1.0:
        # Clip the scalar step, so earlier (orthogonal) coordinates are unchanged.
        slope = -math.copysign(1.0, jump)*float(x @ q)
        available = max(0.0, 1.0-float(x @ x))
        max_step = -slope + math.sqrt(slope*slope+available)
        if max_step < max(1e-15, abs(jump)*.03) and rank >= 3:
            return restart()
        z = _ball(x - math.copysign(min(abs(jump), (1.0-1e-10)*max_step),jump)*q)
    return z, HEADER.pack(fb,f0,last,rank+1,resets) + z.tobytes() + c.tobytes() + enc + record
