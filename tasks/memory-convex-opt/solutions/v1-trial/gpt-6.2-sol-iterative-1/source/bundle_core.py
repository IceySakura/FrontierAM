"""Byte-bounded level bundle method."""
from __future__ import annotations

import ctypes
import math
import os
import struct

import numpy as np

_HEADER = struct.Struct("<ddi")
_ROW = np.dtype([("a", "<f8"), ("scale", "<f4"), ("w", "<f4"), ("t", "<i4")])
try:
    _lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "bundle.so"))
    _qp = _lib.bundle_qp
    _qp.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    _qp.restype = None
except OSError:
    _qp = None


def _norm(x):
    return math.sqrt(float(x @ x))


def _ball(x):
    norm = _norm(x)
    if norm > 1.0:
        x *= (1.0 - 4e-16) / norm
    return x


def _dual(H, b, w):
    n = len(b)
    if _qp is not None:
        _qp(n, H.ctypes.data, b.ctypes.data, w.ctypes.data)
        return w
    # Small projected-gradient fallback when running without build.sh.
    L = max(1e-30, np.max(np.sum(np.abs(H), axis=1)))
    y = w
    for k in range(70):
        z = np.maximum(0, y + ((b - H @ y) / L))
        y = z + ((k / (k + 3.0)) * (z - w))
        w = z
    return w


def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    return np.zeros(d, dtype=np.float64), b""


def step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray,
         state: bytes) -> tuple[np.ndarray, bytes]:
    if M_bytes < 16 * d + _HEADER.size + 2 * d + _ROW.itemsize:
        return _small(d, T, M_bytes, t, f, g, state)
    if t == 1:
        x = c = np.zeros(d)
        fb = f0 = float(f)
        last = 1
        rows = np.empty(0, dtype=_ROW)
        codes = np.empty((0, d), dtype='<i2')
    else:
        fb, f0, last = _HEADER.unpack_from(state)
        x, c = np.frombuffer(state, dtype='<f8', count=2*d, offset=_HEADER.size).reshape(2, d)
        off = _HEADER.size + 16*d
        n = (len(state) - off) // (2*d + _ROW.itemsize)
        rows = np.frombuffer(state, dtype=_ROW, count=n, offset=off).copy()
        codes = np.frombuffer(state, dtype='<i2', offset=off+n*_ROW.itemsize).reshape(n, d).copy()
    if t >= T:
        return (x if f < fb else c), b""
    if min(f, fb) <= max(0., f0 * 2e-10):
        z = x if f <= fb else c
        return z, _HEADER.pack(min(f, fb), f0, t) + z.tobytes() * 2

    G = codes * rows["scale"][:, None].astype(np.float64)
    if f < fb:
        rows["a"] += G @ (x - c)
        c = x
        if f < fb * 0.997:
            last = t
        fb = float(f)
    a = f + float(g @ (c - x))
    fscale = max(fb, 1e-16)
    rows["a"] = np.minimum(rows["a"], fb + 1e-12*f0)
    a = min(a, fb)
    cap = min(100, (M_bytes - _HEADER.size - 16*d) // (2*d + _ROW.itemsize))
    err = np.max(np.abs(G - g), axis=1, initial=0.)
    close = np.where(err <= max(np.max(np.abs(g)) * 7e-5, 1e-11))[0]
    if len(close):
        i = close[np.argmin(err[close])]
    elif len(G) < cap:
        i = len(G)
        rows = np.append(rows, np.zeros(1, dtype=_ROW))
        codes = np.concatenate((codes, np.empty((1, d), dtype='<i2')), axis=0)
        G = np.concatenate((G, np.empty((1, d))), axis=0)
    else:
        w = rows["w"].astype(np.float64)
        w /= max(1e-25, w.max())
        keep = (2.5*np.sqrt(w) + np.exp(np.clip((rows["a"] - fb) / (0.65*fscale), -80, 0))
                + 0.8*np.exp((rows["t"] - t) / (cap/5 + 1)))
        i = int(np.argmin(keep))
        rows["w"][i] = 0.0
    scale = max(np.max(np.abs(g)) / 32760., 1e-30)
    codes[i] = np.rint(g / scale)
    rows["scale"][i] = scale
    rows["t"][i] = t
    rows["a"][i] = a
    G[i] = g

    ratio = min(1., max(fscale / max(1e-16, f0), 1e-14))
    R = min(1.6, 2.5 * ratio**0.47)
    stale = t-last
    if stale > 12:
        R *= (1., 0.38, 0.16, 0.65)[((stale-12)//10) % 4]
    rho = (fscale / R)**2
    target = 0.12*fb
    b = np.ascontiguousarray(rows["a"] - target)
    H0 = G @ G.T
    ridge = max(float(np.max(np.diag(H0))) * 1e-12, 3e-19)
    H = np.ascontiguousarray(H0 + rho)
    H.flat[::len(b)+1] += ridge
    w = rows["w"].astype(np.float64)
    w = _dual(H, b, w)
    z = c - w @ G
    gamma = _norm(z) - 1.0
    if gamma > 1e-4:
        Gc = G @ c
        for _ in range(3):
            inv = 1.0 / (1.0 + gamma)
            H = H0 * inv + rho
            H.flat[::len(b)+1] += ridge
            w = _dual(H, b - (1-inv)*Gc, w)
            z = (c - w @ G) * inv
            norm = _norm(z)
            if abs(norm - 1.0) < 0.015:
                break
            gamma = max(0., (1.0+gamma)*norm-1.0)
    z = _ball(z)
    rows["w"] = w
    return z, (_HEADER.pack(fb, f0, last) + z.tobytes() + c.tobytes()
               + rows.tobytes() + codes.tobytes())


def _small(d, T, M, t, f, g, state):
    if M < 8*d:
        return np.zeros(d), b""
    x = np.zeros(d) if not state else np.frombuffer(state, dtype='<f8', count=d)
    if M >= 16*d+8:
        fb = struct.unpack_from("<d", state, 8*d)[0] if state else float("inf")
        c = np.frombuffer(state, dtype='<f8', count=d, offset=8*d+8) if state else x
        if f <= fb:
            fb, c = f, x
        if t >= T:
            return c, b""
    norm2 = max(float(g @ g), 1e-30)
    dx = min(max(0., f) / norm2, 1. / (math.sqrt(t) * math.sqrt(norm2)))
    z = _ball(x - dx*g)
    return z, z.tobytes() + (struct.pack("<d", fb) + c.tobytes() if M >= 16*d+8 else b"")
