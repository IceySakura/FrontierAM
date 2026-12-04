"""Fixed-plane stratified smoothing; budgeted implementation of FPS."""
from __future__ import annotations

import math
import secrets
import struct

import numpy as np


_HEAD = struct.Struct("<dddddd")
_Q = 2
_P = 34
_SCALE = 1 << _P
_SEED = None  # Optional deterministic seed for controlled local experiments.


def _random(t):
    return np.random.default_rng(secrets.randbits(64) if _SEED is None else [_SEED, t])


def _round(x):
    return np.trunc(x * _SCALE) / _SCALE


def _project(x, radius):
    n2 = float(x @ x)
    return x if n2 <= radius * radius else x * (radius / math.sqrt(n2))


def _point(X, k, delta, u, v):
    tau = 2. / (k + 1.)
    return (1 - tau) * X[0] + tau * X[1] + delta * (u * X[2] + v * X[3])


def _tile(t):
    q = _Q
    end = q*q
    k = (t-2)//end + 1
    i, j = divmod((t-2) % end, q)
    return k, i, j


def _jitter(t):
    k, i, j = _tile(t)
    a, b = _random(t).integers(0, _SCALE, size=2, dtype=np.int64)
    return k, -1. + (2*i + (2*a+1)/_SCALE)/_Q, -1. + (2*j + (2*b+1)/_SCALE)/_Q


def init_state(d, T, M_bytes):
    return np.zeros(d, dtype=np.float64), (b"I" if M_bytes else b"")


def step(d, T, M_bytes, t, f, g, state):
    if t == 1:
        if M_bytes < _HEAD.size + 48*d or T < 2 + _Q*_Q:
            return np.zeros(d, dtype=np.float64), b""
        s = math.ceil(math.sqrt(d))
        X = np.zeros((6, d), dtype=np.float64)
        tags = _random(1).integers(0, _SCALE, size=(2, d), dtype=np.int64)
        X[2:4] = (-1. + (2*tags+1)/_SCALE) / s
        delta = min(.01, max(1e-5, .035 * f))
        L = max(.06, .23 * (g@g)/max(1e-12, f))
        k, u, v = _jitter(2)
        return _point(X, k, delta, u, v), _HEAD.pack(delta, L, f, u, v, 0.) + X.tobytes()
    if not state:
        return np.zeros(d, dtype=np.float64), b""
    batch_size = _Q*_Q
    batches = (T-2)//batch_size
    stop = 1 + batches*batch_size
    delta, L, best_f, u, v, _ = _HEAD.unpack_from(state)
    X = np.frombuffer(state, dtype="<f8", count=6*d, offset=_HEAD.size).reshape(6, d).copy()
    k, _, _ = _tile(t)
    xq = X[0] if t == stop+1 else (X[5] if t > stop+1 else _point(X, k, delta, u, v))
    if f < best_f:
        X[5], best_f = xq, f
    if t >= T:
        return X[5], b""
    if t <= stop:
        X[4] += _round(g)
        if (t-1) % batch_size == 0:
            tau = 2. / (k+1.)
            z = _project(X[1] - (k/(4*L*batch_size))*X[4], 1-2*delta)
            X[0] = _round((1-tau) * X[0] + tau * z)
            X[1] = _round(z)
            X[4].fill(0.)
    if t < stop:
        k, u, v = _jitter(t+1)
        x_next = _point(X, k, delta, u, v)
    else:
        x_next = X[0] if t == stop else X[5]
    return x_next, _HEAD.pack(delta, L, best_f, u, v, 0.) + X.tobytes()
