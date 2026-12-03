"""State-capped level bundle solver with adaptive conjugate projections."""
from __future__ import annotations

import math
import struct

import numpy as np

import bundle_core as bundle
import conjugate

_META = struct.Struct("<BffffdH")


def init_state(d: int, T: int, M_bytes: int) -> tuple[np.ndarray, bytes]:
    return np.zeros(d, dtype=np.float64), b""


def step(d: int, T: int, M_bytes: int, t: int, f: float, g: np.ndarray,
         state: bytes) -> tuple[np.ndarray, bytes]:
    if M_bytes < 24*d + 128:
        return bundle.step(d, T, M_bytes, t, f, g, state)
    budget = M_bytes - _META.size
    if not state:
        mode, severity, speed, gnmean, gnsq, entry, since = 0, 1., .1, 0., 0., 1., 0
        payload = b""
        c = x = np.zeros(d)
        fb = f0 = f
        last = 1
    else:
        mode, severity, speed, gnmean, gnsq, entry, since = _META.unpack_from(state)
        payload = state[_META.size:]
        if mode == 1:
            fb, f0, last, rank, resets, x, c = conjugate.points(d, payload)
        else:
            fb, f0, last = bundle._HEADER.unpack_from(payload)
            x, c = np.frombuffer(payload, dtype="<f8", count=2*d,
                                 offset=bundle._HEADER.size).reshape(2, d)
    val = min(f, fb)
    best = x if f < fb else c
    if t >= T:
        return best, b""
    if val <= max(0., f0*5e-9):
        short = bundle._HEADER.pack(val, f0, t) + best.tobytes()*2
        return best, _META.pack(2, 1., 0., 0., 0., val, t) + short

    if mode == 1:
        elapsed = t-since
        if (elapsed >= max(int(1.30*d), int(.20*T)) and val > .66*entry
                or elapsed >= max(2*d, int(.40*T)) and val > .23*entry):
            short = bundle._HEADER.pack(val, f0, t) + best.tobytes()*2
            return best, _META.pack(2, 1., .02, 0., 0., val, t) + short
        z, nxt = conjugate.step(d, budget, t, f, g, payload)
        return z, state[:_META.size] + nxt

    gn = math.sqrt(float(g @ g))
    w = min(1., max(.045, 1./max(1,t-1)))
    gnmean = (1-w)*gnmean + w*gn
    gnsq = (1-w)*gnsq + w*gn*gn
    severity = .945*severity + .055*min(8., f/max(fb,1e-30))
    speed = .947*speed + .053*math.log(max(fb,1e-30)/max(val,1e-30))
    cv2 = max(0., gnsq-gnmean*gnmean)/max(1e-30, gnmean*gnmean)

    # Reserve rank-building for steep, locally nonsmooth models and for
    # progress too slow to reach the target at the current bundle rate.
    start_ok = t >= max(30, min(d, int(.18*T))) and t <= int(.61*T)
    constant_norm = cv2 < .0006 and gn > 0.005
    stalled = t - last >= 14 or speed < .020
    abrupt = severity >= (1.33 if M_bytes < 82*d else 1.60)
    if mode == 0 and start_ok and val < .2*f0 and (
            constant_norm or (abrupt and stalled) or (severity >= 2.25 and speed < .034)):
        prefix = _META.pack(1, severity, speed, gnmean, gnsq, val, t)
        st = conjugate.start(fb, f0, t, x, c)
        z, nxt = conjugate.step(d, budget, t, f, g, st)
        return z, prefix + nxt

    z, nxt = bundle.step(d, T, budget, t, f, g, payload)
    return z, _META.pack(mode, severity, speed, gnmean, gnsq, entry, since) + nxt
