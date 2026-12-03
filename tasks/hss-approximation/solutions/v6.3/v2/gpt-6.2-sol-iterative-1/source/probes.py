"""Orthogonal test frames for local and delocalized interactions."""

from __future__ import annotations

import numpy as np

from model import t, whitened


def is_symmetric(x, y):
    gram = x.T @ y
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return np.linalg.norm(gram - gram.T) <= 1.0e-13 * scale


def near_frames(rng, n, m, s, distance=1):
    if distance <= 0 or s < (distance + 1) * m:
        return whitened(rng, n, m, s)
    blocks = n // m
    a = rng.standard_normal((blocks, s, m))
    q = np.empty_like(a)
    for i in range(blocks):
        v = a[i]
        for _ in range(2):
            for j in range(max(0, i - distance), i):
                v -= q[j] @ (q[j].T @ v)
        q[i] = np.linalg.qr(v, mode="reduced")[0]
    return (t(q) * np.sqrt(s)).reshape(n, s)


def colors(rng, n, m, period):
    """Signed identity (randomized block coordinates) on periodic leaf colors."""
    b = n // m
    q = np.linalg.qr(rng.standard_normal((b, m, m)))[0]
    a = np.zeros((b, m, period, m))
    i = np.arange(b)
    a[i, :, i % period, :] = np.sqrt(period * m) * q
    return a.reshape(n, period*m), q


def local_energy(y, x, m, d):
    """Estimate the fraction of energy not explained by a local band fit."""
    n, s = x.shape
    a, b = x.reshape(-1, m, s), y.reshape(-1, m, s)
    rr = 0.
    for i in range(len(a)):
        v = a[max(0, i-d):i+d+1].reshape(-1, s)
        q = np.linalg.qr(v.T, mode="reduced")[0]
        er = b[i] - (b[i] @ q) @ q.T
        rr += float(np.vdot(er, er)) * s / max(s-q.shape[1], 1)
    return rr / max(1.e-300, float(np.vdot(y, y)))


def point_band_energy(y, x, width):
    n, s = x.shape
    width = min(width, (s-2)//2)
    if width < 0:
        return 1.
    rr = 0.
    for i in range(n):
        v = x[max(0, i-width):i+width+1]
        q = np.linalg.qr(v.T, mode="reduced")[0]
        e = y[i] - (y[i] @ q) @ q.T
        rr += float(e @ e) * s / (s-q.shape[1])
    return rr / max(1.e-300, float(np.vdot(y, y)))


def point_probe(rng, n, period):
    i = np.arange(n)
    sign = (2 * rng.integers(0, 2, n) - 1) * np.sqrt(period)
    x = np.zeros((n, period))
    x[i, i % period] = sign
    return x, sign


def recover_band(y, sign, width=None):
    n, period = y.shape
    w = (period - 1) // 2 if width is None else min(width, (period - 1) // 2)
    out = np.zeros((n, n))
    ix = np.arange(n)
    for b in range(-w, w+1):
        i = ix[max(0, -b):min(n, n-b)]
        j = i+b
        out[i, j] = y[i, j % period] / sign[j]
    return out
