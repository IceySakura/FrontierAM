"""Localized level solver with an implicit aggregate plane."""
from __future__ import annotations

import math
import struct

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls


HEAD = struct.Struct("<dddHHHH")
ROW = np.dtype([("c", "<f8"), ("unit", "<f4"), ("s", "<f4"), ("w", "<f4"), ("t", "<u2")])
_BITS = 16
_LEVEL = .23
_SERIOUS = .63
_AGG = 1.0
_REG = 1e-10
_MEM_SCALE = 1.0
_RESET = 70
_REUSE = True
_CALIBRATE = True
_RELAX = 1.0
_SAFETY = .0
_EQUAL_PROBE = False
_MERGE = 0.
_DEEP = False


def ball(x):
    zz = float(x @ x)
    if zz > 1.0:
        return x * ((1 - 1e-15) / math.sqrt(zz))
    return x


def dtype_and_bytes(d):
    return (np.int8, d) if _BITS == 8 else ("<i2", 2*d)


def _state(x, cen, best, fs, rows, Q):
    delta = (x - cen).astype("<f4")
    return ball(cen + delta), b"".join((HEAD.pack(*fs, len(rows)),
                                       cen.tobytes(), best.tobytes(),
                                       delta.tobytes(), rows.tobytes(), Q.tobytes()))


def init_state(d, T, M_bytes):
    return init_at(d, M_bytes, np.zeros(d))


def init_at(d, M_bytes, x):
    if HEAD.size + 20*d > M_bytes:
        return x, b""
    return _state(x, x, x, (0., float("inf"), float("inf"), 0, 0, 0),
                  np.empty(0, ROW), np.empty(0, np.int8))


def _qp(A, b, ridge):
    n = len(b)
    G = A @ A.T
    diag = G.diagonal().copy()
    for reg in (ridge, 1e-7, 1e-4):
        G.flat[::n+1] = diag + reg
        try:
            L = cholesky(G, lower=False, check_finite=False)
            y = solve_triangular(L, b, trans="T", check_finite=False)
            w, _ = nnls(L, y, maxiter=max(30, 4*n))
            s = -(w @ A)
            return s, w
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
    i = int(np.argmax(b))
    w = np.zeros_like(b)
    w[i] = max(0., b[i]/max(diag[i], .1))
    return -(w @ A), w


def _propose(c, A, b, aa, ab, ridge):
    if aa is not None:
        At, bt = np.vstack((A, aa)), np.append(b, ab)
    else:
        At, bt = A, b
    s, w = _qp(At, bt, ridge)
    y = c + s
    wy = w
    for _ in range(2):
        nn = float(y @ y)
        if nn < 1.000000001:
            break
        u = y / math.sqrt(nn)
        At, bt = np.vstack((At, u)), np.append(bt, float(u @ c) - 1.)
        s, wy = _qp(At, bt, max(ridge, 1e-9))
        y = c + s
    return ball(y), wy[:len(A)]


def step(d, T, M_bytes, t, f, g, state, *, bits=None):
    if not state:
        return np.zeros(d), b""
    initial_f, fc, fb, since, stag, meta, n = HEAD.unpack_from(state)
    if t == 1:
        initial_f = f
    off = HEAD.size
    cen, best = np.frombuffer(state, "<f8", 2*d, off).reshape(2, d)
    x = ball(cen + np.frombuffer(state, "<f4", d, off+16*d))
    if f < fb:
        best, fb, stag = x, f, 0
    else:
        stag += 1
    if t == T:
        return best, b""
    since += 1
    if fb <= max(initial_f * .90e-8, 1e-16):
        return _state(best, best, best, (initial_f, fb, fb, 0, 0, 0),
                      np.empty(0, ROW), np.empty(0, np.int8))

    dt, row_bytes = dtype_and_bytes(d) if bits is None else (
        (np.int8, d) if bits == 8 else ("<i2", 2*d))
    cap = min(128, int((M_bytes - off - 20*d)*_MEM_SCALE) // (ROW.itemsize+row_bytes))
    roff = off+20*d
    rows = np.frombuffer(state, ROW, n, roff).copy()
    Q = np.frombuffer(state, dt, n*d, roff+n*ROW.itemsize).reshape(n, d)
    A = Q.astype(np.float64) * rows["s"][:, None]
    if _CALIBRATE and n:
        rows["c"] -= np.maximum(0, rows["c"] + A @ (x - cen) - f * rows["unit"])
    fc_orig = fc
    serious = fb < _SERIOUS * fc or (since > _RESET and (fb < fc or stag > _RESET))
    if t == 1 or serious:
        if not _REUSE or (fb >= fc and since > _RESET):
            rows, Q, A = rows[:0], Q[:0], A[:0]
            n = 0
        else:
            rows["c"] += A @ (best - cen)
        cen, fc, since = best, fb, 0
    gn = float(np.linalg.norm(g))
    if not gn > 1e-25:
        return _state(best, best, best, (initial_f, fb, fb, 0, 0, 0),
                      np.empty(0, ROW), np.empty(0, np.int8))
    u = g/gn
    c = f/gn + float(u @ (cen-x))
    if cap < 1:
        return _state(ball(x - (f/gn)*u), cen, best,
                      (initial_f, fc, fb, since, stag, meta), rows[:0], Q[:0])
    v = (x - cen)
    dist = float(np.linalg.norm(v))
    aa, ab = (None, 0.) if (since == 0 or dist < 1e-13 or _AGG <= 0) else (-v/dist, _AGG * dist)
    qmax = 127 if dt == np.int8 else 32767
    scale = np.float32(np.max(np.abs(u)) / qmax)
    q = np.rint(u/scale).clip(-qmax, qmax).astype(dt)
    reps = np.flatnonzero(np.all(Q == q, axis=1)) if n else np.empty(0, dtype=int)
    if not len(reps) and n and _MERGE:
        sims = A@u
        jnear = int(np.argmax(sims))
        adist = float(np.linalg.norm(A[jnear]-u))
        if adist < _MERGE:
            reps = np.array([jnear])
    if len(reps):
        j = int(reps[0])
        A[j] = u
        Q = Q.copy()
        Q[j] = q
        rows[j] = (c, 1./gn, scale, rows["w"][j], t)
        new = j
    else:
        Q = np.vstack((Q, q))
        A = np.vstack((A, u))
        rows = np.concatenate((rows, np.array([(c, 1./gn, scale, 0., t)], dtype=ROW)))
        new = n
    levy = _LEVEL*fc if not _DEEP else min(_LEVEL*fc, .40*fb)
    b = rows["c"] - levy * rows["unit"]
    if _SAFETY and n:
        empirical_tol = _SAFETY * dist
        b = b - empirical_tol
        b[new] += empirical_tol
    nxt, w = _propose(cen, A, b, aa, ab, _REG)
    if _RELAX != 1 and since > 2:
        nxt = ball(x + _RELAX*(nxt-x))
    dx = nxt-x
    if float(dx @ dx) < min(1e-14, (f/gn)**2 * .00001):
        nxt = ball(x - max(0., (f - _LEVEL*fc)/gn)*u)
    if _EQUAL_PROBE and since > 12 and since % 11 == 0:
        keep = ((rows["c"] + A@(best-cen))*1.0/rows["unit"] > -fb)
        if int(keep.sum()) >= 4:
            a = A[keep]
            b = rows["c"][keep] + a @ (best - cen)
            gram = a@a.T
            gram.flat[::len(gram)+1] += .001
            e = -(np.linalg.solve(gram, b) @ a)
            if float(e@e) < (120*fb)**2:
                nxt = ball(best+e)
    rows["w"] = np.maximum(.90*rows["w"], w/max(1.e-40, float(w.max())))
    if len(rows) > cap:
        score = rows["w"] + .04/(1 + t - rows["t"].astype(np.int32))
        score[new] = 2.0
        keep = np.arange(len(rows)) != int(np.argmin(score))
        rows, Q = rows[keep], Q[keep]
    return _state(nxt, cen, best, (initial_f, fc, fb, since, stag, meta), rows, Q)
