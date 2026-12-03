"""Manifold-coordinate refinement of a telescoping matrix against sketches."""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize


def tr(a):
    return a.swapaxes(-1, -2)


def swap(a):
    return a.reshape(-1, 2, *a.shape[1:])[:, ::-1].reshape(a.shape)


def prediction(u, v, c, x):
    """Return Bx and the intermediates of the upward/downward sweeps."""
    x_levels = []
    for b in reversed(v):
        x = x.reshape(b.shape[0], b.shape[1], -1)
        x_levels.append(x)
        x = tr(b) @ x
    x_levels = [x] + x_levels[::-1]

    r_levels = []
    out = None
    for a, z, h in zip(u, x_levels, c):
        # At the next level, two compressed child inputs are one full parent.
        r = h @ swap(z.reshape(h.shape[0], h.shape[1], -1))
        if out is not None:
            r += out.reshape(r.shape)
        r_levels.append(r)
        out = a @ r
    out = out + c[-1] @ x_levels[-1]
    return out, x_levels, r_levels


def call(u, v, c, x, y, weight):
    out, xs, rs = prediction(u, v, c, x)
    error = out - y.reshape(out.shape)
    val = weight * np.vdot(error, error) / 2
    r = weight * error
    dc = [r @ tr(xs[-1])]
    du = []
    dx = []
    for i in reversed(range(len(u))):
        du.append(r @ tr(rs[i]))
        p = tr(u[i]) @ r
        xx = xs[i].reshape(p.shape[0], p.shape[1], -1)
        dc.append(p @ tr(swap(xx)))
        dx.append(swap(tr(c[i]) @ p))
        r = p
        if i:
            r = r.reshape(rs[i-1].shape[0], -1, r.shape[-1])
    dv = []
    old = None
    for b, pp, xx in zip(v, dx[::-1], xs[1:]):
        if old is not None:
            pp = pp + old.reshape(pp.shape)
        dv.append(xx @ tr(pp))
        old = b @ pp
    return val, du[::-1], dv, dc[::-1]


def flatten(xs):
    return np.concatenate([x.reshape(-1) for x in xs])


def opposite(c):
    return [tr(swap(z)) for z in c[:-1]] + [tr(c[-1])]


def symmetric(c):
    return [0.5*(a+b) for a, b in zip(c, opposite(c))]


def refine(u, v, c, x, f, t, g, sym, iterations, regularization, deadline,
           basis_penalty=0.0):
    """Optimize Grassmann charts U + U_perp H, with weighted least squares."""
    if time.monotonic() >= deadline:
        return u, v, c
    depth = len(u)

    def orth_complement(bases):
        return [np.linalg.qr(a, mode="complete")[0][:, :, a.shape[-1]:] for a in bases]

    up = orth_complement(u)
    vp = up if sym else orth_complement(v)
    _, _, rf = prediction(u, v, c, x)
    if sym:
        rr = rf
    else:
        _, _, rr = prediction(v, u, opposite(c), t)
    wf = 1 / max(x.shape[1], 1)
    wr = 0 if sym else 1 / max(t.shape[1], 1)

    def scales(rs, width):
        vals = [np.sqrt(np.sum(r*r, axis=2, keepdims=True)/width) for r in rs]
        avg = np.sqrt(sum(np.sum(z*z) for z in vals) / sum(z.size for z in vals))
        return [1 / np.maximum(tr(z), max(0.12*avg, 1e-30)) for z in vals]

    su, sv = scales(rf, x.shape[1]), scales(rr, t.shape[1])
    chart = [np.zeros_like(a[:, :a.shape[-1], :]) for a in u]
    initial = chart + ([] if sym else [z.copy() for z in chart]) + c
    shapes = [a.shape for a in initial]
    splits = np.cumsum([a.size for a in initial])[:-1]
    base = flatten(initial)
    edge = int(splits[(1 if sym else 2)*depth-1])
    penalty = np.full(base.shape, regularization)
    penalty[:edge] = regularization + basis_penalty
    bestscore = np.inf
    best = base.copy()

    def unpack(z):
        parts = [q.reshape(s) for q, s in zip(np.split(z, splits), shapes)]
        us = [a + p @ (h * s) for a, p, s, h in zip(u, up, su, parts[:depth])]
        if sym:
            vs = us
            cs = symmetric(parts[depth:])
        else:
            vs = [b + p @ (h * s) for b, p, s, h in zip(v, vp, sv, parts[depth:2*depth])]
            cs = parts[2*depth:]
        return us, vs, cs

    def fg(z):
        nonlocal bestscore, best
        if time.monotonic() > deadline:
            raise TimeoutError
        us, vs, cs = unpack(z)
        value, du, dv, dc = call(us, vs, cs, x, f, wf)
        if sym:
            dz = [tr(p) @ (a + b) * s for p, a, b, s in zip(up, du, dv, su)] + symmetric(dc)
        else:
            val2, dv2, du2, dc2 = call(vs, us, opposite(cs), t, g, wr)
            value += val2
            dz = [tr(p) @ (a + b) * s for p, a, b, s in zip(up, du, du2, su)]
            dz += [tr(p) @ (a + b) * s for p, a, b, s in zip(vp, dv, dv2, sv)]
            dz += [a+b for a,b in zip(dc, opposite(dc2))]
        w = z - base
        value += np.vdot(w, w*penalty) / 2
        if value < bestscore:
            bestscore, best = value, z.copy()
        return float(value), flatten(dz) + penalty*w

    try:
        minimize(fg, base, method="L-BFGS-B", jac=True,
                 options={"maxiter": iterations, "ftol": 1e-11, "gtol": 1e-11,
                          "maxcor": 9, "maxls": 16})
    except TimeoutError:
        pass
    return unpack(best)
