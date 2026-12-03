"""Damped Gauss-Newton steps in local coordinates, using only saved observations."""

import numpy as np

from hss import (T, sq, sib, up, act, cadj, flip, moments, orthogonalize)


def tangent_action(U, V, C, du, dv, dc, S, R, Z):
    L = len(U)
    k, s = U[0].shape[-1], S[-1].shape[-1]
    dS = [None] * L
    for l in range(L - 1, -1, -1):
        b = len(V[l])
        dS[l] = T(dv[l]) @ S[l + 1].reshape(b, 2 * k, s)
        if l != L - 1:
            dS[l] += T(V[l]) @ dS[l + 1].reshape(b, 2 * k, s)
    dR = None
    for l in range(L):
        v = dc[l] @ Z[l] + C[l] @ sib(dS[l])
        if l:
            v += dR.reshape(-1, k, s)
        dR = U[l] @ v + du[l] @ R[l].reshape(-1, k, s)
    return (dR + dc[-1] @ S[-1].reshape(-1, 2 * k, s)).reshape(-1, s)


def tangent_adjoint(U, V, C, S, R, Z, res):
    L = len(U)
    k, s = U[0].shape[-1], res.shape[-1]
    gR = up(U, res)
    gC = cadj(S, gR, k, Z)
    gU = [gR[l + 1].reshape(-1, 2 * k, s) @ T(R[l].reshape(-1, k, s)) for l in range(L)]
    gS, gV = None, []
    for l in range(L):
        q = sib(T(C[l]) @ gR[l].reshape(-1, k, s))
        if l:
            q += gS.reshape(-1, k, s)
        gV.append(S[l + 1].reshape(-1, 2 * k, s) @ T(q))
        gS = V[l] @ q
    return gU, gV, gC


def one_step(layout, model, views, damp, iters, deadline):
    U, V, C = model
    L, k, sym = layout.L, layout.k, layout.symmetric
    F = U if sym else U + V
    H = moments(U, C)
    if sym:
        H = [2 * a for a in H]
    else:
        H += moments(V, flip(C))
    base = max(1e-100, sum(sq(c) for c in C[:-1]) / (2 ** L * k))
    R = [np.linalg.qr(a, mode='complete')[0][:, :, k:] for a in F]
    K = []
    for h in H:
        e, q = np.linalg.eigh(h)
        floor = 1e-3 * np.maximum(base, e[:, -1:])
        K.append((q * (1.0 / np.sqrt(np.maximum(e, floor)))[:, None, :]) @ T(q))
    cuts = np.cumsum([len(a) * k * k for a in F])

    def unpack(x):
        t = [a.reshape(-1, k, k) for a in np.split(x, cuts)[:-1]]
        d = [q @ a @ b for q, a, b in zip(R, t, K)]
        return d[:L], d[:L] if sym else d[L:], layout.uncore(x[cuts[-1]:])

    caches = []
    for x, y, rev in views:
        if rev and not sym:
            u, v, c = V, U, flip(C)
        else:
            u, v, c = U, V, C
        s = up(v, x)
        r, z = act(u, c, s, keep=True)
        caches.append((u, v, c, s, r, z, rev and not sym, y - r[-1]))

    def jvp(p):
        du, dv, dc = unpack(p)
        dt = flip(dc)
        return [tangent_action(u, v, c, dv if rev else du, du if rev else dv,
                               dt if rev else dc, s, r, z)
                for u, v, c, s, r, z, rev, _ in caches]

    def vjp(res):
        af = [np.zeros_like(a) for a in F]
        cc = [np.zeros_like(c) for c in C]
        for (u, v, c, s, r, z, rev, _), t in zip(caches, res):
            a, b, d = tangent_adjoint(u, v, c, s, r, z, t)
            if rev:
                a, b, d = b, a, flip(d)
            for l in range(L):
                af[l] += a[l]
                af[l if sym else L + l] += b[l]
                cc[l] += d[l]
            cc[-1] += d[-1]
        afv = [(T(r) @ a @ T(m)).ravel() for r, a, m in zip(R, af, K)]
        return np.concatenate(afv + [layout.core(cc)])

    residual = [a[-1] for a in caches]
    g = vjp(residual)
    delta = sq(g)
    anchor = max(delta, 1e-300)
    direction = g.copy()
    p = np.zeros_like(direction)
    for i in range(iters):
        if delta <= 1e-9 * anchor or deadline():
            break
        j = jvp(direction)
        d = sum(sq(t) for t in j) + damp * sq(direction)
        if d <= 1e-300:
            break
        a = delta / d
        p += a * direction
        g -= a * (vjp(j) + damp * direction)
        nextdelta = sq(g)
        direction = g + (nextdelta / delta) * direction
        delta = nextdelta

    du, dv, dc = unpack(p)
    basevalue = sum(sq(a[-1]) for a in caches)
    candidates = []
    for scale in (1.0, 0.58, 0.28):
        u = [a + scale * b for a, b in zip(U, du)]
        v = u if sym else [a + scale * b for a, b in zip(V, dv)]
        c = [a + scale * b for a, b in zip(C, dc)]
        ct = flip(c)
        value = sum(sq((act(v, ct, up(u, x)) if rev else act(u, c, up(v, x))) - y)
                    for x, y, rev in views)
        if value < basevalue:
            candidates.append(orthogonalize(u, v, c, sym))
        if deadline():
            break
    return candidates
