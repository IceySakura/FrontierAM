"""Locally orthogonal and adaptive multiscale test matrices."""

import numpy as np

from hss import (orthoprobe, T, sq, init_reuse, up, act, dense, Layout,
                 fit_core, sib)


def neighbor_probe(rng, n, m, s, band=3):
    """Every window of consecutive blocks has mutually orthogonal test rows."""
    nb = n // m
    band = min(band, max(0, (s - max(2, m // 2)) // m - 1))
    if band == 0:
        return orthoprobe(rng, n, m, s)
    q = np.empty((nb, m, s))
    for i in range(nb):
        g = rng.normal(size=(s, m))
        prev = q[max(0, i - band):i].reshape(-1, s)
        # One re-projection suppresses roundoff when s is close to the window size.
        g -= prev.T @ (prev @ g)
        g -= prev.T @ (prev @ g)
        q[i] = np.linalg.qr(g)[0].T
    return q.reshape(n, s) * np.sqrt(s)


def lift(factors, x):
    for a in factors:
        b, m, k = a.shape
        x = (a @ x.reshape(b, k, x.shape[1])).reshape(b * m, x.shape[1])
    return x


def querying_siblings(rng, c, symmetric, nx, nw):
    """Reserve a few forward columns for a measured sibling residual update."""
    n, k, L = c.N, c.k, c.L
    r = k if symmetric else max(1, min(k, (nx + nw - 7 * k) // 2))
    if not symmetric and nx - 2 * r < 3 * k:
        r = max(0, (nx - 3 * k) // 2)
    if nx < 2 * r + 3 * k:
        r = 0
    x = neighbor_probe(rng, n, 2 * k, nx - 2 * r, 3 if symmetric else 1)
    y = c.matvec(x)
    if symmetric:
        w, z = x, y
    else:
        w = neighbor_probe(rng, n, 2 * k, nw, 1)
        z = c.rmatvec(w)
    if r == 0:
        return x, y, w, z, None
    U, V = init_reuse(x, y, w, z, L, k, symmetric)
    p = 1 / np.sqrt(nx + (0 if symmetric else nw))
    views = [(x * p, y * p, False)]
    if not symmetric:
        views.append((w * p, z * p, True))
    C = fit_core(Layout(L, k, symmetric), U, V, views, 20)
    hits = np.array([sq(a) for a in C[:-1]])
    # Choose a level by signal strength with a preference for low contention.
    weights = .80 ** np.arange(L)
    if hits[0] > 0.13 * hits.sum():
        lev = 0
    else:
        lev = int(np.argmax(hits * weights))
    b = 2 << lev
    R = np.linalg.qr(rng.normal(size=(b, k, r)))[0]
    tag = np.zeros((b, k, 2 * r))
    tag[::2, :, :r], tag[1::2, :, r:] = R[::2], R[1::2]
    q = lift(V[lev:], tag.reshape(b*k, 2*r))
    ya = c.matvec(q)
    ey = ya - act(U, C, up(V, q))
    mm = n // b
    blk = ey.reshape(b, mm, 2 * r)
    e = np.empty((b, mm, r))
    e[::2], e[1::2] = blk[::2, :, r:], blk[1::2, :, :r]
    full = dense(U, V, C)
    v = lift(V[lev:], R.reshape(b * k, r)).reshape(b, mm, r)
    j = (np.arange(b)[:, None] * mm + np.arange(mm))
    gain = 1.0 if lev == 0 else 0.60
    full[j[:, :, None], sib(j)[:, None, :]] += gain * e @ T(sib(v))
    if symmetric:
        full = 0.5 * (full + full.T)
    scale = np.sqrt(3.2 * k)
    x, y = np.column_stack((x, scale * q)), np.column_stack((y, scale * ya))
    if symmetric:
        w, z = x, y
    return x, y, w, z, full


def detail_probes(rng, ops, budget, quality):
    """Probe an orthogonal detail decomposition, with independently tagged nodes."""
    L = len(ops)
    k = ops[-1].shape[-1]
    if budget < 2 * k:
        return []
    out = []
    eye = np.eye(2 * k)
    if budget >= 2 * k:
        out.append((np.sqrt(quality) * lift(ops, eye), -1, None))
        budget -= 2 * k
    # Finest levels have many parameters. Coarse levels are still sampled when possible.
    detail = [np.linalg.qr(a, mode='complete')[0][:, :, k:] for a in ops]
    for l in reversed(range(L)):
        if budget < k:
            break
        sign = rng.choice(np.array([-1.0, 1.0]), size=(len(ops[l]), 1, k))
        X = (detail[l] * sign).reshape(-1, k)
        out.append((np.sqrt(quality) * lift(ops[l + 1:], X), l, sign[:, 0]))
        budget -= k
    return out


def querying_wavelets(rng, c, symmetric, nx, nw):
    """Broad first view, followed by leveled detail probes and optional broad remainder."""
    n, k, L = c.N, c.k, c.L
    ax = min(nx, (L + 6) * k if symmetric else max(5 * k, nx - (L + 2) * k))
    x = neighbor_probe(rng, n, 2 * k, ax, 3 if symmetric else 1)
    y = c.matvec(x)
    if symmetric:
        w, z = x, y
    else:
        aw = min(nw, max(5 * k, nw - (L + 2) * k))
        w = neighbor_probe(rng, n, 2 * k, aw, 1)
        z = c.rmatvec(w)
    U, V = init_reuse(x, y, w, z, L, k, symmetric)

    def extra(F, q, probe):
        quality = 2.6 * k
        details = detail_probes(rng, F, q, quality)
        out = [a for a, _, _ in details]
        left = q - sum(a.shape[1] for a in out)
        if left:
            out.append(orthoprobe(rng, n, 4 * k if left >= 4 * k else 2 * k, left))
        X = np.column_stack(out) if out else np.empty((n, 0))
        Y = probe(X)
        ix = 0
        decoded = []
        for Xj, l, sign in details:
            s = Xj.shape[1]
            decoded.append((Y[:, ix:ix+s] / np.sqrt(quality), l, sign))
            ix += s
        return X, Y, decoded

    xx, yy, f = extra(V, nx - ax, c.matvec)
    x, y = np.column_stack((x, xx)), np.column_stack((y, yy))
    if symmetric:
        return x, y, x, y, (U, V), (f, f)
    ww, zz, bt = extra(U, nw - aw, c.rmatvec)
    return x, y, np.column_stack((w, ww)), np.column_stack((z, zz)), (U, V), (f, bt)


def analysis_wave(F, Q, x):
    c = [None] * len(F)
    for l in range(len(F) - 1, -1, -1):
        b, m, k = F[l].shape
        a = x.reshape(b, m, x.shape[1])
        c[l] = (T(Q[l]) @ a).reshape(b * k, x.shape[1])
        x = (T(F[l]) @ a).reshape(b * k, x.shape[1])
    return np.row_stack([x] + c)


def synthesis_wave(F, Q, x):
    k = F[0].shape[-1]
    s = x.shape[-1]
    a = x[:2 * k]
    for f, w in zip(F, Q):
        b = len(f)
        start = b * k
        a = (f @ a.reshape(b, k, s) + w @ x[start:2 * start].reshape(b, k, s)).reshape(2 * start, s)
    return a


def decode_wavelets(U, V, Fwd, Rev, model, nscale, symmetric):
    """Denoised comparability blocks in the two orthogonal detail frames."""
    k, L = U[0].shape[-1], len(U)
    Qu = [np.linalg.qr(a, mode='complete')[0][:, :, k:] for a in U]
    Qv = Qu if symmetric else [np.linalg.qr(a, mode='complete')[0][:, :, k:] for a in V]
    M = analysis_wave(U, Qu, analysis_wave(V, Qv, model.T).T)
    delta = np.zeros_like(M)
    count = np.zeros(M.shape, dtype=np.int8)

    def accumulate(F, Q, Data, M, target, hits):
        for y, l, signs in Data:
            g = analysis_wave(F, Q, y) / nscale
            if l < 0:
                target[:, :2*k] += g - M[:, :2*k]
                hits[:, :2*k] += 1
                continue
            for d in range(l, L):
                b = len(F[d])
                a = np.arange(b) >> (d - l)
                ir = (b*k + np.arange(b*k)).reshape(b, k)
                jc = (len(F[l]) + a)[:, None] * k + np.arange(k)
                ai, aj = ir[:, :, None], jc[:, None, :]
                est = g[b*k:2*b*k].reshape(b, k, k) * signs[a, None, :]
                target[ai, aj] += est - M[ai, aj]
                hits[ai, aj] += 1
    accumulate(U, Qu, Fwd, M, delta, count)
    accumulate(V, Qv, Rev, M.T, delta.T, count.T)
    restored = M + 0.72 * (delta / np.maximum(count, 1))
    A = synthesis_wave(U, Qu, synthesis_wave(V, Qv, restored.T).T)
    return 0.5 * (A + A.T) if symmetric else A
