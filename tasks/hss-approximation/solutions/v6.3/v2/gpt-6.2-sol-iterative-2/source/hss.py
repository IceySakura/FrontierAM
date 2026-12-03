"""Matrix-free operations for a sibling-coupling HSS representation."""

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize


def T(a):
    return a.swapaxes(-2, -1)


def sib(a):
    return a.reshape((-1, 2) + a.shape[1:])[:, ::-1].reshape(a.shape)


def sq(x):
    a = x.ravel()
    return np.dot(a, a)


def orthoprobe(rng, n, m, s):
    a = rng.normal(size=(n // m, m, s))
    if s >= m:
        a = T(np.linalg.qr(T(a))[0]) * np.sqrt(s)
    return a.reshape(n, s)


def null_coeff(x):
    q, r = np.linalg.qr(T(x), mode='complete')
    m = x.shape[1]
    if x.shape[-1] < m:
        return q[:, :, m:], np.linalg.pinv(x, rcond=1e-12)
    tri = T(r[:, :m, :])
    rd = np.abs(np.diagonal(tri, axis1=-2, axis2=-1))
    good = np.min(rd, axis=1) > 1e-11 * np.maximum(np.max(rd, axis=1), 1e-300)
    inv = np.empty((len(x), x.shape[-1], m))
    if np.any(good):
        ri = solve(tri[good], np.broadcast_to(np.eye(m), (int(good.sum()), m, m)))
        inv[good] = q[good, :, :m] @ ri
    if not np.all(good):
        inv[~good] = np.linalg.pinv(x[~good], rcond=1e-12)
    return q[:, :, m:], inv


def bases(y, x, k):
    z, p = null_coeff(x)
    return np.linalg.svd(y @ z, full_matrices=True)[0][:, :, :k], p


def init_reuse(x, y, w, z, L, k, symmetric):
    """Estimate nested spaces from diagonal-nullified, compressed sketches."""
    U, V = [None] * L, [None] * L
    m = 2 * k
    for l in range(L - 1, -1, -1):
        xn, yn = x.reshape(-1, m, x.shape[1]), y.reshape(-1, m, y.shape[1])
        u, px = bases(yn, xn, k)
        if symmetric:
            v, zn, pw, wn = u, yn, px, xn
        else:
            wn, zn = w.reshape(-1, m, w.shape[1]), z.reshape(-1, m, z.shape[1])
            v, pw = bases(zn, wn, k)
        U[l], V[l] = u, v
        if l == 0:
            break
        xv, wu = T(v) @ xn, T(u) @ wn
        dt = (zn - v @ (T(v) @ zn)) @ pw
        dy = T(u) @ T(dt)
        x = xv.reshape(-1, x.shape[1])
        y = (T(u) @ yn - dy @ xn).reshape(-1, y.shape[1])
        if not symmetric:
            d = (yn - u @ (T(u) @ yn)) @ px
            w = wu.reshape(-1, w.shape[1])
            z = (T(v) @ zn - T(v) @ T(d) @ wn).reshape(-1, z.shape[1])
    return U, V


class Layout:
    def __init__(self, L, k, symmetric):
        self.L, self.k, self.symmetric = L, k, symmetric
        self.cd = [(1 << l, k, k) for l in range(1, L + 1)] + [
            (1 << L, 2 * k, 2 * k)]
        self.uv = [(1 << l, 2 * k, k) for l in range(1, L + 1)]

    def uncore(self, vec):
        out = []
        p = 0
        for shape in self.cd:
            n = int(np.prod(shape))
            out.append(vec[p:p + n].reshape(shape))
            p += n
        if self.symmetric:
            for l in range(self.L):
                out[l] = (out[l] + T(sib(out[l]))) * 0.5
            out[-1] = (out[-1] + T(out[-1])) * 0.5
        return out

    def core(self, C):
        vec = np.concatenate([a.ravel() for a in C])
        if self.symmetric:
            vec = np.concatenate([a.ravel() for a in self.uncore(vec)])
        return vec


def up(ops, x):
    S = [None] * (len(ops) + 1)
    S[-1] = x
    s = x.shape[1]
    for l in range(len(ops) - 1, -1, -1):
        b, m, k = ops[l].shape
        S[l] = (T(ops[l]) @ S[l + 1].reshape(b, m, s)).reshape(b * k, s)
    return S


def act(U, C, S, keep=False):
    """Apply with the input already projected up the V tree."""
    L = len(U)
    s = S[-1].shape[1]
    k = U[-1].shape[2]
    R, Z = [None] * (L + 1), []
    for l in range(L):
        js = sib(S[l].reshape(-1, k, s))
        if keep:
            Z.append(js)
        v = (C[l] @ js).reshape(-1, s)
        R[l] = v if l == 0 else R[l] + v
        R[l + 1] = (U[l] @ R[l].reshape(-1, k, s)).reshape(-1, s)
    R[-1] += (C[-1] @ S[-1].reshape(-1, 2 * k, s)).reshape(-1, s)
    return (R, Z) if keep else R[-1]


def cadj(S, R, k, Z=None):
    a, b = S[-1].shape[1], R[-1].shape[1]
    assert a == b
    c = []
    for l in range(len(S) - 1):
        js = sib(S[l].reshape(-1, k, a)) if Z is None else Z[l]
        c.append(R[l].reshape(-1, k, a) @ T(js))
    c.append(R[-1].reshape(-1, 2 * k, a) @ T(S[-1].reshape(-1, 2 * k, a)))
    return c


def flip(C):
    return [T(sib(c)) for c in C[:-1]] + [T(C[-1])]


def grad_side(U, V, C, x, y):
    S = up(V, x)
    R, Z = act(U, C, S, keep=True)
    R[-1] -= y
    value = sq(R[-1])
    gR = up(U, R[-1])
    k, s = U[-1].shape[2], x.shape[1]
    gC = cadj(S, gR, k, Z)
    gU = [gR[l + 1].reshape(-1, 2 * k, s) @ T(R[l].reshape(-1, k, s))
          for l in range(len(U))]
    gS, gV = None, []
    for l in range(len(U)):
        q = sib(T(C[l]) @ gR[l].reshape(-1, k, s))
        if l > 0:
            q += gS.reshape(-1, k, s)
        gV.append(S[l + 1].reshape(-1, 2 * k, s) @ T(q))
        gS = V[l] @ q
    return value, gU, gV, gC


def fit_core(layout, U, V, views, iters=40, start=None, ridge=0.0):
    proj = [(up(U if rev else V, x), y, rev) for x, y, rev in views]
    k = layout.k

    def adj(obs):
        total = [np.zeros(s) for s in layout.cd]
        for (s, _, rev), y in zip(proj, obs):
            d = cadj(s, up(V if rev else U, y), k)
            if rev:
                d = flip(d)
            for acc, x in zip(total, d):
                acc += x
        return layout.core(total)

    def fwd(vec):
        c = layout.uncore(vec)
        ct = flip(c)
        return [act(V if rev else U, ct if rev else c, s) for s, _, rev in proj]

    vec = (np.zeros(sum(int(np.prod(s)) for s in layout.cd)) if start is None
           else layout.core(start))
    prior = vec.copy()
    rhs = [y for _, y, _ in proj]
    res = [y - t for y, t in zip(rhs, fwd(vec))]
    g = adj(res)
    delta = sq(g)
    direction = g.copy()
    delta0 = max(1e-300, delta)
    for j in range(iters):
        if delta <= 1e-15 * delta0:
            break
        p = fwd(direction)
        dn = sum(sq(a) for a in p) + ridge * sq(direction)
        if dn <= 1e-300:
            break
        step = delta / dn
        vec += step * direction
        for a, b in zip(res, p):
            a -= step * b
        g = adj(res)
        if ridge:
            g -= ridge * (vec - prior)
        delta1 = sq(g)
        direction = g + (delta1 / delta) * direction
        delta = delta1
    return layout.uncore(vec)


def moments(F, C):
    """Gramians of exterior interactions in the current row basis."""
    H = []
    for l, c in enumerate(C[:-1]):
        m = c @ T(c)
        if l:
            f = F[l - 1].reshape(len(H[-1]), 2, c.shape[1], c.shape[1])
            m += (f @ H[-1][:, None] @ T(f)).reshape(m.shape)
        H.append(m)
    return H


def fit_bases(layout, U, V, C, views, iters, deadline=None, valid=None,
              ridge=0.0, energy_floor=0.04, proxy=None, proxy_weight=1.0):
    """Joint local fit, using charts for the block Grassmann coordinates."""
    L, k, sym = layout.L, layout.k, layout.symmetric
    f0 = U if sym else U + V
    H = moments(U, C)
    if not sym:
        H += moments(V, flip(C))
    small = max(sum(sq(c) for c in C[:-1]) / (2 ** L * k), 1e-100)
    scale = []
    rem = []
    for f, h in zip(f0, H):
        q = np.linalg.qr(f, mode='complete')[0]
        rem.append(q[:, :, k:])
        eig, p = np.linalg.eigh(h)
        floor = (energy_floor ** 2) * np.maximum(small, eig[:, -1:])
        scale.append((p * (1 / np.sqrt(np.maximum(eig, floor)))[:, None, :]) @ T(p))
    dims = [len(f) * k * k for f in f0]
    splits = np.cumsum(dims)
    c_ref = layout.core(C)
    p0 = np.zeros(splits[-1] + len(c_ref))
    best, bestvalue = p0.copy(), np.inf
    denom = max(1e-100, sum(sq(y) for _, y, _ in views) - sum(sq(c) for c in C[-1:]))
    # Inputs have been globally normalized so this is an objective scale, not a penalty.
    scaling = max(1e-32, min(1.0, small * len(C[-1]) / denom))

    def unpack(p):
        h = [x.reshape(-1, k, k) for x in np.split(p, splits)[:-1]]
        F = [f + r @ a @ t for f, r, a, t in zip(f0, rem, h, scale)]
        return F[:L], F[:L] if sym else F[L:], layout.uncore(p[splits[-1]:] + c_ref)

    def fn(p):
        f, g, c = unpack(p)
        at = [np.zeros_like(a) for a in f0]
        bt = [np.zeros_like(a) for a in c]
        v = 0.0
        for x, y, rev in views:
            if rev and not sym:
                u, a, b, d = grad_side(g, f, flip(c), x, y)
                a, b, d = b, a, flip(d)
            else:
                u, a, b, d = grad_side(f, g, c, x, y)
            v += u
            for j in range(L):
                at[j] += a[j]
                at[j if sym else L + j] += b[j]
                bt[j] += d[j]
            bt[-1] += d[-1]
        if proxy is not None:
            value, a, b, d = overlap_loss(f, g, c, *proxy)
            v += value * proxy_weight
            for j in range(L):
                at[j] += a[j] * proxy_weight
                at[j if sym else L + j] += b[j] * proxy_weight
                bt[j] += d[j] * proxy_weight
            bt[-1] += d[-1] * proxy_weight
        af = [T(r) @ a @ T(t) for r, a, t in zip(rem, at, scale)]
        grad = 2.0 * np.concatenate([a.ravel() for a in af] + [layout.core(bt)])
        if ridge:
            v += ridge * sq(p)
            grad += 2 * ridge * p
        return v / scaling, grad / scaling

    def evaluate(p):
        f, g, c = unpack(p)
        if callable(valid):
            return valid((f, g, c))
        return sum(sq(act(f, c, up(g, x)) - y) if not rev else
                   sq(act(g, flip(c), up(f, x)) - y) for x, y, rev in valid)

    def callback(p):
        nonlocal best, bestvalue
        if valid is not None:
            e = evaluate(p)
            if e < bestvalue:
                best, bestvalue = p.copy(), e
        else:
            best = p.copy()
        if deadline is not None and deadline():
            raise StopIteration

    callback(p0)
    try:
        opt = minimize(fn, p0, jac=True, method='L-BFGS-B', callback=callback,
                       options={'maxiter': iters, 'ftol': 1e-11, 'gtol': 1e-10, 'maxcor': 8})
        if valid is None and np.isfinite(opt.fun):
            best = opt.x
    except StopIteration:
        pass
    return unpack(best)


def orthogonalize(U, V, C, symmetric=False):
    def side(F):
        fresh, r = [None] * len(F), [None] * len(F)
        for l in range(len(F) - 1, -1, -1):
            f = F[l]
            if l < len(F) - 1:
                f = (r[l + 1] @ f.reshape(-1, f.shape[2], f.shape[2])).reshape(f.shape)
            fresh[l], r[l] = np.linalg.qr(f)
        return fresh, r
    u, ru = side(U)
    v, rv = (u, ru) if symmetric else side(V)
    c = [a @ z @ T(sib(b)) for a, z, b in zip(ru, C[:-1], rv)] + [C[-1]]
    return u, v, c


def factors(U, V, C):
    k = U[0].shape[-1]
    D = []
    for c in C[:-1]:
        a = np.zeros((len(c) // 2, 2 * k, 2 * k))
        a[:, :k, k:] = c[::2]
        a[:, k:, :k] = c[1::2]
        D.append(a)
    return D[0][0], U, V, D[1:] + C[-1:]


def dense(U, V, C):
    D0, _, _, D = factors(U, V, C)
    a = D0
    for u, v, d in zip(U, V, D):
        b, m, k = u.shape
        a = ((u @ a.reshape(b, k, b * k)).reshape(b * m, b, k).transpose(1, 0, 2)
             @ T(v)).transpose(1, 0, 2).reshape(b * m, b * m)
        j = np.arange(b)[:, None] * m + np.arange(m)[None, :]
        a[j[:, :, None], j[:, None, :]] += d
    return a


def greedy(A, L, k, symmetric, outside_weights=None):
    """Explicit bottom-up initialization, retaining complete leaf diagonals."""
    m = 2 * k
    U, V, C = [None] * L, [None] * L, [None] * (L + 1)
    a = A.copy()
    for l in range(L - 1, -1, -1):
        b, n = 2 ** (l + 1), a.shape[0]
        j = np.arange(b)[:, None] * m + np.arange(m)
        if l == L - 1:
            C[-1] = a[j[:, :, None], j[:, None, :]].copy()
        a[j[:, :, None], j[:, None, :]] = 0.0
        if outside_weights is not None:
            # The unweighted matrix is kept for evaluating the couplings.
            bi = np.arange(b)
            xor = (bi[:, None] ^ bi[None, :])
            ancestor = np.maximum(0, np.floor(np.log2(np.maximum(xor, 1))).astype(int))
            weighted = a.reshape(b,m,b,m) * np.asarray(outside_weights)[ancestor][:,None,:,None]
            au = weighted.reshape(b, m, n)
        else:
            au = a.reshape(b, m, n)
        u = np.linalg.eigh(au @ T(au))[1][:, :, -k:]
        if symmetric:
            v = u
        else:
            av = (a.T if outside_weights is None else weighted.reshape(n,n).T).reshape(b, m, n)
            v = np.linalg.eigh(av @ T(av))[1][:, :, -k:]
        a = (T(u) @ a.reshape(b, m, n)).reshape(b * k, b, m).transpose(1, 0, 2)
        a = (a @ v).transpose(1, 0, 2).reshape(b * k, b * k)
        t = np.arange(b)[:, None] * k + np.arange(k)
        C[l] = a[t[:, :, None], sib(t)[:, None, :]].copy()
        U[l], V[l] = u, v
    return U, V, C


def fixed_projection(A, U, V):
    """Exact Frobenius projection to the sibling cores at fixed orthogonal bases."""
    a = A
    L, k = len(U), U[0].shape[-1]
    C = [None] * (L + 1)
    for l in reversed(range(L)):
        b, m, _ = U[l].shape
        n = b * m
        if l == L - 1:
            j = np.arange(b)[:, None] * m + np.arange(m)
            C[-1] = a[j[:, :, None], j[:, None, :]].copy()
        a = (T(U[l]) @ a.reshape(b, m, n)).reshape(b*k, b, m).transpose(1, 0, 2)
        a = (a @ V[l]).transpose(1, 0, 2).reshape(b*k, b*k)
        jr = np.arange(b)[:, None] * k + np.arange(k)
        C[l] = a[jr[:, :, None], sib(jr)[:, None, :]].copy()
    return C


def expand_proxy(U, V, C, k):
    """Split every wide leaf in two, with full identity bases on the new leaves."""
    d = C[-1]
    m = 2 * k
    v = np.broadcast_to(np.eye(m), (2 * len(d), m, m))
    cc = np.stack((d[:, :m, m:], d[:, m:, :m]), axis=1).reshape(-1, m, m)
    dd = np.stack((d[:, :m, :m], d[:, m:, m:]), axis=1).reshape(-1, m, m)
    return U + [v], V + [v], C[:-1] + [cc, dd]


def embed_wide(U, V, C, A, B):
    """Embed the thin model exactly in a rank-doubled tree, adding sketch directions."""
    L, k = len(U), U[-1].shape[-1]
    r = 2 * k

    def enrich(F, H):
        wide, overlap = [None] * (L - 1), None
        for l in range(L - 2, -1, -1):
            nb = len(F[l])
            if l == L - 2:
                thin = (F[-1] @ F[l].reshape(-1, k, k)).reshape(nb, 2 * r, k)
                prior = H[l]
            else:
                temp = np.zeros((nb, 2, r, k))
                temp[:, :, :k, :] = F[l].reshape(nb, 2, k, k)
                thin = temp.reshape(nb, 2 * r, k)
                prior = (overlap @ H[l].reshape(-1, r, r)).reshape(nb, 2 * r, r)
            rem = np.linalg.qr(thin, mode='complete')[0][:, :, k:]
            q = np.linalg.svd(T(rem) @ prior, full_matrices=False)[0][:, :, :k]
            wide[l] = np.concatenate((thin, rem @ q), axis=-1)
            overlap = T(wide[l]) @ prior
        return wide

    a = enrich(U, A)
    b = a if U is V else enrich(V, B)
    cc = []
    for c in C[:-2]:
        m = np.zeros((len(c), r, r))
        m[:, :k, :k] = c
        cc.append(m)
    d = np.empty((len(C[-1]) // 2, 2 * r, 2 * r))
    d[:, :r, :r], d[:, r:, r:] = C[-1][::2], C[-1][1::2]
    off = U[-1] @ C[-2] @ T(sib(V[-1]))
    d[:, :r, r:], d[:, r:, :r] = off[::2], off[1::2]
    return a, b, cc + [d]


def overlaps(F, P):
    L = len(F)
    G, M, gf, mp = [None] * L, [None] * L, [None] * L, [None] * L
    for l in range(L - 1, -1, -1):
        a, b = F[l], P[l]
        k, r = a.shape[-1], b.shape[-1]
        if l == L - 1:
            gf[l], mp[l] = a, b
        else:
            r_next = P[l + 1].shape[-1]
            gf[l] = (G[l + 1] @ a.reshape(-1, k, k)).reshape(a.shape)
            mp[l] = (M[l + 1] @ b.reshape(-1, r_next, r)).reshape(a.shape[0], 2 * k, r)
        G[l], M[l] = T(a) @ gf[l], T(a) @ mp[l]
    return G, M, gf, mp


def overlap_adj(F, P, dG, dM, gf, mp):
    g = []
    for l, (a, b) in enumerate(zip(F, P)):
        v = dG[l]
        w = dM[l]
        g.append(gf[l] @ (v + T(v)) + mp[l] @ T(w))
        if l + 1 < len(F):
            k, r = a.shape[-1], b.shape[-1]
            r_next = P[l + 1].shape[-1]
            aa = a.reshape(-1, 2, k, k)
            bb = b.reshape(-1, 2, r_next, r)
            dG[l + 1] += (aa @ v[:, None] @ T(aa)).reshape(-1, k, k)
            dM[l + 1] += (aa @ w[:, None] @ T(bb)).reshape(-1, k, r_next)
    return g


def overlap_loss(U, V, C, P, Q, S):
    """Frobenius loss against an orthonormal HSS proxy, and half its gradient."""
    G, M, gu, mu = overlaps(U, P)
    H, N, gv, mv = overlaps(V, Q)
    gG, gM, gH, gN, gc = [], [], [], [], []
    v = 0.
    for g, m, h, n, c, s in zip(G, M, H, N, C[:-1], S[:-1]):
        hs, ns = sib(h), sib(n)
        b = g @ c @ hs
        t = m @ s @ T(ns)
        v += np.sum(c * (b - 2. * t)) + sq(s)
        gc.append(b - t)
        gG.append(0.5 * c @ hs @ T(c))
        gH.append(sib(0.5 * T(c) @ g @ c))
        gM.append(-c @ ns @ T(s))
        gN.append(sib(-T(c) @ m @ s))
    delta = C[-1] - S[-1]
    gc.append(delta)
    return (v + sq(delta), overlap_adj(U, P, gG, gM, gu, mu),
            overlap_adj(V, Q, gH, gN, gv, mv), gc)


def frob_distance(model, orthogonal_reference):
    U, V, C = model
    P, Q, S = orthogonal_reference
    G, M, _, _ = overlaps(U, P)
    H, N, _, _ = overlaps(V, Q)
    f = sq(C[-1] - S[-1])
    for g, m, h, n, c, s in zip(G, M, H, N, C[:-1], S[:-1]):
        f += np.sum(c * (g @ c @ sib(h) - 2 * (m @ s @ T(sib(n))))) + sq(s)
    return max(float(f), 0.0)
