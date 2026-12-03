"""Nested orthonormal bases with disjoint leaf and sibling coupling blocks."""

from __future__ import annotations

import numpy as np


def t(a):
    return a.swapaxes(-2, -1)


def siblings(a):
    return a.reshape(-1, 2, *a.shape[1:])[:, ::-1].reshape(a.shape)


def whitened(rng, n, m, s):
    """Independent Haar row frames in each leaf, scaled to Gaussian variance."""
    if s < m:
        return rng.standard_normal((n, s))
    a = rng.standard_normal((n // m, s, m))
    return (t(np.linalg.qr(a, mode='reduced')[0]) * np.sqrt(s)).reshape(n, s)


def basis(a, r):
    return np.linalg.svd(a, full_matrices=True)[0][..., :r].copy(order='C')


def sym(a):
    return (a + t(a)) * 0.5


def reuse(x, y, w, z, depth, k, rank, symmetric):
    """Bottom-up block nullification; remove only estimated diagonal fringes."""
    s, p = x.shape[1], w.shape[1]
    us, vs = [None] * depth, [None] * depth
    m = 2 * k
    for lev in range(depth - 1, -1, -1):
        count = 2 << lev
        x, y = x.reshape(count, m, s), y.reshape(count, m, s)
        w, z = w.reshape(count, m, p), z.reshape(count, m, p)
        r = min(m, rank)
        if r == m:
            us[lev] = vs[lev] = np.broadcast_to(np.eye(m), (count, m, m)).copy()
        else:
            wx = np.linalg.svd(t(x), full_matrices=True)
            u = basis(y @ wx[0][..., m:], r)
            if symmetric:
                v = u
                ww = wx
            else:
                ww = np.linalg.svd(t(w), full_matrices=True)
                v = basis(z @ ww[0][..., m:], r)
            us[lev], vs[lev] = u, v
            x_next, w_next = t(v) @ x, t(u) @ w
            # Projected equations need only the two discarded diagonal fringes.
            ix = (wx[0][..., :m] / wx[1][:, None, :].clip(1e-10)) @ wx[2]
            iw = ix if symmetric else (ww[0][..., :m] / ww[1][:, None, :].clip(1e-10)) @ ww[2]
            x_perp, w_perp = x - v @ x_next, w - u @ w_next
            y_next = t(u) @ y - t(z @ iw @ u) @ x_perp
            z_next = y_next if symmetric else t(v) @ z - t(y @ ix @ v) @ w_perp
            x, y, w, z = x_next, y_next, w_next, z_next
        m = 2 * r
    return us, vs


def reduce_tree(bases, x):
    s = x.shape[-1]
    a = [None] * len(bases)
    for lev in range(len(bases) - 1, -1, -1):
        u = bases[lev]
        x = t(u) @ x.reshape(u.shape[0], u.shape[1], s)
        a[lev] = x
    return a


def expand_tree(bases, blocks, leaf):
    s = leaf.shape[-1]
    h = blocks[0]
    for lev, u in enumerate(bases):
        h = u @ h
        if lev + 1 < len(bases):
            h = h.reshape(blocks[lev + 1].shape) + blocks[lev + 1]
    return (h + leaf).reshape(-1, s)


class CouplingFit:
    def __init__(self, u, v, x, w, symmetric):
        self.u, self.v, self.sym = u, v, symmetric
        n, s = x.shape
        m = u[-1].shape[1]
        self.x = reduce_tree(v, x)
        self.w = self.x if symmetric else reduce_tree(u, w)
        self.xs = [siblings(b) for b in self.x]
        self.ws = self.xs if symmetric else [siblings(b) for b in self.w]
        self.xd = x.reshape(-1, m, s)
        self.wd = self.xd if symmetric else w.reshape(-1, m, w.shape[1])
        self.shapes = [(a.shape[0], b.shape[1], a.shape[1])
                       for a, b in zip(self.x, self.w)]
        self.shapes.append((self.xd.shape[0], m, m))
        self.sizes = np.cumsum([0] + [int(np.prod(sh)) for sh in self.shapes])

    def join(self, arr):
        return np.concatenate([a.ravel() for a in arr])

    def split(self, arr):
        return [arr[i:j].reshape(sh)
                for i, j, sh in zip(self.sizes, self.sizes[1:], self.shapes)]

    def project(self, cs):
        if self.sym:
            cs = [(a + t(siblings(a))) * .5 for a in cs[:-1]] + [sym(cs[-1])]
        return cs

    def apply(self, flat):
        cs = self.split(flat)
        y = expand_tree(self.u, [c @ x for c, x in zip(cs, self.xs)], cs[-1] @ self.xd)
        if self.sym:
            return y, None
        z = expand_tree(self.v, [t(siblings(c)) @ w for c, w in zip(cs, self.ws)],
                        t(cs[-1]) @ self.wd)
        return y, z

    def adjoint(self, y, z):
        yr = reduce_tree(self.u, y)
        cs = [r @ t(x) for r, x in zip(yr, self.xs)]
        cs.append(y.reshape(self.xd.shape) @ t(self.xd))
        if not self.sym:
            zr = reduce_tree(self.v, z)
            for i, (r, w) in enumerate(zip(zr, self.w)):
                cs[i] += w @ t(siblings(r))
            cs[-1] += self.wd @ t(z.reshape(self.wd.shape))
        return self.join(self.project(cs))

    def fit(self, y, z, iters=45, ridge=0.0, initial=None):
        scale = (y.shape[1] if self.sym else (y.shape[1] + z.shape[1]))
        ridge *= scale
        rhs = self.adjoint(y, z)
        c = np.zeros_like(rhs) if initial is None else self.join(initial)
        r = rhs - (self.adjoint(*self.apply(c)) + ridge * c) if initial is not None else rhs
        rr = float(r @ r)
        stop = rr * 1.e-18
        h = r.copy()
        for _ in range(iters):
            if rr <= stop or rr <= 1.e-300:
                break
            ah = self.adjoint(*self.apply(h)) + ridge * h
            d = float(h @ ah)
            if d <= 0.0:
                break
            step = rr / d
            c += step * h
            r = r - step * ah
            rr1 = float(r @ r)
            h = r + (rr1 / rr) * h
            rr = rr1
        return self.project(self.split(c))


def materialize(us, vs, cs):
    """Dense proxy, used only during optional recompression."""
    n = us[-1].shape[0] * us[-1].shape[1]
    a = np.zeros((n, n))
    physical_u, physical_v = us[-1], vs[-1]
    for lev in range(len(us) - 1, -1, -1):
        count, m, _ = physical_u.shape
        b = physical_u @ cs[lev] @ t(siblings(physical_v))
        av = a.reshape(count, m, count, m)
        ix = np.arange(count)
        av[ix, :, ix ^ 1, :] = b
        if lev:
            physical_u = (physical_u @ us[lev - 1].reshape(count, us[lev].shape[-1], -1)).reshape(
                count // 2, m * 2, -1)
            physical_v = (physical_v @ vs[lev - 1].reshape(count, vs[lev].shape[-1], -1)).reshape(
                count // 2, m * 2, -1)
    m = us[-1].shape[1]
    ix = np.arange(n // m)
    a.reshape(n // m, m, n // m, m)[ix, :, ix, :] = cs[-1]
    return a


def compress(a, depth, k, symmetric, sibling_weight=1.0):
    """Nested SVD initialization on a dense proxy."""
    us, vs, cs = [None] * depth, [None] * depth, [None] * (depth + 1)
    m = 2 * k
    for lev in range(depth - 1, -1, -1):
        count = 2 << lev
        s = count * m
        av = a.reshape(count, m, count, m)
        idx = np.arange(count)
        if lev == depth - 1:
            cs[-1] = av[idx, :, idx, :].copy()
        av[idx, :, idx, :] = 0.0
        ar = a.reshape(count, m, s)
        gram = ar @ t(ar)
        blocks = av[idx, :, idx ^ 1, :]
        if sibling_weight != 1.0:
            gram += (sibling_weight-1.0) * (blocks @ t(blocks))
        u = np.linalg.eigh(gram)[1][..., -k:].copy()
        if symmetric:
            v = u
        else:
            ar = a.T.reshape(count, m, s)
            gram = ar @ t(ar)
            if sibling_weight != 1.0:
                bb=t(siblings(blocks))
                gram += (sibling_weight-1.0) * (bb @ t(bb))
            v = np.linalg.eigh(gram)[1][..., -k:].copy()
        us[lev], vs[lev] = u, v
        cs[lev] = t(u) @ av[idx, :, idx ^ 1, :] @ siblings(v)
        a = (t(u)[:, None] @ av.transpose(0, 2, 1, 3) @ v[None, :]).transpose(0, 2, 1, 3)
        a = a.reshape(count * k, count * k)
    return us, vs, cs


def telescoping(us, vs, cs):
    k = cs[0].shape[1]
    depth = len(us)
    d0 = np.zeros((2 * k, 2 * k))
    d0[:k, k:], d0[k:, :k] = cs[0]
    ds = []
    for lev in range(1, depth):
        d = np.zeros((1 << lev, 2 * k, 2 * k))
        d[:, :k, k:], d[:, k:, :k] = cs[lev][::2], cs[lev][1::2]
        ds.append(d)
    return d0, us, vs, ds + [cs[-1]]
