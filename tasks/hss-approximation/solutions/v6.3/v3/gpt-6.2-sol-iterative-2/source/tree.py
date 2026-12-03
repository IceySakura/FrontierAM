"""HSS in an orthogonal sibling-block gauge, and its differentiated matvec."""

import numpy as np


def tr(a):
    return a.swapaxes(-1, -2)


def sib(a):
    return a.reshape((-1, 2) + a.shape[1:])[:, ::-1].reshape(a.shape)


def pair(a):
    return a.reshape(a.shape[0] // 2, a.shape[1] * 2, a.shape[-1])


def as_children(a):
    return a.reshape(a.shape[0] * 2, a.shape[1] // 2, a.shape[-1])


def sym(a):
    return (a + tr(a)) * 0.5


def tsym(a):
    return (a + tr(sib(a))) * 0.5


def pack_telescoping(u, v, c, diag):
    L = len(u) - 1
    k = u[L].shape[-1]
    root = np.zeros((2*k, 2*k))
    root[:k, k:], root[k:, :k] = c[1]
    ds = []
    for d in range(2, L + 1):
        t = np.zeros((1 << (d-1), 2*k, 2*k))
        t[:, :k, k:], t[:, k:, :k] = c[d][0::2], c[d][1::2]
        ds.append(t)
    ds.append(diag)
    return root, u[1:], v[1:], ds


def from_telescoping(u, v, ds, root):
    L = len(u) - 1
    k = u[L].shape[-1]
    c = [None] * (L+1)
    cur = root[None]
    for d in range(1, L+1):
        n = 1 << d
        c[d] = np.empty((n, k, k))
        c[d][0::2], c[d][1::2] = cur[:, :k, k:], cur[:, k:, :k]
        diag = np.stack((cur[:, :k, :k], cur[:, k:, k:]), axis=1).reshape(n, k, k)
        cur = u[d] @ diag @ tr(v[d]) + ds[d]
    return c, cur


def project(v, x):
    L = len(v) - 1
    g = [None] * (L+1)
    for d in range(L, 0, -1):
        g[d] = tr(v[d]) @ x
        if d > 1:
            x = pair(g[d])
    return g


def model_apply(u, c, diag, x, g):
    L = len(u) - 1
    y = u[1] @ (c[1] @ sib(g[1]))
    for d in range(2, L + 1):
        y = u[d] @ (as_children(y) + c[d] @ sib(g[d]))
    return y + diag @ x


def adj_coeff(u, g, x, residual):
    L = len(u) - 1
    cg = [None] * (L+1)
    dg = residual @ tr(x)
    for d in range(L, 0, -1):
        p = tr(u[d]) @ residual
        cg[d] = p @ tr(sib(g[d]))
        if d > 1:
            residual = pair(p)
    return cg, dg


def prediction(u, v, c, diag, x):
    L = len(u) - 1
    g = project(v, x)
    h = [None] * (L+1)
    incoming = 0.
    for d in range(1, L+1):
        h[d] = c[d] @ sib(g[d]) + incoming
        out = u[d] @ h[d]
        if d < L:
            incoming = as_children(out)
    return g,h,out+diag@x


def pullback(u, v, c, x, g, h, r):
    L = len(u)-1
    ug, vg, cg, gg = ([None] * (L+1) for _ in range(4))
    dg = r @ tr(x)
    for d in range(L, 0, -1):
        ug[d] = r @ tr(h[d])
        p = tr(u[d]) @ r
        cg[d] = p @ tr(sib(g[d]))
        gg[d] = sib(tr(c[d]) @ p)
        if d > 1:
            r = pair(p)
    for d in range(1, L+1):
        child = x if d == L else pair(g[d+1])
        vg[d] = child @ tr(gg[d])
        if d < L:
            gg[d+1] += as_children(v[d] @ gg[d])
    return ug, vg, cg, dg


def value_grad(u, v, c, diag, x, y):
    """Loss and reverse pass for half ||B X - Y||_F^2."""
    g,h,f = prediction(u,v,c,diag,x)
    r = f-y
    return .5*np.vdot(r,r).real, *pullback(u,v,c,x,g,h,r)
