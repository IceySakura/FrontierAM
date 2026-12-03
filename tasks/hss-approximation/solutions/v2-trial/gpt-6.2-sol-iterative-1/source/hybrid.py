"""Near-field plus hierarchical low-rank proxy fitting."""

from __future__ import annotations

import numpy as np

from model import CouplingFit, materialize, reuse, t


class Band:
    def __init__(self, x, w, width, symmetric):
        self.n, self.width, self.symmetric = x.shape[0], width, symmetric
        self.offsets = np.arange(-width, width + 1)
        self.row = np.arange(self.n)[:, None]
        col = self.row + self.offsets[None, :]
        self.valid = (col >= 0) & (col < self.n)
        self.col = np.clip(col, 0, self.n-1)
        self.a = x[self.col] * self.valid[..., None]
        self.b = None if symmetric else w[self.col] * self.valid[..., None]

    def flip(self, c):
        return c[self.col, -self.offsets + self.width] * self.valid

    def apply(self, c):
        f = (c[:, None, :] @ self.a)[:, 0, :]
        return f, None if self.symmetric else (self.flip(c)[:, None, :] @ self.b)[:, 0, :]

    def adj(self, y, z):
        d = (self.a @ y[:, :, None])[..., 0]
        if self.symmetric:
            return (d + self.flip(d)) * .5
        return d + self.flip((self.b @ z[:, :, None])[..., 0])

    def dense(self, c):
        out = np.zeros((self.n, self.n))
        rr = np.broadcast_to(self.row, self.col.shape)
        out[rr[self.valid], self.col[self.valid]] = c[self.valid]
        return out

    def separate(self, y, z, ridge=.035):
        aty = (self.a @ y[:, :, None])
        sa = self.a @ t(self.a)
        ii = np.arange(sa.shape[-1])
        sa[:, ii, ii] += y.shape[1]*ridge
        c = np.linalg.solve(sa, aty)[..., 0]
        if self.symmetric:
            return (c + self.flip(c)) * .5
        sb = self.b @ t(self.b)
        sb[:, ii, ii] += z.shape[1]*ridge
        d = np.linalg.solve(sb, self.b @ z[:, :, None])[..., 0]
        return (c * y.shape[1] + self.flip(d) * z.shape[1]) / (y.shape[1] + z.shape[1])


def fit_proxy(x, y, w, z, depth, k, r, symmetric, width, reg=.025, iterations=60):
    if width <= 0:
        u, v = reuse(x, y, w, z, depth, k, r, symmetric)
        cf = CouplingFit(u,v,x,w,symmetric)
        cs = cf.fit(y, z, ridge=reg, iters=iterations)
        return materialize(u, v, cs)
    band = Band(x, w, width, symmetric)
    noise_free_guess = band.separate(y, z)
    yb, zb = band.apply(noise_free_guess)
    yr = y - yb
    zr = yr if symmetric else z - zb
    u, v = reuse(x, yr, w, zr, depth, k, r, symmetric)
    f = CouplingFit(u, v, x, w, symmetric)
    bsh = band.a.shape[:2]
    nc = f.sizes[-1]

    def both(h):
        hy, hz = f.apply(h[:nc])
        by, bz = band.apply(h[nc:].reshape(bsh))
        return hy + by, None if symmetric else hz + bz

    def adj(hy, hz):
        return np.concatenate([f.adjoint(hy,hz), band.adj(hy,hz).ravel()])

    rhs = adj(y, None if symmetric else z)
    c = np.zeros_like(rhs)
    c[nc:] = noise_free_guess.ravel()
    s = y.shape[1] + (0 if symmetric else z.shape[1])
    # Do not penalize the absolute near-field coefficients of the initial fit.
    # This regularizes the update, including the redundant representations.
    penalty = np.full_like(rhs, s * reg)
    penalty[nc:] *= .3
    res = rhs - adj(*both(c))
    h = res.copy()
    rr = float(res @ res)
    stop = rr * 1e-17
    for _ in range(iterations):
        if rr <= stop or rr <= 1e-300:
            break
        ah = adj(*both(h)) + penalty*h
        alpha = rr / max(1e-300, float(h @ ah))
        c += alpha*h
        res -= alpha*ah
        nr = float(res @ res)
        h = res + (nr/rr)*h
        rr = nr
    return materialize(u, v, f.project(f.split(c[:nc]))) + band.dense(c[nc:].reshape(bsh))
