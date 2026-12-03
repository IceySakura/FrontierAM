"""Frobenius fitting on an explicitly computed proxy, never on oracle entries."""

from __future__ import annotations

import numpy as np

from model import siblings, sym, t
from refine import complements


def frames(bases):
    b = [None] * len(bases)
    b[-1] = bases[-1]
    for lev in range(len(bases) - 2, -1, -1):
        n, m, k = b[lev + 1].shape
        b[lev] = (b[lev + 1] @ bases[lev].reshape(n, k, k)).reshape(n // 2, 2*m, k)
    return b


class ProxyFit:
    def __init__(self, a, k, depth, symmetric):
        self.a, self.sym = a, symmetric
        self.blocks = []
        for lev in range(depth):
            nb = 2 << lev
            m = a.shape[0] // nb
            ix = np.arange(nb)
            self.blocks.append(a.reshape(nb, m, nb, m)[ix, :, ix ^ 1, :].copy(order="C"))
        nb = 1 << depth
        ix = np.arange(nb)
        self.diag = a.reshape(nb, 2*k, nb, 2*k)[ix, :, ix, :].copy()

    def evaluate(self, us, vs):
        fu = frames(us)
        fv = fu if self.sym else frames(vs)
        y = [b @ siblings(v) for b, v in zip(self.blocks, fv)]
        z = y if self.sym else [t(siblings(b)) @ siblings(u) for b, u in zip(self.blocks, fu)]
        cs = [t(u) @ f for u, f in zip(fu, y)]
        if self.sym:
            cs = [(c + t(siblings(c))) * .5 for c in cs]
        val = sum(float(np.vdot(c, c)) for c in cs)
        return fu, fv, cs, y, z, val

    @staticmethod
    def step(bases, physical, cs, ys, floor):
        k = bases[0].shape[2]
        perps, scales = complements(bases, cs, floor)
        delta, ctx = [], None
        for j, (u, c, y, p, h) in enumerate(zip(bases, cs, ys, perps, scales)):
            ctx = y @ t(c) if ctx is None else y @ t(c) + ctx
            if j + 1 < len(bases):
                n, m, _ = ctx.shape
                z = t(physical[j + 1]) @ ctx.reshape(2*n, m//2, k)
                gz = t(p) @ z.reshape(n, 2*k, k)
                ctx = ctx.reshape(2*n, m//2, k) @ t(u.reshape(2*n, k, k))
            else:
                gz = t(p) @ ctx
            delta.append(p @ ((gz @ h) @ h))
        return delta

    def fit(self, u, v, sweeps=8):
        state = self.evaluate(u, v)
        floor = max(1.e-300, np.sqrt(state[-1] / self.a.shape[0]) * .12)
        for it in range(sweeps):
            fu, fv, cs, y, z, val = state
            du = self.step(u, fu, cs, y, floor)
            dv = du if self.sym else self.step(v, fv, [t(siblings(c)) for c in cs], z, floor)
            mix = max(max(float(np.max(np.sum(a*a, axis=(1, 2)))) for a in du+dv), .1)
            step = min(1., 1.5 / np.sqrt(mix))
            for _ in range(6):
                un = [np.linalg.qr(a + step * b, mode="reduced")[0] for a, b in zip(u, du)]
                vn = un if self.sym else [
                    np.linalg.qr(a + step * b, mode="reduced")[0] for a, b in zip(v, dv)]
                trial = self.evaluate(un, vn)
                if trial[-1] > val * (1.0 + 1.e-10):
                    u, v, state = un, vn, trial
                    break
                step *= .5
            else:
                break
        return u, v, state[2] + [sym(self.diag) if self.sym else self.diag]
