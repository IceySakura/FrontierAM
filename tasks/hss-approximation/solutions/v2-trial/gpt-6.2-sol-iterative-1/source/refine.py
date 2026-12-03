"""Matrix-free Gauss--Newton refinement in orthogonal HSS coordinates."""

from __future__ import annotations

import numpy as np

from model import CouplingFit, siblings, sym, t


def reduce_with_complement(bases, perpendicular, x):
    s = x.shape[1]
    a, b = [None] * len(bases), [None] * len(bases)
    for lev in reversed(range(len(bases))):
        u = bases[lev]
        x = x.reshape(u.shape[0], u.shape[1], s)
        b[lev] = t(perpendicular[lev]) @ x
        x = t(u) @ x
        a[lev] = x
    return a, b


def sources(bases, cs, projected):
    acc = None
    out = []
    for u, c, xr in zip(bases, cs, projected):
        h = c @ siblings(xr)
        if acc is not None:
            h += acc.reshape(h.shape)
        out.append(h)
        acc = u @ h
    return out


def complements(bases, cs, floor):
    perp, scales = [], []
    acc = None
    for u, c in zip(bases, cs):
        k = u.shape[-1]
        perp.append(np.linalg.qr(u, mode='complete')[0][..., k:])
        g = c @ t(c)
        if acc is not None:
            g += acc
        e, q = np.linalg.eigh(g)
        e = np.maximum(e, floor**2)
        scales.append((q * (1.0 / np.sqrt(e))[:, None, :]) @ t(q))
        ur = u.reshape(-1, 2, k, k)
        acc = (ur @ g[:, None] @ t(ur)).reshape(-1, k, k)
    return perp, scales


class TangentFit:
    def __init__(self, fit, cs, x, w, floor):
        self.fit, self.cs = fit, cs
        self.ctr = [t(siblings(c)) for c in cs[:-1]] + [t(cs[-1])]
        self.u, self.v = fit.u, fit.v
        self.pu, self.su = complements(self.u, cs, floor)
        if fit.sym:
            self.pv, self.sv = self.pu, self.su
        else:
            self.pv, self.sv = complements(self.v, self.ctr, floor)
        self.xr, self.xp = reduce_with_complement(self.v, self.pv, x)
        if fit.sym:
            self.wr, self.wp = self.xr, self.xp
        else:
            self.wr, self.wp = reduce_with_complement(self.u, self.pu, w)
        self.hu = sources(self.u, cs, self.xr)
        self.hv = self.hu if fit.sym else sources(self.v, self.ctr, self.wr)
        self.split_sh = fit.shapes[:-1]
        self.split_sz = fit.sizes[:-1]
        self.ncoupling, self.nbasis = int(fit.sizes[-1]), int(fit.sizes[-2])

    def split_basis(self, v):
        return [v[i:j].reshape(sh)
                for i, j, sh in zip(self.split_sz, self.split_sz[1:], self.split_sh)]

    def split(self, v):
        f = self.ncoupling
        du = [a @ h for a, h in zip(self.split_basis(v[f:f + self.nbasis]), self.su)]
        dv = du if self.fit.sym else [a @ h for a, h in zip(
            self.split_basis(v[f + self.nbasis:]), self.sv)]
        return self.fit.split(v[:f]), du, dv

    @staticmethod
    def derivative(us, vs, pu, cs, dc, ds_u, ds_v, xr, xp, hu, xd):
        levtop = len(us) - 1
        s = xd.shape[-1]
        dr = [None] * len(us)
        z = None
        for l in range(levtop, -1, -1):
            a = t(ds_v[l]) @ xp[l]
            if z is not None:
                a += t(vs[l]) @ z.reshape(-1, vs[l].shape[1], s)
            z = dr[l] = a
        h = None
        for l, u in enumerate(us):
            a = cs[l] @ siblings(dr[l]) + dc[l] @ siblings(xr[l])
            if h is not None:
                a += h.reshape(a.shape)
            h = u @ a + pu[l] @ (ds_u[l] @ hu[l])
        return (h + dc[-1] @ xd).reshape(-1, s)

    def apply(self, v):
        c, du, dv = self.split(v)
        f = self.fit
        y = self.derivative(self.u, self.v, self.pu, self.cs, c,
                            du, dv, self.xr, self.xp, self.hu, f.xd)
        if f.sym:
            return y, None
        c = [t(siblings(a)) for a in c[:-1]] + [t(c[-1])]
        z = self.derivative(self.v, self.u, self.pv, self.ctr, c,
                            dv, du, self.wr, self.wp, self.hv, f.wd)
        return y, z

    def adjoint(self, y, z):
        fit = self.fit
        yr, yp = reduce_with_complement(self.u, self.pu, y)
        gu = [a @ t(b) for a, b in zip(yp, self.hu)]
        gv = [a @ t(b) for a, b in zip(self.xp, sources(self.v, self.ctr, yr))]
        gc = [a @ t(b) for a, b in zip(yr, fit.xs)]
        gd = y.reshape(fit.xd.shape) @ t(fit.xd)
        if fit.sym:
            gu = [(a + b) @ h for a, b, h in zip(gu, gv, self.su)]
            return fit.join(fit.project(gc + [gd]) + gu)
        zr, zp = reduce_with_complement(self.v, self.pv, z)
        gu = [(a + b @ t(c)) @ h for a, b, c, h in zip(
            gu, self.wp, sources(self.u, self.cs, zr), self.su)]
        gv = [(a + b @ t(c)) @ h for a, b, c, h in zip(gv, zp, self.hv, self.sv)]
        gc = [a + b @ t(siblings(c)) for a, b, c in zip(gc, fit.w, zr)]
        gd += fit.wd @ t(z.reshape(fit.wd.shape))
        return fit.join(gc + [gd] + gu + gv)

    def solve(self, y, z, iters, ridge, coupling_ridge):
        scale = y.shape[1] + (0 if z is None else z.shape[1])
        r = self.adjoint(y, z)
        h = r.copy()
        v = np.zeros_like(h)
        regularizer = np.full_like(h, scale * ridge)
        regularizer[:self.ncoupling] = scale * coupling_ridge
        rr = float(r @ r)
        stop = rr * 1.e-14
        for _ in range(iters):
            if rr <= stop or rr <= 1.e-300:
                break
            ah = self.adjoint(*self.apply(h)) + regularizer * h
            curv = float(h @ ah)
            if curv <= 0:
                break
            dt = rr / curv
            v += dt * h
            r -= dt * ah
            rr1 = float(r @ r)
            h = r + (rr1 / rr) * h
            rr = rr1
        return self.split(v)

    def retract(self, dc, du, dv, step):
        # QR with triangular absorption into the parent and sibling couplings.
        us = [u + step * (p @ d) for u, p, d in zip(self.u, self.pu, du)]
        vs = us if self.fit.sym else [v + step * (p @ d) for v, p, d in zip(self.v, self.pv, dv)]
        cs = [c + step * d for c, d in zip(self.cs, dc)]
        for l in reversed(range(len(us))):
            us[l], r = np.linalg.qr(us[l], mode='reduced')
            if self.fit.sym:
                q = r
            else:
                vs[l], q = np.linalg.qr(vs[l], mode='reduced')
            cs[l] = r @ cs[l] @ t(siblings(q))
            if l > 0:
                n, k, _ = r.shape
                sh = us[l - 1].shape
                us[l - 1] = (r @ us[l - 1].reshape(n, k, k)).reshape(sh)
                if not self.fit.sym:
                    vs[l - 1] = (q @ vs[l - 1].reshape(n, k, k)).reshape(sh)
        return us, vs, self.fit.project(cs)


def residual(fit, cs, y, z):
    yp, zp = fit.apply(fit.join(cs))
    return y - yp, None if z is None else z - zp


def energy(y, z):
    return float(np.vdot(y, y)) + (0.0 if z is None else float(np.vdot(z, z)))


def refine(u, v, cs, x, y, w, z, symmetric, sweeps=6, cg=30, ridge=.18):
    if symmetric:
        z = None
    fit = CouplingFit(u, v, x, w, symmetric)
    yr, zr = residual(fit, cs, y, z)
    err = energy(yr, zr)
    norm0 = np.sqrt(err / (x.shape[1] + (0 if symmetric else w.shape[1])) / x.shape[0])
    floor = max(norm0 * .45, 1.e-13 * np.max(np.abs(y)))
    for l in range(sweeps):
        if err <= 1.e-28 * energy(y, z):
            break
        tangent = TangentFit(fit, cs, x, w, floor)
        dc, du, dv = tangent.solve(yr, zr, cg, ridge, .01)
        angle_sq = max(float(np.max(np.sum(d * d, axis=(1, 2)))) for d in du + dv)
        step = min(1., 2.5 / np.sqrt(max(angle_sq, 1.e-24)))
        for _ in range(6):
            ut, vt, ct = tangent.retract(dc, du, dv, step)
            ft = CouplingFit(ut, vt, x, w, symmetric)
            yt, zt = residual(ft, ct, y, z)
            et = energy(yt, zt)
            if et <= err * (1 - 1.e-5):
                u, v, cs, fit, yr, zr, err = ut, vt, ct, ft, yt, zt, et
                break
            step *= .5
        else:
            break
    return u, v, cs
