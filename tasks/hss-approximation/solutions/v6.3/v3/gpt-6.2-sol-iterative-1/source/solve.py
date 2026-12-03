"""Nested block sketches and weighted HSS regression."""
from __future__ import annotations

import sys
import time

import numpy as np

from hss_client import HSSOracleClient


def tr(x):
    return x.swapaxes(-1, -2)


def probe(rng, n, width, group, kind="polar"):
    x = rng.standard_normal((n, width))
    if width < group:
        return x
    if kind == "chain":
        b = group//2
        x = x.reshape(-1, b, width)
        prev = None
        for i in range(x.shape[0]):
            y = x[i].T.copy()
            if prev is not None:
                y -= prev @ (prev.T @ y)
            prev, rr = np.linalg.qr(y, mode="reduced")
            prev *= np.where(np.diag(rr)<0,-1,1)
            x[i] = prev.T*np.sqrt(width)
        return x.reshape(n,width)
    q, r = np.linalg.qr(tr(x.reshape(-1, group, width)), mode="reduced")
    q *= np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0, -1, 1)[:, None, :]
    return (tr(q) * np.sqrt(width)).reshape(n, width).copy()


def basis(a, k):
    return np.linalg.svd(a, full_matrices=False)[0][..., :k]


def local_regress(x, f):
    pinv = np.linalg.pinv(x, rcond=1e-12)
    d = f @ pinv
    return d, f - d @ x


def compress(x, u):
    return (tr(u) @ x.reshape(u.shape[0], u.shape[1], -1)).reshape(-1, x.shape[-1])


def expand(x, u):
    return (u @ x.reshape(u.shape[0], u.shape[2], -1)).reshape(-1, x.shape[-1])


def sibling_swap(x):
    return x.reshape(-1, 2, *x.shape[1:])[:, ::-1].reshape(x.shape)


def symmetry_check(x, f):
    gram = x.T @ f
    return np.linalg.norm(gram-gram.T) <= 5e-13*max(np.linalg.norm(gram),1e-280)


def pilot_stats(x, f, k):
    """Leaf-diagonal concentration and polynomial roughness beyond a leaf pair."""
    n, s = x.shape
    b = 2*k
    m = n//b
    dl, _ = local_regress(x.reshape(m,b,s), f.reshape(m,b,s))
    _, dpres = local_regress(x.reshape(m//2,2*b,s), f.reshape(m//2,2*b,s))
    mm = np.sum(f*f)/s
    dl2 = np.sum(dl*dl)
    poly = np.linalg.qr(np.polynomial.legendre.legvander(np.linspace(-1,1,2*b), min(5,b)-1))[0]
    rough = np.sum((dpres-poly@(poly.T@dpres))**2) / max(np.sum(dpres*dpres), 1e-300)
    return dl2/max(mm,1e-300), rough


def sketch_tree(x, f, t, g, depth, k, sym):
    """Reuse two sketches; cross-fit the mixed terms of each peeled diagonal."""
    u, v, c = [None] * depth, [None] * depth, [None] * (depth + 1)
    for lev in range(depth - 1, -1, -1):
        m = 1 << (lev + 1)
        bdim = x.shape[0] // m
        xb, fb = x.reshape(m, bdim, -1), f.reshape(m, bdim, -1)
        tb, gb = t.reshape(m, bdim, -1), g.reshape(m, bdim, -1)
        df, rf = local_regress(xb, fb)
        a = basis(rf, k)
        if sym:
            b = a
            dr = tr(df)
        else:
            dr, rg = local_regress(tb, gb)
            b = basis(rg, k)
            dr = tr(dr)
        u[lev], v[lev] = a, b
        pu, pv = a @ tr(a), b @ tr(b)
        # Use the sketch from the opposite side for an entry whose column
        # direction is discarded; it then contains less off-block signal.
        diff = dr - df
        d = df + 0.5 * diff + 0.5 * (pu @ diff - diff @ pv)
        if sym:
            d = 0.5 * (d + tr(d))
        if lev == depth - 1:
            c[depth] = d
        else:
            c[lev + 1] = np.concatenate((d[:, :k, k:], d[:, k:, :k]), axis=1).reshape(-1, k, k)
        f = compress(fb.reshape(x.shape) - (d @ xb).reshape(x.shape), a)
        g = f if sym else compress(gb.reshape(t.shape) - (tr(d) @ tb).reshape(t.shape), b)
        x = compress(x, b)
        t = x if sym else compress(t, a)
    df, _ = local_regress(x, f)
    if sym:
        dr = df.T
    else:
        dr = local_regress(t, g)[0].T
    d = 0.5 * (df + dr)
    c[0] = np.stack((d[:k, k:], d[k:, :k]))
    return u, v, c


class TreeDesign:
    """The fixed-basis linear map from independent HSS blocks to sketches."""

    def __init__(self, u, v, x, t, sym):
        self.u, self.v, self.sym = u, v, sym
        self.depth = len(u)
        self.x = self.input_levels(v, x)
        self.t = self.x if sym else self.input_levels(u, t)
        self.xc = [tr(b) @ w for b, w in zip(v, self.x)]
        self.tc = self.xc if sym else [tr(a) @ w for a, w in zip(u, self.t)]
        n = x.shape[0]
        self.wf = x.shape[1] / max(np.sum(x*x) / n, 1e-300)
        self.wr = t.shape[1] / max(np.sum(t*t) / n, 1e-300)
        self.prepare_preconditioner()

    @staticmethod
    def input_levels(bases, x):
        out = []
        for a in reversed(bases):
            out.append(x.reshape(a.shape[0], a.shape[1], -1))
            x = compress(x, a)
        out.reverse()
        return out

    def enforce(self, c):
        if self.sym:
            for i, a in enumerate(c):
                if i < self.depth:
                    a[:] = 0.5 * (a + tr(sibling_swap(a)))
                else:
                    a[:] = 0.5 * (a + tr(a))
        return c

    def apply(self, c, trans=False):
        bases, xx = (self.v, self.t) if trans else (self.u, self.x)
        xc = self.tc if trans else self.xc
        last = None
        for lev, (a, x) in enumerate(zip(bases, xc)):
            blocks = c[lev]
            if trans:
                blocks = tr(sibling_swap(blocks))
            cur = blocks @ sibling_swap(x)
            if last is not None:
                cur += last.reshape(cur.shape)
            last = a @ cur
        local = tr(c[-1]) if trans else c[-1]
        return (last + local @ xx[-1]).reshape(-1, xx[-1].shape[-1])

    def grad(self, f, g):
        lev = self.depth
        h = []
        for a, b, x, t, xx, tt in zip(reversed(self.u), reversed(self.v), reversed(self.x), reversed(self.t),
                                      reversed(self.xc), reversed(self.tc)):
            fr = f.reshape(a.shape[0], a.shape[1], -1)
            gr = fr if self.sym else g.reshape(b.shape[0], b.shape[1], -1)
            if lev == self.depth:
                h.append(self.wf*(fr @ tr(x)) + self.wr*(t @ tr(gr)))
            fc = (tr(a) @ fr).reshape(-1, a.shape[-1], f.shape[-1])
            gc = fc if self.sym else (tr(b) @ gr).reshape(-1, b.shape[-1], g.shape[-1])
            h.append(self.wf*(fc @ tr(sibling_swap(xx))) + self.wr*(tt @ tr(sibling_swap(gc))))
            f, g = fc, gc
            lev -= 1
        return self.enforce(h[::-1])

    def prepare_preconditioner(self):
        self.pc = []
        for x, t in zip(self.xc, self.tc):
            self.pc.append(self.eig_pairs(sibling_swap(x), t))
        self.pc.append(self.eig_pairs(self.x[-1], self.t[-1]))

    def eig_pairs(self, x, t):
        dx, vx = np.linalg.eigh(self.wf * (x @ tr(x)))
        dt, vt = np.linalg.eigh(self.wr * (t @ tr(t)))
        s = dx[..., None, :] + dt[..., :, None]
        s = np.maximum(s, (self.wf*x.shape[-1] + self.wr*t.shape[-1]) * 1e-5)
        return vx, vt, 1.0 / s

    def precondition(self, h):
        return self.enforce([vt @ ((tr(vt) @ g @ vx) * s) @ tr(vx)
                             for g, (vx, vt, s) in zip(h, self.pc)])

    def fit(self, f, g, c, steps=38, ridge=0.0, deadline=np.inf):
        c = self.enforce([w.copy() for w in c])
        ref = [w.copy() for w in c] if ridge else None
        f = f - self.apply(c)
        g = f if self.sym else g - self.apply(c, True)
        h = self.grad(f, g)
        p = self.precondition(h)
        norm = inner(p, h)
        start = max(norm, 1e-300)
        for it in range(steps):
            if norm < 1e-19*start or not np.isfinite(norm) or time.monotonic() > deadline:
                break
            fp = self.apply(p)
            gp = fp if self.sym else self.apply(p, True)
            denom = self.wf * np.vdot(fp, fp) + self.wr * np.vdot(gp, gp)
            if ridge:
                denom += ridge * inner(p, p)
            if denom <= 0 or not np.isfinite(denom):
                break
            step = norm / denom
            for a, b in zip(c, p):
                a += step * b
            f -= step * fp
            if not self.sym:
                g -= step * gp
            h = self.grad(f, g)
            if ridge:
                h = [a - ridge*(b-d) for a, b, d in zip(h, c, ref)]
            z = self.precondition(h)
            new_norm = inner(z, h)
            p = [a + (new_norm/norm)*b for a, b in zip(z, p)]
            norm = new_norm
        return c


def inner(a, b):
    return sum(np.vdot(x, y) for x, y in zip(a, b))


def dense(u, v, c):
    """Expand the HSS surrogate into a dense work array."""
    last = np.zeros((0, 0))
    for a, b, z in zip(u, v, c):
        m, d, k = a.shape
        if not last.size:
            cur = np.zeros((m, m, k, k))
        else:
            cur = last.reshape(m, k, m, k).transpose(0, 2, 1, 3)
        indices = np.arange(m)
        cur[indices, indices ^ 1] += z
        last = (a[:, None] @ cur @ tr(b[None, :])).transpose(0, 2, 1, 3).reshape(m*d, m*d)
    cur = last.reshape(m, d, m, d)
    cur[indices, :, indices, :] += c[-1]
    return last


def dense_compress(a, depth, k, sym):
    """Greedy orthogonal recompression of a surrogate in the true entry metric."""
    u, v, c = [None]*depth, [None]*depth, [None]*(depth+1)
    for lev in reversed(range(depth)):
        m = 1 << (lev+1)
        d = a.shape[0] // m
        i = np.arange(m)
        block = a.reshape(m, d, m, d)
        local = block[i, :, i, :].copy()
        block[i, :, i, :] = 0
        if lev == depth-1:
            c[-1] = local
        else:
            c[lev+1] = local.reshape(m, 2, k, 2, k)[i[:,None], np.arange(2)[None,:], :,
                                                       np.arange(2)[None,::-1], :].reshape(-1,k,k)
        off = a.reshape(m, d, -1)
        p = off @ tr(off)
        u[lev] = np.linalg.eigh(p)[1][:, :, -k:]
        if sym:
            v[lev] = u[lev]
        else:
            off = a.T.reshape(m, d, -1)
            p = off @ tr(off)
            v[lev] = np.linalg.eigh(p)[1][:, :, -k:]
        block = block.transpose(0, 2, 1, 3)
        a = ((tr(u[lev])[:, None] @ block) @ v[lev][None, :]).transpose(0, 2, 1, 3).reshape(m*k, m*k)
    c[0] = np.stack((a[:k, k:], a[k:, :k]))
    return u, v, c


def fresh_sketch(io, rng, deadline, groups, pilot):
    """Use a clean projected oracle at stages of two levels."""
    n, k, depth, q = io.N, io.k, io.L, io.budget
    u, v, c = [None]*depth, [None]*depth, [None]*(depth+1)
    fx, fy, tx, ty = [], [], [], []
    sym = None
    ell = depth
    remaining = q - k*(1 << (groups[-1]+1))

    def physical(x, bases):
        for a in bases[ell:]:
            x = expand(x, a)
        return x

    def projected(y, bases):
        for a in reversed(bases[ell:]):
            y = compress(y, a)
        return y

    def store(x, f, reverse=False):
        weight = (n/((1 << ell)*2*k))**0.15
        (tx if reverse else fx).append(weight*x)
        (ty if reverse else fy).append(weight*f)

    def assign(pos, blocks):
        if pos == depth:
            c[pos] = blocks
        else:
            c[pos] = np.stack((blocks[:, :k, k:], blocks[:, k:, :k]), axis=1).reshape(-1, k, k)

    for gi, h in enumerate(groups):
        dim = (1 << ell)*2*k
        if gi == len(groups)-1:
            queries = physical(np.eye(dim), v)
            response = io.matvec(queries)
            store(queries*np.sqrt(dim), response*np.sqrt(dim))
            a = projected(response, u)
            if sym is None:
                sym = np.linalg.norm(a-a.T) <= 5e-13*max(np.linalg.norm(a), 1e-280)
            if sym:
                a = (a+a.T)*0.5
            ul, vl, cl = dense_compress(a.copy(), h, k, sym)
            u[:ell], v[:ell], c[:ell+1] = ul, vl, cl
            if ell < depth:
                c[ell] = np.stack((c[ell][:, :k, k:], c[ell][:, k:, :k]), axis=1).reshape(-1,k,k)
            break

        groupdim = k*(1 << h)
        allowance = remaining // (len(groups)-1-gi)
        half = allowance//2 if not sym else allowance
        if gi == 0:
            x, fs = pilot
            xs = x
        else:
            x = probe(rng, dim, half, groupdim)
            xs = physical(x, v)
            fs = io.matvec(xs)
        if sym is None:
            sym = symmetry_check(xs, fs)
            if sym:
                extra = probe(rng, dim, allowance-half, groupdim)
                es = physical(extra, v)
                fs = np.concatenate((fs, io.matvec(es)), axis=1)
                xs = np.concatenate((xs, es), axis=1)
                x = np.concatenate((x, extra), axis=1)
        f = projected(fs, u)
        store(xs, fs)
        if sym:
            t, g = x, f
        else:
            t = probe(rng, dim, allowance-half, groupdim)
            ts = physical(t, u)
            gs = io.rmatvec(ts)
            g = projected(gs, v)
            store(ts, gs, True)
        remaining -= allowance
        uc, vc = [], []
        for shift in range(h):
            lev = ell-shift
            m = 1 << lev
            d = dim//m
            df, rf = local_regress(x.reshape(m,d,-1), f.reshape(m,d,-1))
            if sym:
                dr, rg = tr(df), rf
            else:
                dr, rg = local_regress(t.reshape(m,d,-1), g.reshape(m,d,-1))
                dr = tr(dr)
            dm = 0.5*(df+dr)
            left, right = rf.reshape(dim,-1), rg.reshape(dim,-1)
            for a, b in zip(uc, vc):
                left = compress(left, a)
                right = compress(right, b)
            au = basis(left.reshape(m,2*k,-1), k)
            av = au if sym else basis(right.reshape(m,2*k,-1), k)
            if shift:
                p = np.zeros((m, d, 2*k))
                r = np.zeros_like(p)
                p[:, :2*k, :k], p[:, 2*k:, k:] = uc[0][::2], uc[0][1::2]
                r[:, :2*k, :k], r[:, 2*k:, k:] = vc[0][::2], vc[0][1::2]
                dm = tr(p) @ dm @ r
            assign(lev, dm)
            u[lev-1], v[lev-1] = au, av
            uc.append(au)
            vc.append(av)
        ell -= h
    x, f = np.concatenate(fx, axis=1), np.concatenate(fy, axis=1)
    if sym:
        t, g = x, f
    elif tx:
        t, g = np.concatenate(tx, axis=1), np.concatenate(ty, axis=1)
    else:
        t = np.zeros_like(x)
        g = np.zeros_like(f)
    c = TreeDesign(u, v, x, t, sym).fit(f, g, c, 38, 0.0, deadline)
    return u, v, c, x, f, t, g, sym


def emit(io, u, v, c):
    if any(not np.isfinite(x).all() for x in u + v + c):
        raise FloatingPointError("nonfinite HSS factors")
    k, l = io.k, io.L
    d = []
    for x in c[:-1]:
        z = np.zeros((x.shape[0]//2, 2*k, 2*k))
        z[:, :k, k:] = x[::2]
        z[:, k:, :k] = x[1::2]
        d.append(z)
    io.submit(d[0][0], u, v, d[1:] + [c[l]])


def solve(io, rng, deadline):
    from refine import refine

    n, l, k, q = io.N, io.L, io.k, io.budget
    if q >= 5*k*l and l >= 4:
        groups = [2]*(l//2) + ([1] if l % 2 else [])
        half = ((q-k*(1 << (groups[-1]+1)))//(len(groups)-1))//2
        xp = probe(rng, n, half, 4*k)
        fp = io.matvec(xp)
        sym = symmetry_check(xp, fp)
        concentration, roughness = pilot_stats(xp, fp, k)
        if not sym and roughness < 0.008 and l >= 6:
            from funnel import funnel_solve
            return funnel_solve(io, rng, deadline, (xp, fp))
        if sym and concentration > 0.90:
            xe = probe(rng, n, io.remaining(), 4*k)
            x, f = np.column_stack((xp, xe)), np.column_stack((fp, io.matvec(xe)))
            r = min(2*k, max(k, int(round(1.5*k))))
            u, v, c = sketch_tree(x, f, x, f, l, r, True)
            c = TreeDesign(u, v, x, x, True).fit(f, f, c, 45, 0.0, deadline)
            u, v, c = dense_compress(dense(u, v, c), l, k, True)
            c = TreeDesign(u, v, x, x, True).fit(f, f, c, 38, 0.0, deadline)
            return refine(u, v, c, x, f, x, f, True, 65, 0.2, deadline)
        u, v, c, x, f, t, g, sym = fresh_sketch(io, rng, deadline, groups, (xp, fp))
        return refine(u, v, c, x, f, t, g, sym, 65, 0.10, deadline)

    s = q//2
    kind = "chain" if q < 5*k*l else "polar"
    group = 4*k if s >= 4*k else 2*k
    x = probe(rng, n, s, group, kind)
    f = io.matvec(x)
    sym = symmetry_check(x, f)
    if sym:
        z = probe(rng, n, q-s, group, kind)
        f = np.concatenate((f, io.matvec(z)), axis=1)
        x = np.concatenate((x, z), axis=1)
        t, g = x, f
    else:
        t = probe(rng, n, q-s, group, kind)
        g = io.rmatvec(t)
    if not sym and l >= 2 and min(x.shape[1], t.shape[1]) > 4*k:
        if pilot_stats(x, f, k)[1] < 0.008:
            from polycoarse import polycoarse
            u, v, c = polycoarse(x, f, t, g, n, k, l, False, deadline)
            return refine(u, v, c, x, f, t, g, False, 65, 0.20, deadline)
    r = min(2*k, max(k, int(round(1.3*k))), max(k, (x.shape[1]-2)//3)) if sym else k
    u, v, c = sketch_tree(x, f, t, g, l, r, sym)
    c = TreeDesign(u, v, x, t, sym).fit(f, g, c, 38, 0.0, deadline)
    if r != k:
        u, v, c = dense_compress(dense(u, v, c), l, k, sym)
        c = TreeDesign(u, v, x, t, sym).fit(f, g, c, 38, 0.0, deadline)
    if q < 5*k*l and time.monotonic() < deadline - 2.0:
        from control import control_refit
        u, v, c = control_refit(u, v, c, x, f, t, g, k, sym, deadline)
    return refine(u, v, c, x, f, t, g, sym, 65, 0.10, deadline)


def zero(io):
    k, l = io.k, io.L
    u = [np.broadcast_to(np.eye(2*k, k), (1 << i, 2*k, k)) for i in range(1, l+1)]
    io.submit(np.zeros((2*k, 2*k)), u, u, [np.zeros((1 << i, 2*k, 2*k)) for i in range(1,l+1)])


def main():
    start = time.monotonic()
    io = HSSOracleClient()
    if io.budget < 4*io.k:
        zero(io)
        return
    rng = np.random.default_rng(278771 + 313*io.N + 17*io.budget)
    deadline = start + min(24.0, io.time_limit_s*0.8)
    try:
        emit(io, *solve(io, rng, deadline))
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        print(f"Numerical fallback: {error}", file=sys.stderr)
        zero(io)
