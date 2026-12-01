"""Black-box HSS approximation with matrix-free fitting of the HSS generators."""

import base64
import json
import sys
from time import monotonic

START = monotonic()

import numpy as np
from scipy import linalg, optimize


EXTENDED_FIT = True
DEADLINE = float("inf")
NUMERICAL_ERROR = (np.linalg.LinAlgError, ValueError, FloatingPointError)


def time_for(seconds=0.0):
    return monotonic() + seconds < DEADLINE


def enc(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f8")).decode("ascii")


def send(data):
    print(json.dumps(data, separators=(",", ":")), flush=True)


class Oracle:
    def __init__(self):
        msg = json.loads(sys.stdin.readline())
        self.n, self.levels, self.k, self.left = (
            int(msg[key]) for key in ("N", "L", "k", "budget")
        )
        self.time_limit = float(msg.get("time_limit_s", 30.0))

    def query(self, x, adjoint=False):
        q = x.shape[1]
        if q == 0:
            return np.empty_like(x)
        if not 0 < q <= self.left:
            raise ValueError("query out of budget")
        self.left -= q
        send({"op": "rmatvec" if adjoint else "matvec", "cols": q, "data_b64": enc(x)})
        reply = json.loads(sys.stdin.readline())
        return np.frombuffer(base64.b64decode(reply["data_b64"]), "<f8").reshape(x.shape)

    def result(self, u, v, c):
        # c[0] holds the physical leaf diagonals; c[j+1][i] couples i^1 to i.
        k = self.k
        d = [c[0]]
        for interactions in c[1:]:
            a = np.zeros((len(interactions) // 2, 2 * k, 2 * k))
            a[:, :k, k:] = interactions[0::2]
            a[:, k:, :k] = interactions[1::2]
            d.append(a)
        send({
            "op": "result",
            "D0": enc(d[-1][0]),
            "D": [enc(a) for a in d[-2::-1]],
            "U": [enc(a) for a in u[::-1]],
            "V": [enc(a) for a in v[::-1]],
        })


def tr(x):
    return x.swapaxes(-1, -2)


def normsq(x):
    f = x.ravel()
    return f @ f


def sibling(x):
    return x.reshape(-1, 2, *x.shape[1:])[:, ::-1].reshape(x.shape)


def column_basis(a, k):
    return np.linalg.svd(a, full_matrices=False)[0][..., :k]


def orth_sketch(x, y, k):
    """Project out row(X_i) without building a full null-space matrix."""
    q, r = np.linalg.qr(tr(x), mode="reduced")
    off = y - (y @ q) @ tr(q)
    u = column_basis(off, k)
    return u, q, r


def reused_bases(x, y, z, w, levels, ranks, symmetric, leaf_k=None):
    ub, vb = [], []
    if isinstance(ranks, int):
        ranks = [ranks] * levels
    width = 2 * (ranks[0] if leaf_k is None else leaf_k)
    for ell in range(levels):
        k = ranks[ell]
        nb = len(x) // width
        dim = width
        width = 2 * k
        if k == dim:
            identity = np.broadcast_to(np.eye(k), (nb, k, k))
            ub.append(identity)
            vb.append(identity)
            continue
        x, y, z, w = (a.reshape(nb, dim, -1) for a in (x, y, z, w))
        u, q, r = orth_sketch(x, y, k)
        if symmetric:
            v, p, s = u, q, r
        else:
            v, p, s = orth_sketch(z, w, k)
        ub.append(u)
        vb.append(v)
        if ell + 1 == levels:
            break

        # Only the mixed, retained/discarded parts of the diagonal estimate
        # matter to the next block nullification.
        def reduced_output(y, x, u, v, w, p, s):
            w_perp = w - v @ (tr(v) @ w)
            x_perp = x - v @ (tr(v) @ x)
            target = tr(p) @ tr(w_perp)
            try:
                coeff = np.linalg.solve(s, target)
            except np.linalg.LinAlgError:
                coeff = np.linalg.pinv(s, rcond=1e-10) @ target
            return (tr(u) @ y - (tr(u) @ coeff) @ x_perp).reshape(nb * k, -1)

        yn = reduced_output(y, x, u, v, w, p, s)
        wn = yn if symmetric else reduced_output(w, z, v, u, y, q, r)
        x, y = (tr(v) @ x).reshape(nb * k, -1), yn
        z, w = ((x, y) if symmetric else ((tr(u) @ z).reshape(nb * k, -1), wn))
    return ub, vb


def compress(bases, x):
    """Coordinates of the input on the leaf blocks and each nested level."""
    old = x.reshape(len(bases[0]), bases[0].shape[1], -1)
    parts = [old]
    for b in bases:
        old = tr(b) @ old.reshape(len(b), b.shape[1], -1)
        parts.append(old)
    return parts


def apply(bases_out, c, xp, adjoint=False):
    if adjoint:
        c = [tr(c[0])] + [tr(sibling(t)) for t in c[1:]]
    y = c[-1] @ sibling(xp[-1])
    for j in range(len(bases_out) - 1, 0, -1):
        y = (bases_out[j] @ y).reshape(xp[j].shape) + c[j] @ sibling(xp[j])
    return (bases_out[0] @ y + c[0] @ xp[0]).reshape(
        xp[0].shape[0] * xp[0].shape[1], -1
    )


def sym_project(c):
    return [(c[0] + tr(c[0])) * 0.5] + [(t + tr(sibling(t))) * 0.5 for t in c[1:]]


def fit_coefficients(u, v, x, y, z, w, symmetric, steps=26, initial=None):
    """CG on the normal equations, using small batched matrix products."""
    xp = compress(v, x)
    xps = [xp[0]] + [sibling(t) for t in xp[1:]]
    if not symmetric:
        zp = compress(u, z)

    def adj(f, g):
        fp = compress(u, f)
        h = [a @ tr(b) for a, b in zip(fp, xps)]
        if symmetric:
            return sym_project(h)
        gp = compress(v, g)
        h[0] += zp[0] @ tr(gp[0])
        for j in range(1, len(h)):
            h[j] += zp[j] @ tr(sibling(gp[j]))
        return h

    def forward(a):
        return apply(u, a, xp), None if symmetric else apply(v, a, zp, True)

    rhs = adj(y, w)
    if initial is None:
        c = [np.zeros_like(t) for t in rhs]
        r = rhs
    else:
        c = [a.copy() for a in initial]
        r = [a - b for a, b in zip(rhs, adj(*forward(c)))]
    p = [a.copy() for a in r]
    rr = sum(normsq(a) for a in r)
    start = rr
    for _ in range(steps):
        if rr <= max(1e-26 * start, 1e-290) or not time_for():
            break
        a, b = forward(p)
        d = normsq(a) + (0 if symmetric else normsq(b))
        if d <= 0:
            break
        alpha = rr / d
        ap = adj(a, b)
        r_new = [ri - alpha * ai for ri, ai in zip(r, ap)]
        for ci, pi in zip(c, p):
            ci += alpha * pi
        rr_new = sum(normsq(a) for a in r_new)
        beta = rr_new / rr
        p = [ri + beta * pi for ri, pi in zip(r_new, p)]
        r, rr = r_new, rr_new
    return c


def basis_metric(bases, c):
    """Off-diagonal covariance in each node's retained coordinates."""
    result = [None] * len(bases)
    w = None
    for j in range(len(bases) - 1, -1, -1):
        a = c[j + 1]
        add = a @ tr(a)
        if w is not None:
            rows = bases[j + 1].reshape(len(a), a.shape[1], a.shape[1])
            add += rows @ np.repeat(w, 2, axis=0) @ tr(rows)
        result[j] = w = add
    return result


def orthogonalize(u, v, c, symmetric):
    k = u[0].shape[-1]
    u, v, c = u.copy(), v.copy(), c.copy()
    for j in range(len(u)):
        u[j], ru = np.linalg.qr(u[j])
        if symmetric:
            v[j], rv = u[j], ru
        else:
            v[j], rv = np.linalg.qr(v[j])
        c[j + 1] = ru @ c[j + 1] @ tr(sibling(rv))
        if j + 1 < len(u):
            u[j + 1] = (ru @ u[j + 1].reshape(-1, k, k)).reshape(u[j + 1].shape)
            v[j + 1] = u[j + 1] if symmetric else (
                (rv @ v[j + 1].reshape(-1, k, k)).reshape(v[j + 1].shape)
            )
    return u, v, c


def direction_gradient(u, v, c, x, y):
    """Value and derivatives of one directional half squared sketch error."""
    xp = compress(v, x)
    js = len(u)
    xs = [xp[0]] + [sibling(p) for p in xp[1:]]
    below = [None] * (js + 1)
    below[js] = c[js] @ xs[js]
    for j in range(js - 1, 0, -1):
        below[j] = (u[j] @ below[j + 1]).reshape(xp[j].shape) + c[j] @ xs[j]
    pred = (u[0] @ below[1] + c[0] @ xp[0]).reshape(y.shape)
    residual = pred - y
    rp = compress(u, residual)
    dc = [a @ tr(b) for a, b in zip(rp, xs)]
    du, dv = [None] * js, [None] * js
    up = sibling(tr(c[js]) @ rp[js])
    for j in range(js - 1, -1, -1):
        view = len(u[j]), u[j].shape[1], -1
        du[j] = rp[j].reshape(view) @ tr(below[j + 1])
        dv[j] = xp[j].reshape(view) @ tr(up)
        if j:
            up = (v[j] @ up).reshape(xp[j].shape) + sibling(tr(c[j]) @ rp[j])
    return 0.5 * normsq(residual), du, dv, dc


def refine_sketch(u, v, c, x, y, z, w, symmetric, iterations=(60, 36), ridge=0.004):
    """Optimize in local (orthogonal complement) charts of all nested bases."""
    s = x.shape[1] + (0 if symmetric else z.shape[1])
    u, v, c = orthogonalize(u, v, c, symmetric)
    initial_norm = normsq(y) + (0 if symmetric else normsq(w))
    scale = max((initial_norm / (len(x) * s)) ** 0.5, 1e-150)
    yf, wf = y / scale, None if symmetric else w / scale
    c = [a / scale for a in c]
    deepest = len(u)
    k = u[0].shape[-1]

    def charts(bases, coefficients):
        cov = basis_metric(bases, coefficients)
        typical = np.median(np.trace(cov[0], axis1=-1, axis2=-2)) / k
        frames = []
        for a, m in zip(bases, cov):
            q = np.linalg.qr(a, mode="complete")[0][..., k:]
            val, vec = np.linalg.eigh(m)
            floor = np.maximum(0.008 * val[..., -1:], 0.003 * max(typical, 1e-22))
            isc = (vec * (1 / np.maximum(val, floor)**0.5)[..., None, :]) @ tr(vec)
            frames.append((q, isc))
        return frames

    for count in iterations:
        if not time_for():
            break
        cu = charts(u, c)
        cv = cu if symmetric else charts(v, [tr(c[0])] + [tr(sibling(a)) for a in c[1:]])
        phi = [np.zeros((*q.shape[:-2], q.shape[-1], m.shape[-1])) for q, m in cu]
        if not symmetric:
            phi += [a.copy() for a in phi]
        shapes = [a.shape for a in phi + c]
        sizes = np.cumsum([int(np.prod(shape)) for shape in shapes])[:-1]
        offset = len(phi)

        def unpack(p):
            all_p = [a.reshape(shape) for a, shape in zip(np.split(p, sizes), shapes)]
            pu = all_p[:deepest]
            pv = pu if symmetric else all_p[deepest:offset]
            cf = sym_project(all_p[offset:]) if symmetric else all_p[offset:]
            uf = [a + (q @ b) @ m for a, b, (q, m) in zip(u, pu, cu)]
            vf = uf if symmetric else [a + (q @ b) @ m for a, b, (q, m) in zip(v, pv, cv)]
            return uf, vf, cf

        def fg(p):
            uf, vf, cf = unpack(p)
            f, du, dv, dc = direction_gradient(uf, vf, cf, x, yf)
            if symmetric:
                du = [a + b for a, b in zip(du, dv)]
                dc = sym_project(dc)
            else:
                ct = [tr(cf[0])] + [tr(sibling(a)) for a in cf[1:]]
                g, vt, ut, dt = direction_gradient(vf, uf, ct, z, wf)
                f += g
                du = [a + b for a, b in zip(du, ut)]
                dv = [a + b for a, b in zip(dv, vt)]
                dc[0] += tr(dt[0])
                for j in range(1, len(dc)):
                    dc[j] += tr(sibling(dt[j]))
            grads = [tr(q) @ a @ m for a, (q, m) in zip(du, cu)]
            if not symmetric:
                grads += [tr(q) @ a @ m for a, (q, m) in zip(dv, cv)]
            g = np.concatenate([a.ravel() for a in grads + dc]) / s
            chart_count = sizes[offset - 1]
            tangent = p[:chart_count]
            g[:chart_count] += ridge * tangent
            return f / s + 0.5 * ridge * normsq(tangent), g

        p0 = np.concatenate([a.ravel() for a in phi + c])

        def check_time(_):
            if not time_for():
                raise StopIteration

        out = optimize.minimize(fg, p0, jac=True, method="L-BFGS-B",
                                callback=check_time,
                                options={"maxiter": count, "maxcor": 9, "ftol": 1e-10,
                                         "gtol": 1e-8, "maxls": 16})
        if np.isfinite(out.fun) and np.all(np.isfinite(out.x)):
            u, v, c = orthogonalize(*unpack(out.x), symmetric)
    return u, v, [scale * a for a in c]


def dense_bases(a, levels, k, symmetric, discount=1.0):
    """Explicit greedy compression of a recovered matrix."""
    u, v = [], []
    c = [None] * (levels + 1)
    for j in range(levels):
        nb = len(a) // (2 * k)
        blocks = a.reshape(nb, 2 * k, nb, 2 * k).transpose(0, 2, 1, 3)
        ii = np.arange(nb)
        if j == 0:
            c[0] = blocks[ii, ii].copy()
        else:
            b = blocks[ii, ii]
            pairs = np.empty((2 * nb, k, k))
            pairs[::2], pairs[1::2] = b[:, :k, k:], b[:, k:, :k]
            c[j] = pairs
        blocks[ii, ii] = 0
        if discount != 1.0:
            shifts = np.maximum(np.frexp(ii)[1] - 1, 0)
            wt = discount ** (0.5 * shifts[ii[:, None] ^ ii[None, :]])
            weighted = blocks * wt[..., None, None]
        else:
            weighted = blocks
        xr = weighted.transpose(0, 2, 1, 3).reshape(nb, 2 * k, -1)
        # SVD of the small Gram matrices suffices for the well-scaled inverse
        # model. eigh sorts the directions in ascending order.
        ub = np.linalg.eigh(xr @ tr(xr))[1][..., -k:]
        if symmetric:
            vb = ub
        else:
            xc = weighted.transpose(1, 3, 0, 2).reshape(nb, 2 * k, -1)
            vb = np.linalg.eigh(xc @ tr(xc))[1][..., -k:]
        u.append(ub)
        v.append(vb)
        a = ((tr(ub)[:, None] @ blocks) @ vb[None]).transpose(0, 2, 1, 3)
        a = np.ascontiguousarray(a.reshape(nb * k, nb * k))
    c[-1] = np.stack((a[:k, k:], a[k:, :k]))
    return u, v, c


def dense_capture(a, u, v, gradient=False):
    """Captured off-diagonal energy, with optional derivatives of the bases."""
    k = u[0].shape[-1]
    ii = []
    c = [None]
    tape = []
    for ub, vb in zip(u, v):
        nb, width = ub.shape[:2]
        b = a.reshape(nb, width, nb, width).transpose(0, 2, 1, 3)
        l = tr(ub)[:, None] @ b
        p = l @ vb[None]
        ids = np.arange(nb)
        ii.append(ids)
        c.append(p[ids, ids ^ 1])
        if gradient:
            tape.append((b, l))
        a = p.transpose(0, 2, 1, 3).reshape(nb * k, nb * k)
    f = 0.5 * sum(normsq(b) for b in c[1:])
    if not gradient:
        return f, c
    gu, gv = [None] * len(u), [None] * len(v)
    back = np.zeros_like(a)
    for j in range(len(u) - 1, -1, -1):
        ids, (b, l), ub, vb = ii[j], tape[j], u[j], v[j]
        nb, width = ub.shape[:2]
        g = back.reshape(nb, k, nb, k).transpose(0, 2, 1, 3)
        g[ids, ids ^ 1] += c[j + 1]
        gu[j] = np.sum((b @ vb[None]) @ tr(g), axis=1)
        gv[j] = np.sum(tr(l) @ g, axis=0)
        if j:
            back = ((ub[:, None] @ g) @ tr(vb)[None]).transpose(0, 2, 1, 3)
            back = back.reshape(nb * width, nb * width)
    return f, c, gu, gv


def polish_dense(a, u, v, c, symmetric, steps=16):
    """Line-searched optimization over the orthogonal nested bases."""
    leaf = c[0]
    k = u[0].shape[-1]

    def directions(bases, gs, co):
        metric = basis_metric(bases, co)
        typical = np.median(np.trace(metric[0], axis1=-2, axis2=-1)) / k
        out = []
        for g, b, m in zip(gs, bases, metric):
            val, vec = np.linalg.eigh(m)
            floor = np.maximum(val[..., -1:] * 0.04, typical * 0.002 + 1e-150)
            inverse = (vec * (1 / np.maximum(val, floor))[..., None, :]) @ tr(vec)
            out.append((g - b @ (tr(b) @ g)) @ inverse)
        return out

    def retract(b, d, alpha):
        out = []
        for x, h in zip(b, d):
            q, r = np.linalg.qr(x + alpha * h)
            sign = np.where(np.diagonal(r, axis1=-1, axis2=-2) < 0, -1, 1)
            out.append(q * sign[..., None, :])
        return out

    alpha = 0.7
    for _ in range(steps):
        if not time_for():
            break
        f, _, gu, gv = dense_capture(a, u, v, gradient=True)
        if symmetric:
            gu = [p + q for p, q in zip(gu, gv)]
        du = directions(u, gu, c)
        dv = du if symmetric else directions(v, gv, [tr(leaf)] + [tr(sibling(b)) for b in c[1:]])
        slope = sum(np.sum(g * h) for g, h in zip(gu, du))
        if not symmetric:
            slope += sum(np.sum(g * h) for g, h in zip(gv, dv))
        if slope <= max(abs(f) * 1e-13, 1e-250):
            break
        for _ in range(7):
            if not time_for():
                break
            up = retract(u, du, alpha)
            vp = up if symmetric else retract(v, dv, alpha)
            fp, cp = dense_capture(a, up, vp)
            if fp >= f + 1e-3 * alpha * slope:
                cp[0] = leaf
                u, v, c = up, vp, cp
                alpha = min(1.2, alpha * 1.25)
                break
            alpha *= 0.4
        else:
            break
    return u, v, c


def fit_wide(x, y, z, w, levels, k, symmetric, profile=0):
    s = min(x.shape[1], z.shape[1])
    r = min(2 * k, (s - 1) // 3)
    if r <= k:
        return None
    if profile == 1:
        ranks = [2 * k]
        for _ in range(levels - 1):
            parents = 2 * ranks[-1]
            ranks.append(min(2 * k, parents, max(k, s - parents - 1)))
        if ranks == [r] * levels:
            return None
    else:
        ranks = [r] * levels
    u, v = reused_bases(x, y, z, w, levels, ranks, symmetric, leaf_k=k)
    c = fit_coefficients(u, v, x, y, z, w, symmetric, steps=38)
    return u, v, c


def improve_dense(a, levels, k, symmetric, steps=16):
    base = dense_bases(a.copy(), levels, k, symmetric)
    if time_for(0.5):
        trial = dense_bases(a.copy(), levels, k, symmetric, discount=0.55)

        def energy(model):
            return sum(normsq(h) for h in model[2][1:])

        if energy(trial) > energy(base):
            base = trial
    return polish_dense(a, *base, symmetric, steps=steps)


def truncate_wide(model, levels, k, symmetric, steps=16):
    return improve_dense(materialize(model), levels, k, symmetric, steps)


def materialize(model):
    u, v, c = model
    n = c[0].shape[0] * c[0].shape[1]
    return apply(u, c, compress(v, np.eye(n)))


def try_banded_inverse(x, y, symmetric):
    """Fit a local model of A^{-1} and test it on held-out right sides."""
    n, s = x.shape
    hold = max(4, s // 6)
    train = s - hold
    max_width = min(25, (train - 3) // 2)
    if max_width < 2:
        return None
    idx = np.arange(n)
    yn = y[:, :train]
    xn = x[:, :train]
    for bw in sorted({2, min(5, max_width), min(9, max_width), min(15, max_width), max_width}):
        if not time_for(3.0):
            break
        offsets = np.arange(-bw, bw + 1)
        # At the two boundaries use full, shifted windows for the regression.
        starts = np.clip(idx - bw, 0, n - 2 * bw - 1)
        js = starts[:, None] + np.arange(len(offsets))
        q, r = np.linalg.qr(yn[js].transpose(0, 2, 1), mode="reduced")
        try:
            b = np.linalg.solve(r, (tr(q) @ xn[..., None]))[..., 0]
        except np.linalg.LinAlgError:
            continue
        test = (b[:, None, :] @ y[:, train:][js])[:, 0] - x[:, train:]
        if normsq(test) > 1e-16 * normsq(x[:, train:]):
            continue
        inv = np.zeros((n, n))
        inv[idx[:, None], js] = b
        if symmetric:
            inv = 0.5 * (inv + inv.T)
        a = linalg.solve(inv, np.eye(n), assume_a="sym" if symmetric else "gen",
                         overwrite_a=True, check_finite=False)
        if normsq(a @ x - y) < 1e-14 * normsq(y):
            return np.ascontiguousarray(0.5 * (a + a.T) if symmetric else a)
    return None


def try_joint_inverse(x, y, z, w):
    """Fit a wider inverse band using B(AX)=X and B^T(A^T Z)=Z."""
    n, s = x.shape
    q = s + z.shape[1]
    # The already-tested forward fits cover wider bands in the moderate regime.
    if q > 112:
        return None
    # A quick predictive screen avoids the heavier coupled fit on clearly
    # nonlocal inverses. It allows moderate truncation error at this width.
    bw0 = max(2, (s - 7) // 2)
    i = np.arange(n)[:, None]
    js = (i + np.arange(-bw0, bw0 + 1)[None]) % n
    ys = y[js, :-4].transpose(0, 2, 1)
    qy, ry = np.linalg.qr(ys, mode="reduced")
    narrow = np.linalg.solve(ry, tr(qy) @ x[:, :-4, None])[..., 0]
    trial = (narrow[:, None, :] @ y[js, -4:])[:, 0]
    threshold = 0.46 if EXTENDED_FIT else 0.34
    if normsq(trial - x[:, -4:]) > threshold * normsq(x[:, -4:]):
        return None

    bw = min(26, max(bw0 + 2, int(0.28 * q)))
    offs = np.arange(-bw, bw+1)
    js = (i + offs[None]) % n
    rev = np.arange(2*bw, -1, -1)
    hold = 2
    yf = np.ascontiguousarray(y[js, :-hold])
    wr = np.ascontiguousarray(w[js, :-hold])
    xf = x[:, :-hold]
    zr = z[:, :-hold]

    def transpose_band(h):
        return h[js, rev]

    def apply_band(b):
        return (b[:, None, :] @ yf)[:, 0], (transpose_band(b)[:, None, :] @ wr)[:, 0]

    def adj(f, g):
        left = (yf @ f[..., None])[..., 0]
        right = (wr @ g[..., None])[..., 0]
        return left + transpose_band(right)

    invdiag = np.sum(yf * yf, axis=-1) + transpose_band(np.sum(wr * wr, axis=-1))
    if EXTENDED_FIT:
        gram = yf @ tr(yf)
        ix = np.arange(gram.shape[-1])
        gram[:, ix, ix] = invdiag + 1e-10 * np.max(invdiag, axis=1, keepdims=True)
        block_inv = np.linalg.inv(gram)
    else:
        invdiag = 1 / np.maximum(invdiag, 1e-280)

    def precondition(h):
        return (block_inv @ h[..., None])[..., 0] if EXTENDED_FIT else invdiag * h

    b = np.zeros(js.shape)
    b[:, bw-bw0:bw+bw0+1] = narrow
    y0, w0 = apply_band(b)
    r = adj(xf - y0, zr - w0)
    p = precondition(r)
    rr = (p.ravel() @ r.ravel())
    start = rr
    for _ in range(155):
        if rr <= max(start * 1e-24, 1e-290) or not time_for(3.0):
            break
        a, h = apply_band(p)
        d = normsq(a) + normsq(h)
        if d <= 0:
            break
        alpha = rr / d
        b += alpha * p
        r -= alpha * adj(a, h)
        nxt = precondition(r)
        rr1 = (nxt.ravel() @ r.ravel())
        p = nxt + (rr1 / rr) * p
        rr = rr1
    final_f = (b[:, None, :] @ y[js, -hold:])[:, 0]
    final_r = (transpose_band(b)[:, None, :] @ w[js, -hold:])[:, 0]
    if normsq(final_f - x[:, -hold:]) + normsq(final_r - z[:, -hold:]) > (
        1e-15 * (normsq(x[:, -hold:]) + normsq(z[:, -hold:]))
    ):
        return None
    inverse = np.zeros((n, n))
    inverse[i, js] = b
    result = linalg.solve(inverse, np.eye(n), assume_a="gen", check_finite=False)
    if normsq(result @ x - y) + normsq(result.T @ z - w) < 1e-13 * (normsq(y) + normsq(w)):
        return np.ascontiguousarray(result)
    return None


def probe_deck(n, s, k, rng):
    """Isotropic probes with a sliding orthogonal neighborhood in index space."""
    g = rng.standard_normal((n, s))
    span = min(4 * k - 1, int(0.76 * s))
    if span < 2:
        return g
    for i in range(n):
        near = g[max(0, i - span):i]
        row = g[i]
        # Reprojection keeps the sliding frame stable after many updates.
        row -= (near @ row) @ near
        row -= (near @ row) @ near
        row /= np.linalg.norm(row)
    return g * s**0.5


def observations(oracle, rng):
    n, k = oracle.n, oracle.k
    first = oracle.left // 2
    xf = probe_deck(n, first, k, rng)
    yf = oracle.query(xf)
    probes = min(2, first)
    wt = oracle.query(xf[:, :probes], adjoint=True)
    symmetric = normsq(wt - yf[:, :probes]) <= 1e-22 * max(normsq(wt), 1e-280)
    if symmetric:
        new = probe_deck(n, oracle.left, k, rng)
        x = np.concatenate((xf, new), axis=1)
        y = np.concatenate((yf, oracle.query(new)), axis=1)
        z, w = x, y
    else:
        new = probe_deck(n, oracle.left, k, rng)
        z = np.concatenate((xf[:, :probes], new), axis=1)
        w = np.concatenate((wt, oracle.query(new, adjoint=True)), axis=1)
        x, y = xf, yf
    return (x, y, z, w), symmetric


def validation_residuals(model, x, y, z, w, symmetric):
    u, v, c = model
    r = apply(u, c, compress(v, x)) - y
    if symmetric:
        return (r,)
    return r, apply(v, c, compress(u, z), True) - w


def validation_error(model, x, y, z, w, symmetric):
    return sum(normsq(a) for a in validation_residuals(model, x, y, z, w, symmetric))


def blending_weight(reference, other):
    d = [b - a for a, b in zip(reference, other)]
    total = sum(normsq(a) for a in reference)
    denom = sum(normsq(a) for a in d)
    num = -sum(np.sum(a * b) for a, b in zip(reference, d))
    alpha = num / max(denom, 1e-280)
    if 0.18 < alpha < 0.86:
        blend = total - num * alpha
        raw = sum(normsq(a) for a in other)
        if blend < 0.98 * min(total, raw):
            return alpha, blend
    return 0.0, float("inf")


def fit_narrow(x, y, z, w, levels, k, symmetric):
    u, v = reused_bases(x, y, z, w, levels, k, symmetric)
    c = fit_coefficients(u, v, x, y, z, w, symmetric)
    return u, v, c


def finite_model(model):
    return all(np.isfinite(a).all() for part in model for a in part)


def leaf_fallback(x, y, levels, k, symmetric):
    # The zero inter-node couplings make this legal regardless of the leaf fit.
    nleaf, d = 1 << levels, 2 * k
    try:
        diag = y.reshape(nleaf, d, -1) @ np.linalg.pinv(
            x.reshape(nleaf, d, -1), rcond=1e-8
        )
        diag[~np.isfinite(diag)] = 0
        if symmetric:
            diag = 0.5 * diag + 0.5 * tr(diag)
    except NUMERICAL_ERROR:
        diag = np.zeros((nleaf, d, d))
    u = [np.broadcast_to(np.eye(d, k), (1 << j, d, k))
         for j in range(levels, 0, -1)]
    c = [diag] + [np.zeros((len(t), k, k)) for t in u]
    return u, u, c


def solve(oracle):
    global DEADLINE
    DEADLINE = START + min(24.5, oracle.time_limit - 4.0)
    n, levels, k = oracle.n, oracle.levels, oracle.k
    budget = oracle.left
    rng = np.random.default_rng(70469 + n * 19 + k * 173 + budget)
    all_data, symmetric = observations(oracle, rng)
    try:
        recovered = try_banded_inverse(*all_data[:2], symmetric)
        if recovered is None and not symmetric and time_for(4.0):
            recovered = try_joint_inverse(*all_data)
        if recovered is not None:
            result = improve_dense(recovered, levels, k, symmetric)
            if finite_model(result):
                return result
    except NUMERICAL_ERROR:
        pass

    # The excluded columns compare model classes. The chosen class is then
    # fitted again using every observation, without further oracle calls.
    cuts = [max(2, min(8, a.shape[1] // 14)) for a in all_data]
    train = tuple(a[:, :-s] for a, s in zip(all_data, cuts))
    test = tuple(a[:, -s:] for a, s in zip(all_data, cuts))
    try:
        base = fit_narrow(*train, levels, k, symmetric)
        if not finite_model(base):
            return leaf_fallback(*all_data[:2], levels, k, symmetric)
        base_residuals = validation_residuals(base, *test, symmetric)
        error = sum(normsq(a) for a in base_residuals)
    except NUMERICAL_ERROR:
        return leaf_fallback(*all_data[:2], levels, k, symmetric)

    best, choice, profile = base, "narrow", 0
    blend_candidate, blend_score = None, float("inf")
    for trial_profile in (0, 1):
        if not time_for(2.0):
            break
        try:
            wide = fit_wide(*train, levels, k, symmetric, profile=trial_profile)
            if wide is None:
                continue
            if EXTENDED_FIT:
                raw_residuals = validation_residuals(wide, *test, symmetric)
                a, score = blending_weight(base_residuals, raw_residuals)
                if score < blend_score:
                    blend_candidate, blend_score = (a, wide, trial_profile), score
            candidate = truncate_wide(wide, levels, k, symmetric, steps=7)
            risk = validation_error(candidate, *test, symmetric)
            if risk < 0.99 * error:
                best, error, choice, profile = candidate, risk, "wide", trial_profile
        except NUMERICAL_ERROR:
            continue
    if blend_candidate is not None and time_for(3.0):
        try:
            alpha, wide, trial_profile = blend_candidate
            dense = (1 - alpha) * materialize(base) + alpha * materialize(wide)
            candidate = improve_dense(dense, levels, k, symmetric, steps=7)
            risk = validation_error(candidate, *test, symmetric)
            if risk < 0.99 * error:
                best, error, choice, profile = candidate, risk, "blend", trial_profile
        except NUMERICAL_ERROR:
            pass
    if time_for(2.0):
        try:
            polished = refine_sketch(*base, *train, symmetric, iterations=(46, 28),
                                     ridge=0.01 if budget < 16 * k else 0.004)
            risk = validation_error(polished, *test, symmetric)
            if risk < 0.985 * error:
                best, choice = polished, "refined"
        except NUMERICAL_ERROR:
            pass
    if not time_for(2.0):
        return best
    try:
        if choice in ("wide", "blend"):
            model = fit_wide(*all_data, levels, k, symmetric, profile=profile)
            if choice == "blend" and model is not None:
                alpha = blend_candidate[0]
                narrow = fit_narrow(*all_data, levels, k, symmetric)
                dense = (1 - alpha) * materialize(narrow) + alpha * materialize(model)
                result = improve_dense(dense, levels, k, symmetric)
                return result if finite_model(result) else best
            result = truncate_wide(model, levels, k, symmetric) if model is not None else best
        else:
            result = fit_narrow(*all_data, levels, k, symmetric)
            if choice == "refined":
                result = refine_sketch(*result, *all_data, symmetric,
                                       iterations=(46, 28), ridge=0.009)
        return result if finite_model(result) else best
    except NUMERICAL_ERROR:
        return best


if __name__ == "__main__":
    oracle = Oracle()
    oracle.result(*solve(oracle))
