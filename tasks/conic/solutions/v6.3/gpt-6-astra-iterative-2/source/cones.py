"""Cone algebra in the input's isometric svec coordinates."""
import numpy as np
import scipy
from scipy import sparse

SQRT2 = np.sqrt(2.)


def smat(v, d):
    j, i = np.tril_indices(d)
    a = np.zeros((d, d))
    a[i, j] = v / np.where(i == j, 1., SQRT2)
    a[j, i] = a[i, j]
    return a


def svec(a):
    j, i = np.tril_indices(a.shape[0])
    return a[i, j] * np.where(i == j, 1., SQRT2)


def soc_det(x):
    return x[..., 0] ** 2 - np.sum(x[..., 1:] ** 2, axis=-1)


def soc_jordan(x, y):
    out = x[..., :1] * y + y[..., :1] * x
    out[..., 0] = np.sum(x * y, axis=-1)
    return out


def soc_div(lam, r):
    t = (lam[:, 0] * r[:, 0] - np.sum(lam[:, 1:] * r[:, 1:], axis=1)) / soc_det(lam)
    v = (r[:, 1:] - lam[:, 1:] * t[:, None]) / lam[:, :1]
    return np.column_stack((t, v))


def exp_barrier(z):
    a, b, c = z.T
    log = np.log(-c / a)
    phi = b - a - a * log
    u = np.column_stack((-log, np.ones(len(a)), -a / c))
    g = -u / phi[:, None]
    g[:, 0] -= 1 / a
    g[:, 2] -= 1 / c
    T = np.zeros((len(a), 3, 3))
    T[:, 0, 0] = 1 / a
    T[:, 0, 2] = T[:, 2, 0] = -1 / c
    T[:, 2, 2] = a / c**2
    H = u[:, :, None] * u[:, None, :] / phi[:, None, None]**2 - T / phi[:, None, None]
    H[:, 0, 0] += 1 / a**2
    H[:, 2, 2] += 1 / c**2
    return g, H, (a, c, phi, u, T)


def exp_third(cache, h, k):
    a, c, phi, u, T = cache
    uh = np.sum(u * h, axis=1)
    uk = np.sum(u * k, axis=1)
    Th = np.einsum("ijk,ik->ij", T, h)
    Tk = np.einsum("ijk,ik->ij", T, k)
    hk = np.sum(h * Tk, axis=1)
    t3 = np.zeros_like(h)
    t3[:, 0] = -h[:, 0] * k[:, 0] / a**2 + h[:, 2] * k[:, 2] / c**2
    t3[:, 2] = (h[:, 0] * k[:, 2] + k[:, 0] * h[:, 2]) / c**2 - 2 * a * h[:, 2] * k[:, 2] / c**3
    out = -t3 / phi[:, None]
    out += (Th * uk[:, None] + Tk * uh[:, None] + u * hk[:, None]) / phi[:, None]**2
    out -= 2 * u * (uh * uk / phi**3)[:, None]
    out[:, 0] -= 2 * h[:, 0] * k[:, 0] / a**3
    out[:, 2] -= 2 * h[:, 2] * k[:, 2] / c**3
    return out


def exp_inverse(cache, rhs, mu):
    a, c, phi, u, T = cache
    matrix = rhs.ndim == 3
    if matrix:
        a, c, phi = a[:, None], c[:, None], phi[:, None]
        u = u[:, :, None]
    r0 = rhs[:, 0] - u[:, 0] * rhs[:, 1]
    r2 = rhs[:, 2] - u[:, 2] * rhs[:, 1]
    den = phi - 2 * a
    off = -a * a * c / den
    v0 = a * a * (phi - a) / den * r0 + off * r2
    v2 = c * c * (phi - a) / den * r2 + off * r0
    v1 = phi * phi * rhs[:, 1] - u[:, 0] * v0 - u[:, 2] * v2
    return np.stack((v0, v1, v2), axis=1) / mu


def exp_sqrt_inverse(cache, rhs, mu, transpose=False):
    a, c, phi, u, T = cache
    r00 = np.sqrt((phi - a) / phi) / (-a)
    r01 = (-a) / (c * np.sqrt(phi * (phi - a)))
    r11 = np.sqrt((phi - 2 * a) / (phi - a)) / c
    u0, u2 = u[:, 0], u[:, 2]
    if rhs.ndim == 3:
        r00, r01, r11 = r00[:, None], r01[:, None], r11[:, None]
        phi, u0, u2 = phi[:, None], u0[:, None], u2[:, None]
    if transpose:
        v2 = rhs[:, 1] / r11
        v0 = (rhs[:, 0] - r01 * v2) / r00
        v1 = phi * rhs[:, 2] - u0 * v0 - u2 * v2
    else:
        v2 = phi * rhs[:, 1]
        v0 = (rhs[:, 0] - u0 * rhs[:, 1]) / r00
        v1 = (rhs[:, 2] - u2 * rhs[:, 1] - r01 * v0) / r11
    return np.stack((v0, v1, v2), axis=1) / np.sqrt(mu)


class Cones:
    def __init__(self, spec):
        zero, pos, exp, soc = [], [], [], {}
        pos_sizes = []
        self.psd = []
        k = 0
        self.nu = 0
        self.blocks = []
        for c in spec:
            kind, d = c["type"], c["dim"]
            w = d * (d + 1) // 2 if kind == "psd" else d
            ix = np.arange(k, k + w)
            self.blocks.append((kind, d, ix))
            if kind == "zero":
                zero.append(ix)
            elif kind == "nonnegative":
                pos.append(ix)
                pos_sizes.append(d)
                self.nu += d
            elif kind == "soc":
                soc.setdefault(d, []).append(ix)
                self.nu += 1
            elif kind == "exponential":
                exp.append(ix)
                self.nu += 3
            elif kind == "psd":
                self.psd.append((d, ix))
                self.nu += d
            k += w
        self.m = k
        self.zero = np.concatenate(zero) if zero else np.empty(0, dtype=int)
        self.pos = np.concatenate(pos) if pos else np.empty(0, dtype=int)
        self.pos_starts = np.r_[0, np.cumsum(pos_sizes)[:-1]].astype(int)
        self.exp = np.array(exp, dtype=int).reshape(-1, 3)
        self.soc = [(d, np.array(ix)) for d, ix in soc.items()]
        mask = np.ones(k, dtype=bool)
        mask[self.zero] = False
        self.nz = np.flatnonzero(mask)
        self.soc_cache = []
        self.psd_cache = []
        self.exp_pd = False
        self.soc_lift = 32
        self.soc_spectral = False

    def initial(self):
        s, z = np.zeros(self.m), np.zeros(self.m)
        s[self.pos] = z[self.pos] = 1.
        for d, ix in self.soc:
            s[ix[:, 0]] = z[ix[:, 0]] = 1.
        if len(self.exp):
            s[self.exp] = [-1., 1., 2.]
            z[self.exp] = [-1., 0., 1.]
        for d, ix in self.psd:
            s[ix] = z[ix] = svec(np.eye(d))
        return s, z

    def row_scale(self, values):
        for d, ix in self.soc:
            values[ix] = np.max(values[ix], axis=1)[:, None]
        if len(self.exp):
            values[self.exp] = np.max(values[self.exp], axis=1)[:, None]
        for d, ix in self.psd:
            values[ix] = np.max(values[ix])
        return values

    def balance_exponential(self, s, z, mu):
        if not len(self.exp):
            return
        ss, zz = s[self.exp], z[self.exp]
        sn = np.maximum(np.max(np.abs(ss), axis=1), 1e-100)
        zn = np.maximum(np.max(np.abs(zz), axis=1), 1e-100)
        ss[:, 1] = np.maximum(ss[:, 1], 1e-15 * sn)
        ss[:, 2] = np.maximum(ss[:, 2], 1e-15 * sn)
        zz[:, 0] = np.minimum(zz[:, 0], -1e-15 * zn)
        zz[:, 2] = np.maximum(zz[:, 2], 1e-15 * zn)
        primal_margin = ss[:, 1] * (np.log(ss[:, 2]) - np.log(ss[:, 1])) - ss[:, 0]
        dual_margin = zz[:, 1] - zz[:, 0] - zz[:, 0] * (np.log(zz[:, 2]) - np.log(-zz[:, 0]))
        # Keep a block from reaching its curved boundary ahead of the path.
        ss[:, 0] -= np.maximum(1e-3 * mu / zn - primal_margin, 0.)
        zz[:, 1] += np.maximum(1e-3 * mu / sn - dual_margin, 0.)
        s[self.exp], z[self.exp] = ss, zz

    def update(self, s, z, mu):
        self.mu = mu
        self.s, self.z = s, z
        self.diag = s[self.pos] / z[self.pos]
        self.soc_cache = []
        for d, ix in self.soc:
            ss, zz = s[ix], z[ix]
            sd = np.sqrt(np.maximum(soc_det(ss), 1e-300))
            zd = np.sqrt(np.maximum(soc_det(zz), 1e-300))
            sb, zb = ss / sd[:, None], zz / zd[:, None]
            jzb = zb.copy()
            jzb[:, 1:] *= -1.
            w = (sb + jzb) / np.sqrt(2 * (1 + np.sum(sb * zb, axis=1)))[:, None]
            beta = sd / zd
            cache = (d, ix, w, beta)
            lam = self.soc_w(zz, cache)
            self.soc_cache.append((*cache, lam))
        if len(self.exp):
            self.eg, H, self.ecache = exp_barrier(z[self.exp])
            self.eH = mu * H
            self.eB = None
            if self.exp_pd:
                self.es, self.ez = s[self.exp], z[self.exp]
                self.et = np.sum(self.es * self.ez, axis=1)
                hz = -mu * self.eg
                self.eH += self.es[:, :, None] * self.es[:, None, :] / self.et[:, None, None]
                self.eH -= hz[:, :, None] * hz[:, None, :] / (3 * mu)
        self.psd_cache = []
        for d, ix in self.psd:
            S, Z = smat(s[ix], d), smat(z[ix], d)
            L = scipy.linalg.cholesky(S, lower=True, check_finite=False)
            D, U = scipy.linalg.eigh(L.T @ Z @ L, check_finite=False)
            D = np.maximum(D, 1e-300)
            R = (L @ U) * D[None, :] ** (-0.25)
            Ri = scipy.linalg.solve(R, np.eye(d), check_finite=False)
            V = Ri.T @ Ri
            W = R @ R.T
            self.psd_cache.append((d, ix, R, Ri, np.sqrt(D), V, W))

    @staticmethod
    def soc_w(v, cache, inv=False):
        d, ix, w, beta = cache[:4]
        wv = -w[:, 1:] if inv else w[:, 1:]
        dot = np.sum(wv * v[:, 1:], axis=1)
        out = np.empty_like(v)
        out[:, 0] = w[:, 0] * v[:, 0] + dot
        out[:, 1:] = v[:, 1:] + wv * (v[:, 0] + dot / (w[:, 0] + 1))[:, None]
        out *= (1 / np.sqrt(beta) if inv else np.sqrt(beta))[:, None]
        return out

    def exp_solve(self, rhs):
        if not self.exp_pd:
            return exp_inverse(self.ecache, rhs, self.mu)
        s, z, t = self.es, self.ez, self.et[:, None]
        if rhs.ndim == 3:
            s, z, t = s[:, :, None], z[:, :, None], t[:, :, None]
        zr = np.sum(z * rhs, axis=1, keepdims=True) / t
        u = exp_inverse(self.ecache, rhs - s * zr, self.mu)
        return u - z * (np.sum(s * u, axis=1, keepdims=True) / t) + z * zr

    def apply(self, v, inverse=False):
        out = np.zeros_like(v)
        out[self.pos] = v[self.pos] * (1 / self.diag if inverse else self.diag)
        for cache in self.soc_cache:
            d, ix, w, beta, lam = cache
            ww = w.copy()
            if inverse:
                ww[:, 1:] *= -1
            vv = v[ix]
            val = 2 * ww * np.sum(ww * vv, axis=1)[:, None] + vv
            val[:, 0] -= 2 * vv[:, 0]
            out[ix] = val * (1 / beta if inverse else beta)[:, None]
        if len(self.exp):
            if inverse:
                out[self.exp] = self.exp_solve(v[self.exp])
            else:
                out[self.exp] = np.einsum("ijk,ik->ij", self.eH, v[self.exp])
        for d, ix, R, Ri, lam, V, W in self.psd_cache:
            B = V if inverse else W
            out[ix] = svec(B @ smat(v[ix], d) @ B)
        return out

    def apply_matrix_inverse(self, A):
        out = np.zeros_like(A)
        out[self.pos] = A[self.pos] / self.diag[:, None]
        for cache in self.soc_cache:
            d, ix, w, beta, lam = cache
            ww = w.copy()
            ww[:, 1:] *= -1
            vv = A[ix]
            val = 2 * ww[:, :, None] * np.sum(ww[:, :, None] * vv, axis=1)[:, None, :] + vv
            val[:, 0] -= 2 * vv[:, 0]
            out[ix] = val / beta[:, None, None]
        if len(self.exp):
            out[self.exp] = self.exp_solve(A[self.exp])
        for d, ix, R, Ri, lam, V, W in self.psd_cache:
            j, i = np.tril_indices(d)
            fac = np.where(i == j, 1., SQRT2)
            mats = np.zeros((A.shape[1], d, d))
            mats[:, i, j] = A[ix].T / fac
            mats[:, j, i] = mats[:, i, j]
            mats = V @ mats @ V
            out[ix] = (mats[:, i, j] * fac).T
        return out

    def sqrt_inverse(self, v, transpose=False):
        matrix = v.ndim == 2
        A = v if matrix else v[:, None]
        out = np.zeros_like(A)
        out[self.pos] = A[self.pos] / np.sqrt(self.diag[:, None])
        for cache in self.soc_cache:
            d, ix, w, beta, lam = cache
            vv = A[ix]
            wv = -w[:, 1:]
            dot = np.sum(wv[:, :, None] * vv[:, 1:], axis=1)
            out[ix[:, 0]] = (w[:, :1] * vv[:, 0] + dot) / np.sqrt(beta[:, None])
            out[ix[:, 1:]] = (vv[:, 1:] + wv[:, :, None] * (vv[:, 0] + dot / (w[:, :1] + 1))[:, None, :]) / np.sqrt(beta[:, None, None])
        if len(self.exp):
            if self.exp_pd:
                if self.eB is None:
                    eye = np.broadcast_to(np.eye(3), self.eH.shape)
                    B = exp_sqrt_inverse(self.ecache, eye, self.mu)
                    Bs = np.einsum("ijk,ik->ij", B, self.es)
                    B -= Bs[:, :, None] * self.ez[:, None, :] / self.et[:, None, None]
                    C = np.concatenate((B, self.ez[:, None, :] / np.sqrt(self.et)[:, None, None]), axis=1)
                    _, self.eB = np.linalg.qr(C, mode="reduced")
                B = self.eB.swapaxes(1, 2) if transpose else self.eB
                out[self.exp] = B @ A[self.exp]
            else:
                out[self.exp] = exp_sqrt_inverse(self.ecache, A[self.exp], self.mu, transpose)
        for d, ix, R, Ri, lam, V, W in self.psd_cache:
            j, i = np.tril_indices(d)
            fac = np.where(i == j, 1., SQRT2)
            mats = np.zeros((A.shape[1], d, d))
            mats[:, i, j] = A[ix].T / fac
            mats[:, j, i] = mats[:, i, j]
            B = Ri.T if transpose else Ri
            mats = B @ mats @ B.T
            out[ix] = (mats[:, i, j] * fac).T
        return out if matrix else out[:, 0]

    def rhs(self, target, affine=None):
        out = -self.s.copy()
        out[self.zero] = 0.
        out[self.pos] += target / self.z[self.pos]
        if affine is not None:
            ds, dz = affine
            out[self.pos] -= ds[self.pos] * dz[self.pos] / self.z[self.pos]
        for cache in self.soc_cache:
            d, ix, w, beta, lam = cache
            r = np.zeros_like(lam)
            r[:, 0] = target
            if affine is not None:
                aa = self.soc_w(ds[ix], cache, inv=True)
                bb = self.soc_w(dz[ix], cache)
                r -= soc_jordan(aa, bb)
            out[ix] += self.soc_w(soc_div(lam, r), cache)
        if len(self.exp):
            out[self.exp] -= target * self.eg
            if affine is not None:
                vv = self.exp_solve(ds[self.exp])
                out[self.exp] += 0.5 * self.mu * exp_third(self.ecache, dz[self.exp], vv)
        for d, ix, R, Ri, lam, V, W in self.psd_cache:
            r = target * np.eye(d)
            if affine is not None:
                aa = Ri @ smat(ds[ix], d) @ Ri.T
                bb = R.T @ smat(dz[ix], d) @ R
                ab = aa @ bb
                r -= 0.5 * (ab + ab.T)
            r *= 2 / (lam[:, None] + lam[None, :])
            out[ix] += svec(R @ r @ R.T)
        return out

    def sparse_H(self):
        rows = [self.pos, self.zero]
        cols = [self.pos, self.zero]
        vals = [self.diag, np.zeros(len(self.zero))]
        lifts = []
        for d, ix, w, beta, lam in self.soc_cache:
            if d > self.soc_lift:
                diag = np.broadcast_to(beta[:, None], ix.shape).copy()
                if not self.soc_spectral:
                    diag[:, 0] *= -1.
                rows.append(ix.ravel())
                cols.append(ix.ravel())
                vals.append(diag.ravel())
                if self.soc_spectral:
                    radius = np.linalg.norm(w[:, 1:], axis=1)
                    unit = w[:, 1:] / np.maximum(radius[:, None], 1e-300)
                    root = w[:, 0] + radius
                    a = np.sqrt(beta * np.maximum(root * root - 1., 0.) / 2.)
                    b = np.sqrt(beta * np.maximum(1. - 1. / (root * root), 0.) / 2.)
                    lifts.append((ix, np.column_stack((a, a[:, None] * unit)), 1.))
                    lifts.append((ix, np.column_stack((b, -b[:, None] * unit)), -1.))
                else:
                    lifts.append((ix, np.sqrt(2 * beta)[:, None] * w, 1.))
            else:
                H = 2 * beta[:, None, None] * w[:, :, None] * w[:, None, :]
                diag = np.arange(d)
                H[:, diag, diag] += beta[:, None]
                H[:, 0, 0] -= 2 * beta
                rows.append(np.broadcast_to(ix[:, :, None], H.shape).ravel())
                cols.append(np.broadcast_to(ix[:, None, :], H.shape).ravel())
                vals.append(H.ravel())
        if len(self.exp):
            rows.append(np.broadcast_to(self.exp[:, :, None], self.eH.shape).ravel())
            cols.append(np.broadcast_to(self.exp[:, None, :], self.eH.shape).ravel())
            vals.append(self.eH.ravel())
        for d, ix, R, Ri, lam, V, W in self.psd_cache:
            j, i = np.tril_indices(d)
            fac = np.where(i == j, 1., SQRT2)
            H = W[i[:, None], i] * W[j[:, None], j]
            H += (W[i[:, None], j] * W[j[:, None], i]) * (i != j)
            H *= fac[:, None] / fac[None, :]
            rows.append(np.broadcast_to(ix[:, None], H.shape).ravel())
            cols.append(np.broadcast_to(ix[None, :], H.shape).ravel())
            vals.append(H.ravel())
        H = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(self.m, self.m))
        return H, lifts

    @staticmethod
    def positive_step(v, dv, alpha):
        neg = dv < 0.
        if np.any(neg):
            alpha = min(alpha, float(np.min(-v[neg] / dv[neg])))
        return alpha

    def step(self, ds, dz, alpha=1.):
        alpha = self.positive_step(self.s[self.pos], ds[self.pos], alpha)
        alpha = self.positive_step(self.z[self.pos], dz[self.pos], alpha)
        for cache in self.soc_cache:
            d, ix = cache[:2]
            for v, dv in ((self.s[ix], ds[ix]), (self.z[ix], dz[ix])):
                a = soc_det(dv)
                b = v[:, 0] * dv[:, 0] - np.sum(v[:, 1:] * dv[:, 1:], axis=1)
                c = soc_det(v)
                disc = np.maximum(b*b - a*c, 0.)
                root = np.sqrt(disc)
                den = -b + root
                bound = np.where(den > 0., c / den, np.inf)
                relevant = (a < 0.) | ((b < 0.) & (b*b > a*c))
                alpha = min(alpha, float(np.min(np.where(relevant, bound, np.inf))))
                alpha = self.positive_step(v[:, 0], dv[:, 0], alpha)
        for d, ix, R, Ri, lam, V, W in self.psd_cache:
            ilam = 1 / np.sqrt(lam)
            aa = Ri @ smat(ds[ix], d) @ Ri.T
            bb = R.T @ smat(dz[ix], d) @ R
            for mat in (aa, bb):
                mat *= ilam[:, None] * ilam[None, :]
                eig = scipy.linalg.eigh(mat, subset_by_index=[0, 0], eigvals_only=True, check_finite=False)[0]
                if eig < 0.:
                    alpha = min(alpha, -1 / eig)
        if len(self.exp):
            for _ in range(60):
                if self.exp_interior(self.s[self.exp] + alpha * ds[self.exp], False) and self.exp_interior(self.z[self.exp] + alpha * dz[self.exp], True):
                    break
                alpha *= 0.8
        return max(0., min(1., alpha))

    @staticmethod
    def exp_interior(v, dual=False):
        if dual:
            a, b, c = -v[:, 1], -v[:, 0], np.e * v[:, 2]
        else:
            a, b, c = v.T
        if np.any(b <= 0.) or np.any(c <= 0.):
            return False
        return bool(np.all(b * (np.log(c) - np.log(b)) - a > 0.))

    def defect(self, v, dual=False):
        out = 0.
        if len(self.zero) and not dual:
            out = min(1., np.max(np.abs(v[self.zero])))
        if len(self.pos):
            vp = v[self.pos]
            scale = np.maximum(1., np.maximum.reduceat(np.abs(vp), self.pos_starts))
            out = max(out, np.max(-np.minimum.reduceat(vp, self.pos_starts) / scale))
        for d, ix in self.soc:
            u = v[ix]
            scale = np.maximum(1., np.max(np.abs(u), axis=1))
            err = (np.linalg.norm(u[:, 1:], axis=1) - u[:, 0]) / scale
            out = max(out, np.max(err))
        if len(self.exp):
            u = v[self.exp]
            u = u / np.maximum(1., np.max(np.abs(u), axis=1))[:, None]
            a, b, c = (-u[:, 1], -u[:, 0], np.e * u[:, 2]) if dual else u.T
            err = np.maximum.reduce((np.abs(b), a, -c, np.zeros(len(a))))
            interior = (b > 0.) & (c > 0.)
            err[interior] = np.minimum(err[interior], np.maximum(
                0., a[interior] - b[interior] * (np.log(c[interior]) - np.log(b[interior]))))
            out = max(out, np.max(err))
        for d, ix in self.psd:
            u = v[ix]
            u = u / max(1., np.max(np.abs(u)))
            err = -scipy.linalg.eigh(smat(u, d), subset_by_index=[0, 0], eigvals_only=True, check_finite=False)[0]
            out = max(out, err)
        return float(out)
