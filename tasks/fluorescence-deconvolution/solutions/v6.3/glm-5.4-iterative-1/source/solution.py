#!/usr/bin/env python3
"""3-D fluorescence deconvolution (Poisson likelihood + TV, primal-dual).

Scale-normalised, noise-adaptive and deadline-aware; numpy only.
"""
import os, sys, time

for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

DT = np.float32

# ------------------------------------------------------------------ operator
def cp_decompose(P, tol=1e-6, maxrank=9, iters=60):
    P = np.asarray(P, dtype=np.float64)
    Z, Y, X = P.shape
    best = None
    for K in range(1, maxrank + 1):
        rng = np.random.default_rng(0)
        A = rng.random((Z, K)); B = rng.random((Y, K)); C = rng.random((X, K))
        for _ in range(iters if K > 1 else 1):
            KR = np.einsum('jr,sr->jsr', B, C).reshape(Y * X, K)
            A = np.linalg.lstsq(KR, P.reshape(Z, -1).T, rcond=None)[0].T
            KR = np.einsum('jr,sr->jsr', A, C).reshape(Z * X, K)
            B = np.linalg.lstsq(KR, P.transpose(1, 0, 2).reshape(Y, -1).T, rcond=None)[0].T
            KR = np.einsum('jr,sr->jsr', A, B).reshape(Z * Y, K)
            C = np.linalg.lstsq(KR, P.transpose(2, 0, 1).reshape(X, -1).T, rcond=None)[0].T
        R = np.einsum('zr,yr,xr->zyx', A, B, C)
        err = np.linalg.norm(R - P) / max(np.linalg.norm(P), 1e-30)
        if best is None or err < best[0]:
            best = (err, [(A[:, k].copy(), B[:, k].copy(), C[:, k].copy()) for k in range(K)])
        if err < tol:
            break
    return best


def band_matrix(k, n):
    c = len(k) // 2
    T = np.zeros((n, n))
    for j in range(len(k)):
        d = j - c
        if d >= 0:
            T[np.arange(n - d), np.arange(d, n)] = k[j]
        else:
            T[np.arange(-d, n), np.arange(0, n + d)] = k[j]
    return T


class Op:
    """Zero-padded centred 'same' convolution; separable when possible."""
    def __init__(self, psf, shape, dtype=DT):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.use_fft = False
        err, terms = cp_decompose(psf)
        self.err = err
        if err > 2e-5:
            self.use_fft = True
            self._setup_fft(psf)
            return
        Z, Y, X = self.shape
        self.Tz, self.Ty, self.Tx = [], [], []
        for (a, b, c) in terms:
            self.Tz.append(band_matrix(a, Z).astype(dtype))
            self.Ty.append(band_matrix(b, Y).astype(dtype))
            self.Tx.append(band_matrix(c, X).astype(dtype))
        self.TzT = [np.ascontiguousarray(t.T) for t in self.Tz]
        self.TyT = [np.ascontiguousarray(t.T) for t in self.Ty]
        self.TxT = [np.ascontiguousarray(t.T) for t in self.Tx]

    def _setup_fft(self, psf):
        Z, Y, X = self.shape
        kz, ky, kx = psf.shape
        self.cz, self.cy, self.cx = kz // 2, ky // 2, kx // 2
        nz, ny, nx = Z + kz - 1, Y + ky - 1, X + kx - 1
        self.fs = (nz, ny, nx)
        pf = np.zeros((nz, ny, nx)); pf[:kz, :ky, :kx] = psf
        self.otf = np.fft.rfftn(pf).astype(np.complex64)
        q = psf[::-1, ::-1, ::-1]
        qf = np.zeros((nz, ny, nx)); qf[:kz, :ky, :kx] = q
        self.otfT = np.fft.rfftn(qf).astype(np.complex64)

    def H(self, x):
        if self.use_fft:
            nz, ny, nx = self.fs
            xp = np.zeros((nz, ny, nx), DT); xp[:x.shape[0], :x.shape[1], :x.shape[2]] = x
            out = np.fft.irfftn(np.fft.rfftn(xp) * self.otf, s=self.fs)
            cz, cy, cx = self.cz, self.cy, self.cx
            return out[cz:cz + x.shape[0], cy:cy + x.shape[1], cx:cx + x.shape[2]].astype(DT)
        Z, Y, X = self.shape
        acc = None
        for Tz, Ty, Tx in zip(self.Tz, self.Ty, self.Tx):
            y = np.matmul(x.reshape(-1, X), Tx.T).reshape(Z, Y, X)
            y = np.matmul(Ty, y)
            y = np.matmul(Tz, y.reshape(Z, -1)).reshape(Z, Y, X)
            acc = y if acc is None else acc + y
        return acc

    def HT(self, y):
        if self.use_fft:
            nz, ny, nx = self.fs
            yp = np.zeros((nz, ny, nx), DT); yp[:y.shape[0], :y.shape[1], :y.shape[2]] = y
            out = np.fft.irfftn(np.fft.rfftn(yp) * self.otfT, s=self.fs)
            cz, cy, cx = self.cz, self.cy, self.cx
            return out[cz:cz + y.shape[0], cy:cy + y.shape[1], cx:cx + y.shape[2]].astype(DT)
        Z, Y, X = self.shape
        acc = None
        for Tz, Ty, Tx in zip(self.TzT, self.TyT, self.TxT):
            x = np.matmul(Tz, y.reshape(Z, -1)).reshape(Z, Y, X)
            x = np.matmul(Ty, x)
            x = np.matmul(x.reshape(-1, X), Tx.T).reshape(Z, Y, X)
            acc = x if acc is None else acc + x
        return acc


# ------------------------------------------------------------------- solver
def _grad(x, g):
    g0, g1, g2 = g
    np.subtract(x[1:], x[:-1], out=g0[:-1])
    np.subtract(x[:, 1:], x[:, :-1], out=g1[:, :-1])
    np.subtract(x[:, :, 1:], x[:, :, :-1], out=g2[:, :, :-1])


def _div(g, out):
    g0, g1, g2 = g
    out[...] = 0.0
    out[:-1] -= g0[:-1]; out[1:] += g0[:-1]
    out[:, :-1] -= g1[:, :-1]; out[:, 1:] += g1[:, :-1]
    out[:, :, :-1] -= g2[:, :, :-1]; out[:, :, 1:] += g2[:, :, :-1]


def solve_tv(op, y, lam2, niter, deadline=None, tau=0.25, sigma=0.25):
    shp = y.shape
    dt = y.dtype.type
    x = np.maximum(y, dt(1e-6)).astype(dt)
    p = np.zeros(shp, dt)
    q = [np.zeros(shp, dt) for _ in range(3)]
    g = [np.zeros(shp, dt) for _ in range(3)]
    tmp = np.zeros(shp, dt)
    xbar = x.copy()
    f_tau = dt(tau); f_sig = dt(sigma); f_l2 = dt(lam2)
    f4 = dt(4.0 * sigma)
    it = 0
    while it < niter:
        xold = x
        p += f_sig * op.H(xbar)
        a = 1.0 - p
        a *= a
        a += f4 * y
        np.sqrt(a, out=a)
        p += 1.0
        p -= a
        p *= 0.5
        _grad(xbar, g)
        nrm = np.zeros(shp, dt)
        for i in range(3):
            q[i] += f_sig * g[i]
            nrm += q[i] * q[i]
        np.sqrt(nrm, out=nrm)
        fac = np.minimum(1.0, f_l2 / np.maximum(nrm, dt(1e-30)))
        for i in range(3):
            q[i] *= fac
        _div(q, tmp)
        x = xold - f_tau * (op.HT(p) + tmp)
        np.maximum(x, dt(0.0), out=x)
        xbar = 2.0 * x - xold
        it += 1
        if deadline is not None and (it & 3) == 0 and time.monotonic() > deadline:
            break
    return x


def robust_scale(y):
    s = float(np.quantile(y, 0.995))
    if not np.isfinite(s) or s <= 0:
        s = float(y.max())
    if not np.isfinite(s) or s <= 0:
        s = 1.0
    return s


def _box(x, size):
    k = size // 2
    for ax in range(3):
        acc = np.zeros_like(x)
        for d in range(-k, k + 1):
            acc += np.roll(x, d, ax)
        x = acc / float(size)
    return x


def _box5(x):
    for ax in range(3):
        for _ in range(2):
            x = (np.roll(x, 1, ax) + x + np.roll(x, -1, ax)) / 3.0
    return x


def _gauss_smooth(y, sigma):
    n = y.shape[0]
    r = int(max(1, np.ceil(3.0 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    T = band_matrix(k, n)
    Z, Y, X = y.shape
    out = np.matmul(y.reshape(-1, X), T.T).reshape(Z, Y, X)
    out = np.matmul(T, out)
    out = np.matmul(T, out.reshape(Z, -1)).reshape(Z, Y, X)
    return out


def _smooth3(y):
    s = y
    for ax in range(3):
        s = (np.roll(s, 1, ax) + 2.0 * s + np.roll(s, -1, ax)) * 0.25
    return s


def _solve_tv(op, y, lam2, niter, deadline=None, tau=0.25, sd=0.25, sg=0.25):
    shp = y.shape
    dt = y.dtype.type
    x = np.maximum(y, dt(1e-6)).astype(dt)
    p = np.zeros(shp, dt)
    q = [np.zeros(shp, dt) for _ in range(3)]
    g = [np.zeros(shp, dt) for _ in range(3)]
    tmp = np.zeros(shp, dt)
    xbar = x.copy()
    f_tau = dt(tau); f_sd = dt(sd); f_sg = dt(sg); f_l2 = dt(lam2)
    f4 = dt(4.0 * sd)
    it = 0
    while it < niter:
        xold = x
        p += f_sd * op.H(xbar)
        a = 1.0 - p
        a *= a
        a += f4 * y
        np.sqrt(a, out=a)
        p += 1.0
        p -= a
        p *= 0.5
        _grad(xbar, g)
        nrm = np.zeros(shp, dt)
        for i in range(3):
            q[i] += f_sg * g[i]
            nrm += q[i] * q[i]
        np.sqrt(nrm, out=nrm)
        fac = np.minimum(1.0, f_l2 / np.maximum(nrm, dt(1e-30)))
        for i in range(3):
            q[i] *= fac
        _div(q, tmp)
        x = xold - f_tau * (op.HT(p) + tmp)
        np.maximum(x, dt(0.0), out=x)
        xbar = 2.0 * x - xold
        it += 1
        if deadline is not None and (it & 3) == 0 and time.monotonic() > deadline:
            break
    return x


def solve(observed, psf, deadline):
    """Poisson + TV deconvolution with a local SNR shrinkage.

    The TV weight is small (0.01) so the solver stays close to the maximum
    likelihood path; a 5^3 local signal-to-noise weight then suppresses the
    voxels whose estimate is not distinguishable from the noise, which is what
    actually minimises the normalised squared error.
    """
    y = np.asarray(observed, dtype=np.float64)
    y = np.where(np.isfinite(y), y, 0.0)
    y = np.maximum(y, 0.0)
    if y.max() <= 0.0:
        return np.zeros_like(y)
    s = robust_scale(y)
    yn = (y / s).astype(DT)
    op = Op(psf, y.shape, DT)
    x = _solve_tv(op, yn, 0.014, 90, deadline=deadline)
    xf = x.astype(np.float64) * s
    sig = float(np.std(yn - _smooth3(yn))) / 0.896
    m = _box(xf / s, 3)
    u = m / (4.4 * sig)
    w = 1.0 - np.exp(-u * u)
    out = 1.1 * xf * w
    out = np.where(np.isfinite(out), out, 0.0)
    out = np.minimum(out, 6.0 * s)
    return np.maximum(out, 0.0)


def main():
    t0 = time.monotonic()
    inp, outp = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as d:
        observed = np.asarray(d["observed"], dtype=np.float64)
        psf = np.asarray(d["psf"], dtype=np.float64)
    dl = os.environ.get("DECONV_DEADLINE_MONOTONIC")
    tb = os.environ.get("TIME_BUDGET_SECONDS")
    budget = None
    try:
        if tb is not None:
            budget = float(tb)
    except ValueError:
        budget = None
    if dl is not None:
        try:
            rem = float(dl) - t0
            budget = rem if budget is None else min(budget, rem)
        except ValueError:
            pass
    if budget is None or not np.isfinite(budget):
        budget = 0.5
    deadline = min(t0 + 0.70 * budget, t0 + 0.22)
    out = solve(observed, psf, deadline)
    np.save(outp, np.ascontiguousarray(out.astype(np.float32)))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
