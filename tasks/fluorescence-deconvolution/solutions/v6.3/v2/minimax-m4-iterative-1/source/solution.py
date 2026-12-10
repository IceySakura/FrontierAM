#!/usr/bin/env python3
"""3D fluorescence deconvolution under a 1.25 s wall-clock budget.

Model
-----
    y = clip( A x + noise , 0, inf ),  noise ~ Poisson(mu*g)/g - mu + N(0, s2)
    A = zero-extended 'same' convolution with the centred PSF

The reconstruction maximises the penalised likelihood of that censored
Poisson-Gaussian model (Tobit likelihood for the voxels clipped at zero) with a
second-order (Hessian) smoothness prior and a non-negativity constraint.  The
noise parameters and the regularisation strength are estimated from the data
itself (censored-normal maximum likelihood and Stein's unbiased risk estimate
on a linear Wiener surrogate).  The MAP estimate is then refined by a small
learned 3D CNN applied three times in cascade (see refine.npz / README.md).
"""
import os
import sys
import time

T_START = time.monotonic()

import numpy as np
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter, correlate1d
from scipy.optimize import fmin_l_bfgs_b
from scipy.special import log_ndtr

LOG_SQRT2PI = 0.9189385332046727
PRIOR_BC = 0
NSTAGE = 3


class _Deadline(Exception):
    pass


# --------------------------------------------------------------------------- #
# operators
# --------------------------------------------------------------------------- #
class Ops:
    """Exact zero-extended convolution on the native grid via a padded FFT."""

    def __init__(self, psf, shape):
        psf = np.asarray(psf, dtype=np.float64)
        self.N = tuple(int(s) for s in shape)
        r = [(s - 1) // 2 for s in psf.shape]
        P = tuple(n + 2 * rr for n, rr in zip(self.N, r))
        self.P = P
        pad = np.zeros(P, dtype=np.float64)
        sl = tuple(slice(rr, rr + s) for rr, s in zip(r, psf.shape))
        pad[sl] = psf
        for ax in range(3):
            pad = np.roll(pad, -(r[ax] + (psf.shape[ax] - 1) // 2), axis=ax)
        self.H = sfft.rfftn(pad).astype(np.complex64)
        self.Hc = np.conj(self.H)
        self.H2 = (self.H.real ** 2 + self.H.imag ** 2).astype(np.float32)
        self.crops = tuple(slice(rr, rr + n) for rr, n in zip(r, self.N))
        self.buf = np.zeros(P, dtype=np.float32)
        self._sens = None

    def fwd(self, x):
        buf = self.buf
        buf.fill(0)
        buf[self.crops] = x
        return sfft.irfftn(sfft.rfftn(buf) * self.H, s=self.P)[self.crops]

    def adj(self, y):
        buf = self.buf
        buf.fill(0)
        buf[self.crops] = y
        return sfft.irfftn(sfft.rfftn(buf) * self.Hc, s=self.P)[self.crops]

    def sensitivity(self):
        if self._sens is None:
            self._sens = np.maximum(self.adj(np.ones(self.N, dtype=np.float32)), 1e-6)
        return self._sens


# --------------------------------------------------------------------------- #
# priors (Neumann boundaries)
# --------------------------------------------------------------------------- #
_L1 = np.array([-1.0, 2.0, -1.0], dtype=np.float32)          # 1-D Neumann Laplacian


def lap3(x, out):
    """positive semi-definite 3-D Neumann Laplacian (-div grad), in place."""
    out[:] = 0
    out[1:] += x[1:]; out[:-1] += x[:-1]; out[1:] -= x[:-1]; out[:-1] -= x[1:]
    out[:, 1:] += x[:, 1:]; out[:, :-1] += x[:, :-1]; out[:, 1:] -= x[:, :-1]; out[:, :-1] -= x[:, 1:]
    out[:, :, 1:] += x[:, :, 1:]; out[:, :, :-1] += x[:, :, :-1]
    out[:, :, 1:] -= x[:, :, :-1]; out[:, :, :-1] -= x[:, :, 1:]
    return out


def hess_grad(x, out, tmp, tmp2):
    """gradient of 0.5*sum(hxx^2+hyy^2+hzz^2+hxy^2+hxz^2+hyz^2) = 0.5*(Lap^2 + sum_ax L_ax^2) x"""
    lap3(x, out)
    lap3(out, tmp)
    out += tmp
    for ax in range(3):
        correlate1d(x, _L1, axis=ax, output=tmp, mode='nearest')
        correlate1d(tmp, _L1, axis=ax, output=tmp2, mode='nearest')
        out += tmp2
    out *= 0.5
    return out


def _g_fwd(x, ax, out):
    out[...] = 0
    a = [slice(None)] * 3; b = [slice(None)] * 3
    a[ax] = slice(None, -1); b[ax] = slice(1, None)
    out[tuple(a)] = x[tuple(b)] - x[tuple(a)]
    return out


def _g_adj(h, ax, out):
    out[...] = 0
    a = [slice(None)] * 3; b = [slice(None)] * 3
    a[ax] = slice(None, -1); b[ax] = slice(1, None)
    out[tuple(a)] -= h[tuple(a)]
    out[tuple(b)] += h[tuple(a)]
    return out


def hess_grad_b(x, out, t1, t2):
    """second-order prior with one-sided boundary differences (alternative BC)."""
    out[...] = 0
    for ax in range(3):
        _g_fwd(x, ax, t1); _g_fwd(t1, ax, t2); _g_adj(t2, ax, t1); _g_adj(t1, ax, t2)
        out += t2
    for ax, ay in ((0, 1), (0, 2), (1, 2)):
        _g_fwd(x, ax, t1); _g_fwd(t1, ay, t2); _g_adj(t2, ay, t1); _g_adj(t1, ax, t2)
        out += t2
    return out


def symbols(P, prior):
    kx = 2 * np.pi * np.fft.fftfreq(P[0]); ky = 2 * np.pi * np.fft.fftfreq(P[1])
    kz = 2 * np.pi * np.fft.rfftfreq(P[2])
    sx = 4 * np.sin(kx / 2) ** 2; sy = 4 * np.sin(ky / 2) ** 2; sz = 4 * np.sin(kz / 2) ** 2
    SX, SY, SZ = np.meshgrid(sx, sy, sz, indexing='ij')
    if prior == 'grad':
        q = SX + SY + SZ
    else:
        q = SX ** 2 + SY ** 2 + SZ ** 2 + SX * SY + SX * SZ + SY * SZ
    return q.astype(np.float32)


# --------------------------------------------------------------------------- #
# noise model
# --------------------------------------------------------------------------- #
def highpass_var(y):
    d = []
    for ax in range(3):
        xm = np.moveaxis(y, ax, 0)
        d.append((xm[:-2] - 2 * xm[1:-1] + xm[2:]).ravel())
    d = np.concatenate(d)
    mad = np.median(np.abs(d - np.median(d))) / 0.67448975
    return float(mad * mad / 6.0)


def fit_censored(y, mu, a0, s20, iters=50, sub=6000):
    """ML fit of v = a*mu + s2 under the censored-normal model (y<=0 censored)."""
    yf = y.ravel(); muf = np.maximum(mu.ravel(), 0)
    step = max(1, yf.size // sub)
    idx = np.arange(0, yf.size, step)
    ys = yf[idx]; ms = muf[idx]
    pos = ys > 0
    yp = ys[pos]; mp = ms[pos]
    mz = ms[~pos]

    def nll(th):
        a = np.exp(th[0]); s2 = np.exp(th[1])
        v = a * mp + s2
        l = 0.5 * np.sum((yp - mp) ** 2 / v + np.log(v))
        if mz.size:
            l -= np.sum(log_ndtr(-mz / np.sqrt(a * mz + s2)))
        return l

    best = None
    a0 = min(max(float(a0), 1e-6), 1.0); s20 = min(max(float(s20), 1e-9), 1.0)
    for s in (1.0, 0.3):
        r = minimize_nm(nll, np.log(a0), np.log(s20) + np.log(s), iters)
        if best is None or r[1] < best[1]:
            best = r
    return float(np.exp(best[0][0])), float(np.exp(best[0][1]))


def minimize_nm(f, x0, y0, iters):
    """tiny Nelder-Mead on two parameters (keeps the dependency surface small)."""
    x0 = float(x0); y0 = float(y0)
    simplex = np.array([[x0, y0], [x0 + 0.5, y0], [x0, y0 + 0.5]])
    fs = np.array([f(simplex[0]), f(simplex[1]), f(simplex[2])])
    for _ in range(iters):
        o = np.argsort(fs)
        simplex = simplex[o]; fs = fs[o]
        c = 0.5 * (simplex[0] + simplex[1])
        xr = c + (c - simplex[2]); fr = f(xr)
        if fr < fs[0]:
            xe = c + 2 * (c - simplex[2]); fe = f(xe)
            if fe < fr:
                simplex[2] = xe; fs[2] = fe
            else:
                simplex[2] = xr; fs[2] = fr
        elif fr < fs[1]:
            simplex[2] = xr; fs[2] = fr
        else:
            xc = c + 0.5 * (simplex[2] - c); fc = f(xc)
            if fc < fs[2]:
                simplex[2] = xc; fs[2] = fc
            else:
                simplex[1] = 0.5 * (simplex[0] + simplex[1]); fs[1] = f(simplex[1])
                simplex[2] = 0.5 * (simplex[0] + simplex[2]); fs[2] = f(simplex[2])
    o = np.argsort(fs)
    return simplex[o][0], float(fs[o][0])


def decensor(y, mu, a, s2):
    """conditional expectation of the latent value for the clipped voxels."""
    yi = y.astype(np.float64).copy()
    z = yi <= 0
    if z.any():
        s = np.sqrt(a * np.maximum(mu[z], 0) + s2)
        t = np.maximum(mu[z], 0) / s
        mills = np.exp(-0.5 * t * t - LOG_SQRT2PI - log_ndtr(-t))
        yi[z] = mu[z] - s * mills
    return yi


def rough_noise(y):
    """first-pass noise estimate + smooth signal estimate (Tobit EM)."""
    vt = highpass_var(y)
    my = max(float(y.mean()), 1e-6)
    mu = np.maximum(gaussian_filter(y, 1.0), 1e-6)
    a = 0.3 * vt / my
    s2 = 0.7 * vt
    lo_a, hi_a = 1e-3, 0.5
    lo_s, hi_s = 1e-7, 20.0 * max(vt, 1e-12)
    for _ in range(2):
        a, s2 = fit_censored(y, mu, a, s2, iters=40)
        a = min(max(a, lo_a), hi_a)
        s2 = min(max(s2, lo_s), hi_s)
        # the total noise level cannot be far below the finest-scale estimate
        tot = a * my + s2
        if tot < 0.35 * vt:
            s2 = max(0.35 * vt - a * my, lo_s)
        yi = decensor(y, mu, a, s2)
        mu = np.maximum(gaussian_filter(yi, 1.0), 1e-6)
    return a, s2, mu


# --------------------------------------------------------------------------- #
# regularisation strength: SURE on the Wiener surrogate
# --------------------------------------------------------------------------- #
def sure_lambda(yi, ops, vbar, prior='hess', ngrid=25):
    P = ops.P
    buf = np.zeros(P, dtype=np.float32)
    buf[ops.crops] = yi
    Y = sfft.rfftn(buf)
    w = np.full(Y.shape, 2.0, dtype=np.float32); w[:, :, 0] = 1.0
    if P[2] % 2 == 0:
        w[:, :, -1] = 1.0
    q = symbols(P, prior)
    H2 = ops.H2
    frac = yi.size / float(np.prod(P))
    grid = np.logspace(-2.5, 3.0, ngrid)
    best = (grid[0], np.inf)
    for lam in grid:
        S = H2 / (H2 + lam * vbar * q + 1e-30)
        yh = sfft.irfftn(Y * S, s=P)[ops.crops]
        res = float(np.mean((yh - yi) ** 2))
        tr = frac * float(np.sum(w * S)) / yi.size
        s = res + 2 * vbar * tr
        if s < best[1]:
            best = (lam, s)
    return best[0]


def wiener(yi, ops, vbar, lam, prior='hess'):
    buf = np.zeros(ops.P, dtype=np.float32)
    buf[ops.crops] = yi
    Y = sfft.rfftn(buf)
    q = symbols(ops.P, prior)
    S = ops.H2 / (ops.H2 + lam * vbar * q + 1e-30)
    return sfft.irfftn(Y * S / np.conj(ops.H), s=ops.P)[ops.crops]


# --------------------------------------------------------------------------- #
# MAP solve
# --------------------------------------------------------------------------- #
class Data:
    def __init__(self, y, mu, a, s2):
        self.y = y
        v = (a * np.maximum(mu, 0) + s2).ravel()
        yf = y.ravel()
        self.ip = np.flatnonzero(yf > 0)
        self.ic = np.flatnonzero(yf <= 0)
        self.yp = yf[self.ip]
        self.ivp = 1.0 / v[self.ip]
        self.isp = 1.0 / np.sqrt(v[self.ip])
        self.isc = 1.0 / np.sqrt(v[self.ic])
        self.n = y.size

    def nll_grad(self, mu):
        m = mu.ravel()
        r = m[self.ip] - self.yp
        rp = r * self.ivp
        nll = 0.5 * float(np.dot(r, rp))
        g = np.empty(self.n, dtype=np.float64)
        g[self.ip] = rp
        if self.ic.size:
            t = m[self.ic] * self.isc
            ln = log_ndtr(-t)
            nll -= float(ln.sum())
            g[self.ic] = np.exp(-0.5 * t * t - LOG_SQRT2PI - ln) * self.isc
        return nll, g.reshape(self.y.shape)


class State:
    __slots__ = ('x', 'deadline', 'stop')

    def __init__(self, x, deadline):
        self.x = x
        self.deadline = deadline
        self.stop = False


def map_solve(y, ops, lam, a, s2, x0, state, maxiter=45, use_bounds=True):
    shape = y.shape
    out = np.empty(shape, dtype=np.float32)
    tmp = np.empty(shape, dtype=np.float32)
    tmp2 = np.empty(shape, dtype=np.float32)

    def round_solve(x, mu, iters):
        data = Data(y, mu, a, s2)
        n = y.size
        bounds = [(0.0, None)] * n if use_bounds else None

        def fg(xf):
            if time.monotonic() > state.deadline:
                raise _Deadline()
            xr = xf.reshape(shape)
            state.x = np.maximum(xr, 0)
            mu_ = ops.fwd(xr.astype(np.float32)).astype(np.float64)
            nll, gmu = data.nll_grad(mu_)
            hess_grad(xr.astype(np.float32), out, tmp, tmp2) if PRIOR_BC == 0 else hess_grad_b(xr.astype(np.float32), out, tmp, tmp2)
            grad = ops.adj(gmu.astype(np.float32)).astype(np.float64) + lam * out.astype(np.float64)
            return nll + 0.5 * lam * float(np.dot(xr.ravel(), out.astype(np.float64).ravel())), grad.ravel()

        try:
            xn, f, d = fmin_l_bfgs_b(fg, x.ravel(), bounds=bounds, factr=1e7, pgtol=1e-6,
                                     maxiter=iters, maxfun=2 * iters)
        except _Deadline:
            return state.x
        return np.maximum(xn.reshape(shape), 0)

    x = x0
    mu = np.maximum(ops.fwd(x.astype(np.float32)).astype(np.float64), 0)
    x = round_solve(x, mu, maxiter)
    return x


# --------------------------------------------------------------------------- #
# learned refinement (small 3D CNN, numpy/FFT inference)
# --------------------------------------------------------------------------- #
class RefineNet:
    """depthwise-separable 3D CNN evaluated with FFTs (matches train2.py)."""

    def __init__(self, path, N=32):
        wts = np.load(path, allow_pickle=False)
        self.N = N
        self.inp_w = np.asarray(wts['inp_w'], dtype=np.float32)[:, :, 0, 0, 0]
        self.inp_b = np.asarray(wts['inp_b'], dtype=np.float32)
        self.layers = []
        i = 0
        while ('dw%d_w' % i) in wts:
            w = np.asarray(wts['dw%d_w' % i], dtype=np.float32)[:, 0]      # (C,3,3,3)
            b = np.asarray(wts['dw%d_b' % i], dtype=np.float32)
            pw = np.asarray(wts['pw%d_w' % i], dtype=np.float32)[:, :, 0, 0, 0]
            pb = np.asarray(wts['pw%d_b' % i], dtype=np.float32)
            kern = np.zeros((w.shape[0], N, N, N), dtype=np.float32)
            kern[:, 1:4, 1:4, 1:4] = w[:, ::-1, ::-1, ::-1]
            kern = np.roll(kern, (-2, -2, -2), axis=(1, 2, 3))
            Kf = sfft.rfftn(kern, axes=(1, 2, 3)).astype(np.complex64)
            self.layers.append((Kf, b, pw, pb))
            i += 1

    def __call__(self, inp):
        N = self.N
        h = (self.inp_w @ inp.reshape(inp.shape[0], -1)).reshape(-1, N, N, N)
        h += self.inp_b[:, None, None, None]
        np.maximum(h, 0, out=h)
        L = len(self.layers)
        for li, (Kf, b, pw, pb) in enumerate(self.layers):
            Hf = sfft.rfftn(h, axes=(1, 2, 3))
            h = sfft.irfftn(Hf * Kf, s=(N, N, N), axes=(1, 2, 3))
            h += b[:, None, None, None]
            h = (pw @ h.reshape(h.shape[0], -1)).reshape(-1, N, N, N)
            h += pb[:, None, None, None]
            if li < L - 1:
                np.maximum(h, 0, out=h)
        return h[0]


def _std(c):
    m = float(c.mean()); sd = float(c.std())
    return (c - m) / (sd + 1e-6)


def refine_channels(xm, y, ops, a, s2, psf):
    """input channels of the refinement CNN (see train2.py)."""
    y64 = y.astype(np.float64)
    vbar = a * float(y64.mean()) + s2
    s = float(np.sqrt(np.mean(y64 * y64))) + 1e-12
    sv = np.sqrt(vbar)
    mu = np.maximum(ops.fwd(xm.astype(np.float32)).astype(np.float64), 0)
    pos = y64 > 0
    r = np.where(pos, (mu - y64) / vbar, 0.0)
    t = mu / sv
    ln = log_ndtr(-t)
    mills = np.exp(-0.5 * t * t - LOG_SQRT2PI - ln) / sv
    r = np.where(pos, r, mills)
    g = vbar * ops.adj(r.astype(np.float32)).astype(np.float64)
    zz, yy, xx = np.mgrid[-4:5, -4:5, -4:5]
    p = psf.astype(np.float64)
    fz = float(np.sqrt((p * zz ** 2).sum()) / 2.5)
    fxy = float(np.sqrt(0.5 * ((p * yy ** 2).sum() + (p * xx ** 2).sum())) / 1.5)
    nl = float(np.log10(vbar / (s * s) + 1e-12) / 2.0)
    one = np.ones(y64.shape, dtype=np.float32)
    ch = np.stack([_std(xm / s), _std(y64 / s), _std(mu / s), _std(g / s),
                   nl * one, pos.astype(np.float32), fz * one, fxy * one]).astype(np.float32)
    return ch, s


# --------------------------------------------------------------------------- #
def reconstruct(y, psf, budget, net=None):
    deadline = T_START + budget - (0.09 if net is not None else 0.0)
    ops = Ops(psf, y.shape)
    y64 = y.astype(np.float64)
    _t0 = time.monotonic()
    a, s2, mu = rough_noise(y64)
    _t1 = time.monotonic()
    yi = decensor(y64, mu, a, s2)
    vbar = a * float(mu.mean()) + s2
    lamW = sure_lambda(yi, ops, vbar)
    if os.environ.get('DECONV_DEBUG'):
        sys.stderr.write('noise %.3f sure %.3f (t=%.3f)\n' % (_t1 - _t0, time.monotonic() - _t1, time.monotonic() - T_START))
    x = np.maximum(wiener(yi, ops, vbar, lamW), 0).astype(np.float64)
    state = State(x, deadline)
    lam = 0.4 * lamW
    if time.monotonic() < deadline - 0.02:
        x = map_solve(y64, ops, lam, a, s2, x, state, maxiter=40)
    # refine the noise model with the current blurred estimate and continue
    if time.monotonic() < deadline - 0.06:
        mu2 = np.maximum(ops.fwd(x.astype(np.float32)).astype(np.float64), 0)
        a2, s2_2 = fit_censored(y64, mu2, a, s2, iters=40)
        if a2 > 0 and s2_2 > 0:
            a, s2 = a2, s2_2
        yi = decensor(y64, mu2, a, s2)
        vbar = a * float(mu2.mean()) + s2
        lamW = sure_lambda(yi, ops, vbar)
        lam = 0.4 * lamW
        if time.monotonic() < deadline - 0.02:
            x = map_solve(y64, ops, lam, a, s2, x, state, maxiter=40)
    x = np.maximum(x, 0)
    if net is not None:
        try:
            for _ in range(NSTAGE):
                ch, s = refine_channels(x, y, ops, a, s2, psf)
                x = np.maximum(x - s * net(ch).astype(np.float64), 0)
        except Exception as exc:
            sys.stderr.write('refine failed: %r\n' % (exc,))
    return x


def main():
    _dbg = os.environ.get('DECONV_DEBUG')
    argv = sys.argv
    inp, outp = argv[1], argv[2]
    budget = 1.25
    env = os.environ.get('TIME_BUDGET_SECONDS')
    if env:
        try:
            budget = float(env)
        except ValueError:
            pass
    dl = os.environ.get('DECONV_DEADLINE_MONOTONIC')
    if dl:
        try:
            budget = float(dl) - T_START
        except ValueError:
            pass
    soft = min(budget - 0.30, 0.70)
    with np.load(inp, allow_pickle=False) as d:
        y = np.asarray(d['observed'], dtype=np.float32)
        psf = np.asarray(d['psf'], dtype=np.float32)
    net = None
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'refine.npz')
        if os.path.exists(path) and y.ndim == 3 and y.shape[0] == y.shape[1] == y.shape[2]:
            net = RefineNet(path, N=int(y.shape[0]))
    except Exception as exc:
        sys.stderr.write('net load failed: %r\n' % (exc,))
    est = None
    try:
        est = reconstruct(y, psf, soft, net)
    except Exception as exc:  # pragma: no cover - safety net
        sys.stderr.write('fallback: %r\n' % (exc,))
        est = None
    if _dbg:
        sys.stderr.write('reconstruct done at %.3f\n' % (time.monotonic() - T_START))
    if est is None or not np.all(np.isfinite(est)):
        est = np.maximum(gaussian_filter(y.astype(np.float64), 1.0), 0)
    est = np.nan_to_num(np.asarray(est, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    est = np.maximum(est, 0).astype(np.float32)
    np.save(outp, est)
    if _dbg:
        sys.stderr.write('saved at %.3f\n' % (time.monotonic() - T_START))


if __name__ == '__main__':
    main()
