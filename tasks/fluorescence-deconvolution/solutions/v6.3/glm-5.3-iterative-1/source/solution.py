#!/usr/bin/env python3
"""3D fluorescence deconvolution under a tight CPU budget.

Forward model (reverse engineered from the public examples):
    y = clip( (A x) + n , 0 ),  A = 'same' linear convolution with zero extension
    n = Gaussian(0, sigma) + a signal dependent (Poisson) part with var ~ c/gain

Estimator (penalised maximum likelihood)
    min_{x>=0}  sum_i NLL_i((Ax)_i) + lam*TV(x) + mu*|x|_1
* censored ("tobit") Gaussian likelihood - about half of the voxels are clipped
  at zero; treating them as "the latent value was negative" instead of
  "observed zero" removes the positive background bias of plain least squares.
* per voxel variance sigma^2 + c/gain (heteroscedastic, refitted every 25 sweeps)
* anisotropic TV (separate l1 per axis - cheaper prox, same accuracy here) + l1
  + non negativity, solved by Chambolle-Pock primal dual with
  the data term in the dual (its conjugate is quadratic, so the very stiff
  1/sigma^2 curvature never slows the iteration down).

Then: a radial spectral low-pass (the MAP is too sharp at mid frequencies and
too noisy at high ones) and a global ML amplitude re-fit that undoes the
shrinkage of the l1/TV penalties.

Only numpy is imported (start-up time is part of the measured wall clock).
Convolutions are three dense mat-muls against folded banded Toeplitz matrices.
"""
import time
T0 = time.monotonic()          # as early as possible: start-up counts
import sys, os
import numpy as np

DT = np.float32

# --------------------------------------------------------------------------
def _toeplitz(kernel, n, flip):
    """R[j,m] = kernel[m + h - j] (convolution matrix along one axis),
    with the zero padding folded in. flip=True gives the adjoint/correlation."""
    w = kernel[::-1] if flip else kernel
    L = w.size; h = L // 2
    R = np.zeros((n, n), DT)
    for j in range(n):
        lo = max(0, j - h); hi = min(n - 1, j + h)
        if hi < lo:
            continue
        # m from lo..hi ; index m + h - j in [0, L-1]
        R[j, lo:hi + 1] = w[lo + h - j:hi + h - j + 1]
    return R

class SepOp(object):
    """3D convolution with a separable kernel = 3 dense banded mat-muls."""
    __slots__ = ('shape', 'R', 'Rt', 'Rf', 'Rft')
    def __init__(self, ks, shape):
        self.shape = shape
        self.R = []; self.Rt = []; self.Rf = []; self.Rft = []
        for a in range(3):
            R = _toeplitz(ks[a], shape[a], False)
            Rf = _toeplitz(ks[a], shape[a], True)
            self.R.append(R); self.Rt.append(np.ascontiguousarray(R.T))
            self.Rf.append(Rf); self.Rft.append(np.ascontiguousarray(Rf.T))
    def conv(self, x, R, Rt):
        n0, n1, n2 = self.shape
        r = np.matmul(Rt[0], x.reshape(n0, n1 * n2))
        r = np.matmul(Rt[1], r.reshape(n0, n1, n2))
        r = np.matmul(r.reshape(n0 * n1, n2), R[2])
        return r.reshape(self.shape)
    def fwd(self, x):
        return self.conv(x, self.R, self.Rt)
    def adj(self, y):
        return self.conv(y, self.Rf, self.Rft)

class FftOp(object):
    def __init__(self, psf, shape):
        p = np.asarray(psf, np.float64)
        self.shape = shape
        self.L = [p.shape[a] + shape[a] - 1 for a in range(3)]
        self.P = np.fft.rfftn(p, self.L)
        self.Pc = np.conj(self.P)
        self.sl = tuple([slice((p.shape[a] - 1) // 2, (p.shape[a] - 1) // 2 + shape[a]) for a in range(3)])
        self.z = np.zeros(self.L, np.float64)
    def _core(self, x, P):
        z = self.z; z[:] = 0.0
        z[:x.shape[0], :x.shape[1], :x.shape[2]] = x
        return np.fft.irfftn(np.fft.rfftn(z) * P, self.L)[self.sl]
    def fwd(self, x):
        return self._core(x, self.P)
    def adj(self, y):
        return self._core(y, self.Pc)

class SumOp(object):
    def __init__(self, ops):
        self.ops = ops
    def fwd(self, x):
        o = self.ops[0].fwd(x)
        for k in range(1, len(self.ops)):
            o += self.ops[k].fwd(x)
        return o
    def adj(self, y):
        o = self.ops[0].adj(y)
        for k in range(1, len(self.ops)):
            o += self.ops[k].adj(y)
        return o

def build_op(psf, shape):
    p = np.asarray(psf, np.float64)
    if p.ndim != 3 or any(p.shape[a] % 2 == 0 for a in range(3)):
        return FftOp(p, shape), 1
    mz = p.sum((1, 2)); my = p.sum((0, 2)); mx = p.sum((0, 1))
    err = np.abs(p - mz[:, None, None] * my[None, :, None] * mx[None, None, :]).max()
    scale = max(p.max(), 1e-30)
    if err <= 1e-6 * scale:
        return SepOp([mz, my, mx], shape), 2
    M = p.reshape(p.shape[0], -1)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    comps = []
    for i in range(min(3, S.size)):
        if S[i] < 1e-9 * S[0]:
            break
        a = U[:, i].copy()
        B = (S[i] * Vt[i]).reshape(p.shape[1], p.shape[2])
        U2, S2, V2t = np.linalg.svd(B, full_matrices=False)
        for j in range(min(2, S2.size)):
            if S2[j] < 1e-9 * max(S2[0], 1e-300):
                break
            comps.append((a, U2[:, j] * S2[j], V2t[j]))
    approx = np.zeros_like(p)
    for a, b, c in comps:
        approx += a[:, None, None] * b[None, :, None] * c[None, None, :]
    rel = np.abs(p - approx).max() / scale
    if rel < 1e-4 and 0 < len(comps) <= 6:
        return SumOp([SepOp([np.asarray(a, np.float64), np.asarray(b, np.float64),
                             np.asarray(c, np.float64)], shape) for a, b, c in comps]), 3
    return FftOp(p, shape), 1

# --------------------------------------------------------------------------
SQ2PI = 0.3989422804014327
_A1 = 0.254829592; _A2 = -0.284496736; _A3 = 1.421413741; _A4 = -1.453152027; _A5 = 1.061405429
_ERFINV25 = 0.225312053040160
_RSQ2 = 0.7071067811865476

def _erfc(x):
    t = 1.0 / (1.0 + 0.5 * x)
    poly = t * (_A1 + t * (_A2 + t * (_A3 + t * (_A4 + t * _A5))))
    return poly * np.exp(-x * x)

def estimate_sigma(obs):
    """Additive noise sigma from the CDF ratio of the clipped background:
    for a clipped Gaussian, n(0<v<=tau)/n(v==0) = erf(tau/(sigma*sqrt2))."""
    flat = obs.ravel()
    n = flat.size
    n0 = int((flat == 0.0).sum())
    if n0 < 8 or n0 > 0.98 * n:
        return float(np.sqrt(max(flat.var(), 1e-14)))
    k = n0 - 1 + max(1, int(round(0.25 * n0)))
    k = min(k, n - 1)
    tau = np.partition(flat, k)[k]
    if not (tau > 0.0):
        k2 = min(k + 1, n - 1)
        tau = np.partition(flat, k2)[k2]
    if not (tau > 0.0):
        return float(np.sqrt(max(flat.var(), 1e-14)))
    return float(tau / (1.4142135623730951 * _ERFINV25))

def _mills(c, s):
    """r = phi(t)/Q(t) with t=c/s >= 0 (inverse Mills ratio of the upper tail)."""
    t = c / s
    phi = np.exp(-0.5 * t * t) * SQ2PI
    small = t <= 3.0
    Q = np.where(small, 0.5 * _erfc(np.where(small, t, 0.0) * _RSQ2), 0.0)
    return np.where(small, phi / np.maximum(Q, 1e-300), t + 1.0 / np.maximum(t, 1e-30))

def irls_params(c32, y, sigma, gain):
    c = np.asarray(c32, np.float64)
    v = sigma * sigma + np.maximum(c, 0.0) / gain
    s = np.sqrt(v)
    r = _mills(c, s)
    lp = r / s
    lpp = lp * (lp - c / v)
    np.maximum(lpp, 1e-4 / (sigma * sigma), out=lpp)
    m = np.where(y > 0.0, y, c - lp / lpp)
    w = np.where(y > 0.0, 1.0 / v, lpp)
    return w, m

def ml_scale(c0, y, sigma, gain, iters=2):
    """Global amplitude re-fit: minimise sum_i NLL_i(alpha*c0_i) over alpha."""
    c0 = np.asarray(c0, np.float64)
    a = 1.0
    s2 = sigma * sigma
    for _ in range(iters):
        c = a * c0
        v = s2 + np.maximum(c, 0.0) / gain
        s = np.sqrt(v)
        r = _mills(c, s)
        pos = y > 0.0
        g = np.where(pos, (c - y) / v, r / s)
        lpp = np.where(pos, 1.0 / v, (r / s) * (r / s - c / v))
        np.maximum(lpp, 1e-4 / s2, out=lpp)
        Gp = float((g * c0).sum())
        Gpp = float((lpp * c0 * c0).sum())
        if Gpp <= 0.0:
            break
        a -= float(np.clip(Gp / Gpp, -0.5 * a, 0.5 * a))
        a = min(max(a, 1e-3), 20.0)
    return a

# --------------------------------------------------------------------------
def gradK(x, gz, gy, gx):
    gz[-1:] = 0.0; gy[:, -1:] = 0.0; gx[:, :, -1:] = 0.0
    np.subtract(x[1:, :, :], x[:-1, :, :], out=gz[:-1, :, :])
    np.subtract(x[:, 1:, :], x[:, :-1, :], out=gy[:, :-1, :])
    np.subtract(x[:, :, 1:], x[:, :, :-1], out=gx[:, :, :-1])

def KTadd(yz, yy, yx, out, tmp):
    np.subtract(yz[:-2, :, :], yz[1:-1, :, :], out=tmp[1:-1, :, :])
    tmp[0, :, :] = -yz[0, :, :]; tmp[-1, :, :] = yz[-2, :, :]
    out += tmp
    np.subtract(yy[:, :-2, :], yy[:, 1:-1, :], out=tmp[:, 1:-1, :])
    tmp[:, 0, :] = -yy[:, 0, :]; tmp[:, -1, :] = yy[:, -2, :]
    out += tmp
    np.subtract(yx[:, :, :-2], yx[:, :, 1:-1], out=tmp[:, :, 1:-1])
    tmp[:, :, 0] = -yx[:, :, 0]; tmp[:, :, -1] = yx[:, :, -2]
    out += tmp
    return out

def solve(op, m, w, lam, mu, iters, x0, irls=None, irls_every=25,
          tau=None, sig=None, nK2=13.0, deadline=None, clock=None):
    # mu may be a scalar or a per-voxel array (l1 weight)
    if tau is None:
        tau = sig = 1.0 / np.sqrt(nK2)
    x = np.array(x0, dtype=DT, copy=True)
    np.maximum(x, 0.0, out=x)
    p = np.zeros_like(x)
    uz = np.zeros_like(x); uy = np.zeros_like(x); ux = np.zeros_like(x)
    gz = np.zeros_like(x); gy = np.zeros_like(x); gx = np.zeros_like(x)
    prev = np.zeros_like(x); tmp = np.zeros_like(x)
    xb = x.copy()
    cw = (sig * w).astype(DT); icw = (1.0 / (1.0 + cw)).astype(DT); cwm = (cw * m).astype(DT)
    lamf = DT(lam)
    taum = (tau * mu).astype(DT) if isinstance(mu, np.ndarray) else DT(tau * mu)
    for k in range(iters):
        c = op.fwd(xb)
        np.multiply(c, cw, out=c); p += c; p -= cwm; p *= icw
        gradK(xb, gz, gy, gx)
        uz += gz; uy += gy; ux += gx
        np.clip(uz, -lamf, lamf, out=uz)
        np.clip(uy, -lamf, lamf, out=uy)
        np.clip(ux, -lamf, lamf, out=ux)
        g = op.adj(p)
        KTadd(uz, uy, ux, g, tmp)
        prev[:] = x
        np.multiply(g, -tau, out=g); x += g
        x -= taum
        np.maximum(x, 0.0, out=x)
        np.subtract(x, prev, out=xb); xb += x
        if irls is not None and irls_every and (k % irls_every) == irls_every - 1:
            c2 = op.fwd(x)
            nw, nm = irls(c2)
            w[:] = nw; m[:] = nm
            cw = (sig * w).astype(DT); icw = (1.0 / (1.0 + cw)).astype(DT); cwm = (cw * m).astype(DT)
        if deadline is not None and (k & 3) == 3 and clock() > deadline:
            break
    return x

# --------------------------------------------------------------------------
_PADW = 8
_WCACHE = {}

def spectral_lowpass(x, r0, width):
    """Radial Tukey low-pass applied through a padded FFT convolution."""
    n0, n1, n2 = x.shape
    key = (n0, n1, n2, r0, width)
    W = _WCACHE.get(key)
    if W is None:
        L = (n0 + 2 * _PADW, n1 + 2 * _PADW, n2 + 2 * _PADW)
        f0 = np.fft.fftfreq(L[0]); f1 = np.fft.fftfreq(L[1]); f2 = np.fft.rfftfreq(L[2])
        R = np.sqrt(f0[:, None, None] ** 2 + f1[None, :, None] ** 2 + f2[None, None, :] ** 2)
        r1 = r0 * (1.0 + width)
        W = np.where(R <= r0, 1.0, np.where(R >= r1, 0.0,
                                            0.5 * (1.0 + np.cos(np.pi * (R - r0) / (r1 - r0)))))
        _WCACHE[key] = W
    L = (n0 + 2 * _PADW, n1 + 2 * _PADW, n2 + 2 * _PADW)
    sl = (slice(_PADW, _PADW + n0), slice(_PADW, _PADW + n1), slice(_PADW, _PADW + n2))
    # periodic extension: structures that reach a face are not attenuated by the
    # filter (a zero extension darkens the rim, which showed up as a boundary bias)
    xp = np.pad(x, ((_PADW, _PADW),) * 3, mode='wrap')
    Yf = np.fft.rfftn(xp)
    out = np.fft.irfftn(Yf * W, L)[sl]
    return out

# --------------------------------------------------------------------------
def psf_sigma_geo(psf):
    """Geometric mean of the per-axis Gaussian widths of the psf (log-quadratic
    fit of each 1-D marginal)."""
    logs = []
    for a in range(3):
        n = int(psf.shape[a])
        marg = np.asarray(psf.sum(tuple(b for b in range(3) if b != a)), np.float64)
        idx = np.arange(n) - (n // 2)
        A = np.vstack([idx * idx, idx, np.ones(n)]).T
        m = np.maximum(marg, 1e-12)
        try:
            c, *_ = np.linalg.lstsq(A, np.log(m), rcond=None)
        except Exception:
            logs.append(1.5); continue
        logs.append(min(max(1.0 / np.sqrt(-2.0 * c[0]), 0.5), 4.0) if c[0] < -1e-9 else 1.5)
    return float(np.exp(np.mean(np.log(logs))))

def adaptive_lambda(psf):
    """Regularisation weight: the data term's spectral weight is w*|P(omega)|^2
    = w*exp(-omega^2 sigma^2), so the crossover with the TV term (which happens
    near the cut-off frequency) is psf-width dependent but noise independent."""
    sg = psf_sigma_geo(psf)
    lam = 0.0065 * np.exp(-1.106 * sg * sg)
    return float(min(max(lam, 1e-4), 1e-2))

# --------------------------------------------------------------------------
def postprocess(x, op, o, sigma, gain):
    """radial spectral low-pass (cut-off from the effective support volume) plus
    a global ML amplitude re-fit that undoes the l1/TV shrinkage."""
    x = np.asarray(x, np.float64)
    s1 = float(x.sum()); s2 = float((x * x).sum())
    veff = (s1 * s1) / s2 if s2 > 0.0 else 1e30
    r0 = 0.22 if veff < 400.0 else 0.18
    x = spectral_lowpass(x, r0, 1.5)
    np.maximum(x, 0.0, out=x)
    a = ml_scale(op.fwd(x), o, sigma, gain)
    return x * a


def run(inp, outp):
    with np.load(inp, allow_pickle=False) as data:
        obs = np.asarray(data['observed'], np.float64)
        psf = np.asarray(data['psf'], np.float64)
    o = obs
    sigma = estimate_sigma(o)
    sigma = min(max(sigma, 1e-7), 1e6)
    gain = 88.0 * (0.008 / sigma) ** 1.22
    gain = float(min(max(gain, 3.0), 5000.0))
    op, kind = build_op(psf, o.shape)
    lam = adaptive_lambda(psf)
    dl = None
    try:
        d = float(os.environ.get('DECONV_DEADLINE_MONOTONIC', '0') or 0)
    except Exception:
        d = 0.0
    if d > 0:
        dl = d - 0.06
    own = T0 + 0.33
    if dl is None or dl > own:
        dl = own
    clock = time.monotonic
    # l1 weight scaled by the local "coverage" A^T 1: the normal operator is
    # weaker near the faces, so an unweighted l1 over-shrinks there (this is
    # what produced the rim bias in the boundary cases)
    cov = np.asarray(op.adj(np.ones(o.shape, np.float64)), np.float64)
    np.clip(cov, 0.05, 1.0, out=cov)
    muarr = (0.01 * cov ** 0.7).astype(np.float64)
    x = o
    splits = (170, 60, 60) if kind == 2 else ((60, 25, 25) if kind == 3 else (28, 12, 12))
    for n in splits:
        if clock() > dl - 0.012:
            break
        w = np.full(o.shape, 1.0 / (sigma * sigma))
        m = o.copy()
        x = solve(op, m, w, lam, muarr, n, x,
                  irls=lambda c: irls_params(c, o, sigma, gain), irls_every=25,
                  deadline=dl, clock=clock)
        if clock() > dl + 0.03:
            break          # unexpectedly slow: save what we have, stay in budget
        x = postprocess(x, op, o, sigma, gain)
    x = np.asarray(x, np.float64)
    bad = ~np.isfinite(x)
    if bad.any():
        x = np.where(bad, 0.0, x)
    np.maximum(x, 0.0, out=x)
    np.save(outp, x.astype(np.float32))


def main():
    a = sys.argv
    if len(a) >= 3:
        try:
            run(a[1], a[2])
        except Exception:
            try:
                with np.load(a[1], allow_pickle=False) as data:
                    obs = np.asarray(data['observed'])
                np.save(a[2], np.maximum(obs, 0).astype(np.float32))
            except Exception:
                pass

if __name__ == '__main__':
    main()
