#!/usr/bin/env python3
"""3-D fluorescence deconvolution: censored (Tobit) least squares + TV, Condat-Vu solver.

Usage: python3 -I -B solution.py INPUT.npz OUTPUT.npy
"""
import os
import sys
import time

T_START = time.monotonic()

import numpy as np
import scipy.fft as sf

# Regularisation rule (fitted on the public development cases):
#   lam = C0 * (sum psf^2)^ALPHA * v,  v = noise variance measured in the PSF stop-band
C0 = 34.3
ALPHA = 0.40
HUBER = 0.01   # Huber-TV threshold as a fraction of max(observed)
MAX_ITERS = 130
SAFETY = 0.30  # seconds kept free before the deadline for writing output and exiting
S_SCALE = 1.3  # read-noise sigma inflation in the censored likelihood (tuned on public cases)


def deadline():
    try:
        budget = float(os.environ.get('TIME_BUDGET_SECONDS', '1.25'))
        if not 0.2 < budget < 100:
            budget = 1.25
    except ValueError:
        budget = 1.25
    own = T_START + budget - 0.15  # interpreter startup happened before T_START
    d = os.environ.get('DECONV_DEADLINE_MONOTONIC')
    if d is not None:
        try:
            d = float(d)
            if T_START - 5.0 < d < T_START + 100.0:
                return min(d, own)
        except ValueError:
            pass
    return own


def stopband_noise_var(y, psf):
    """Mean noise variance from the spectrum where the OTF is negligible (pure noise)."""
    shp = y.shape
    k = np.zeros(shp, np.float64)
    ps = psf.shape
    sl = tuple(slice(0, min(p, s)) for p, s in zip(ps, shp))
    k[sl] = psf[sl]
    k = np.roll(k, [-(p // 2) for p in ps], axis=(0, 1, 2))
    H = np.abs(sf.rfftn(k))
    Y = sf.rfftn(y.astype(np.float64))
    fz = np.abs(np.fft.fftfreq(shp[0]))[:, None, None]
    fy = np.abs(np.fft.fftfreq(shp[1]))[None, :, None]
    fx = np.abs(np.fft.rfftfreq(shp[2]))[None, None, :]
    away = (fz >= 0.2) & (fy >= 0.2) & (fx >= 0.2)
    m = (H < 1e-3) & away
    if m.sum() < 50:
        if away.sum() >= 50:
            m = (H <= np.quantile(H[away], 0.25)) & away
        else:
            m = H <= np.quantile(H, 0.1)
    return float(np.mean(np.abs(Y[m]) ** 2) / y.size)


def box3(a):
    """3x3x3 mean filter with edge replication."""
    p = np.pad(a, 1, mode='edge')
    s = p[:-2] + p[1:-1] + p[2:]
    s = s[:, :-2] + s[:, 1:-1] + s[:, 2:]
    s = s[:, :, :-2] + s[:, :, 1:-1] + s[:, :, 2:]
    return s / 27.0


def read_noise_sigma(y, v):
    """Gaussian read-noise std from background voxels (clipped half-normal)."""
    z = (y <= 0).astype(np.float64)
    m = box3(z) >= 0.45
    if m.sum() > 100:
        s = float(np.sqrt(2.0 * np.mean(y[m].astype(np.float64) ** 2)))
    else:
        s = float(np.sqrt(v))
    return s


class Conv:
    """'same' linear convolution with zero extension, via zero-padded FFT."""

    def __init__(self, psf, shape, dtype):
        ps = psf.shape
        self.N = [sf.next_fast_len(s + p - 1, real=True) for s, p in zip(shape, ps)]
        k = np.zeros(self.N, np.float64)
        k[:ps[0], :ps[1], :ps[2]] = psf
        k = np.roll(k, [-(p // 2) for p in ps], axis=(0, 1, 2))
        P = sf.rfftn(k)
        ctype = np.complex64 if dtype == np.float32 else np.complex128
        self.P = P.astype(ctype)
        self.Pc = np.conj(P).astype(ctype)
        self.sl = tuple(slice(p // 2, p // 2 + s) for p, s in zip(ps, shape))
        self.buf = np.zeros(self.N, dtype)

    def _c(self, x, P):
        self.buf[self.sl] = x
        F = sf.rfftn(self.buf)
        F *= P
        return sf.irfftn(F, s=self.N)[self.sl]

    def A(self, x):
        return self._c(x, self.P)

    def AT(self, r):
        return self._c(r, self.Pc)


def solve(y, psf, t_end):
    dt = np.float32
    shape = y.shape
    v = max(stopband_noise_var(y, psf), 1e-14)
    s = read_noise_sigma(y, v)
    ymax = float(y.max())
    s = max(s * S_SCALE, 1e-4 * ymax, 1e-10)
    lam = C0 * float((psf.astype(np.float64) ** 2).sum()) ** ALPHA * v

    op = Conv(psf.astype(np.float64), shape, dt)
    yf = y.astype(dt)
    z0 = yf <= 0
    has_zero = bool(z0.any())

    # Condat-Vu: min_x>=0  sum_{y>0} (Ax-y)^2/2 + s^2 sum_{y=0} -log Phi(-Ax/s) + lam*TV(x)
    sig = dt(0.5 / 12.0)
    tau = dt(1.0 / (0.5 + 0.5))
    lam = dt(lam)
    sinv = dt(1.0 / s)
    s32 = dt(s)
    x = np.full(shape, max(float(yf.mean()), 0.0), dt)
    pz = np.zeros(shape, dt)
    py = np.zeros(shape, dt)
    px = np.zeros(shape, dt)
    d = np.zeros(shape, dt)
    g3 = np.zeros(shape, dt)
    # Huber-TV: dual prox shrink factor 1/(1 + sig*alpha/lam)
    hk = dt(1.0 / (1.0 + float(sig) * HUBER * ymax / float(lam))) if HUBER > 0 else None
    it_t = None
    for k in range(MAX_ITERS):
        t0 = time.monotonic()
        if it_t is not None and t0 + 1.5 * it_t > t_end:
            break
        mu = op.A(x)
        r = mu - yf
        if has_zero:
            zz = mu[z0] * sinv
            r[z0] = s32 * (dt(0.226) + dt(0.64) * zz + dt(0.33) * np.sqrt(zz * zz + dt(3.0)))
        g = op.AT(r)
        # divergence of p (= -grad^T p)
        d.fill(0)
        d[:-1] += pz[:-1]
        d[1:] -= pz[:-1]
        d[:, :-1] += py[:, :-1]
        d[:, 1:] -= py[:, :-1]
        d[:, :, :-1] += px[:, :, :-1]
        d[:, :, 1:] -= px[:, :, :-1]
        xn = x - tau * (g - d)
        np.maximum(xn, 0, out=xn)
        xb = 2 * xn - x
        pz[:-1] += sig * (xb[1:] - xb[:-1])
        py[:, :-1] += sig * (xb[:, 1:] - xb[:, :-1])
        px[:, :, :-1] += sig * (xb[:, :, 1:] - xb[:, :, :-1])
        if hk is not None:
            pz *= hk
            py *= hk
            px *= hk
        np.sqrt(pz * pz + py * py + px * px, out=g3)
        g3 /= lam
        np.maximum(g3, 1, out=g3)
        pz /= g3
        py /= g3
        px /= g3
        x = xn
        dt_it = time.monotonic() - t0
        it_t = dt_it if it_t is None else max(it_t * 0.9 + dt_it * 0.1, dt_it * 0.5)
    return x


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    t_end = deadline() - SAFETY
    with np.load(inp, allow_pickle=False) as data:
        y = np.asarray(data['observed'], dtype=np.float32)
        psf = np.asarray(data['psf'], dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(y, 0, out=y)
    out = None
    try:
        if float(y.max()) > 0 and np.all(np.isfinite(psf)) and float(psf.sum()) > 0:
            psf = np.maximum(psf, 0)
            psf = psf / psf.sum()
            out = solve(y, psf, t_end)
    except Exception as e:  # never fail a case: fall back to the observation
        print('solver error:', repr(e))
        out = None
    if out is None or out.shape != y.shape or not np.all(np.isfinite(out)):
        out = y.copy()
    out = np.maximum(np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0)
    with open(outp, 'wb') as f:
        np.save(f, out, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())


if __name__ == '__main__':
    main()
