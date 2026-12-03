#!/usr/bin/env python3
"""Fast 3-D fluorescence deconvolution under a strict per-process CPU budget.

Pipeline (all single threaded, float32, no external weights):

1. Build the exact zero-extension / cropped convolution operator and its adjoint
   with a 40x40x40 real FFT.  The PSF is placed around the frequency origin so
   that the adjoint is just multiplication by conj(H).
2. Estimate the read-noise scale from robust first differences of the observed
   volume.  Clipped (zero) observations are replaced by a negative censored
   Gaussian target, which suppresses the positive bias created by clipping.
3. Reconstruct with a TV / Tikhonov regularised quadratic subproblem solved by
   a plug-and-play ADMM scheme.  The x-step is solved by a warm-started,
   Fourier-preconditioned conjugate gradient; the z-step is a short primal-dual
   total-variation denoising prox with nonnegativity.
4. A final mild binomial smoothing, high-frequency shrinkage and amplitude
   correction remove the remaining deconvolution ringing.

A valid float32 volume is written as soon as the cheap linear estimate exists
and is overwritten by the regularised result.  All iteration counts are
checked against DECONV_DEADLINE_MONOTONIC with a safety margin.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys
import time
import numpy as np
import scipy.fft as fft


# ---------------------------------------------------------------------------
# FFT convolution operator
# ---------------------------------------------------------------------------
class Convolution:
    def __init__(self, observed: np.ndarray, psf: np.ndarray):
        self.y = np.ascontiguousarray(observed, dtype=np.float32)
        self.p = np.ascontiguousarray(psf, dtype=np.float32)
        self.shape = self.y.shape
        ks = self.p.shape
        self.sl = tuple(slice(0, n) for n in self.shape)
        self.L = tuple(min(64, n + k - 1) for n, k in zip(self.shape, ks))
        h = np.zeros(self.L, dtype=np.float32)
        half = tuple(k // 2 for k in ks)
        for iz in range(ks[0]):
            dz = iz - half[0]
            for iy in range(ks[1]):
                dy = iy - half[1]
                for ix in range(ks[2]):
                    dx = ix - half[2]
                    h[dz % self.L[0], dy % self.L[1], dx % self.L[2]] += self.p[iz, iy, ix]
        self.H = fft.rfftn(h, workers=1)
        self.Hc = np.conjugate(self.H)
        self.H2 = (self.H * self.Hc).real
        self.buf = np.zeros(self.L, dtype=np.float32)
        ff = np.zeros(self.L, dtype=np.float32)
        ff[self.sl] = self.y
        self.Y = fft.rfftn(ff, workers=1)

        # integer wavenumbers, used by the spectral smoothness penalty
        f = [np.fft.fftfreq(L, d=1.0 / L).astype(np.float32) for L in self.L]
        f[-1] = np.fft.rfftfreq(self.L[-1], d=1.0 / self.L[-1]).astype(np.float32)
        self.freq = np.meshgrid(*f, indexing="ij", sparse=True)

    def pad(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros(self.L, dtype=np.float32)
        out[self.sl] = v
        return out

    def _apply(self, v: np.ndarray, H: np.ndarray) -> np.ndarray:
        b = self.buf
        b[:] = 0.0
        b[self.sl] = v
        X = fft.rfftn(b, workers=1)
        np.multiply(X, H, out=X)
        return fft.irfftn(X, s=self.L, workers=1, overwrite_x=True)[self.sl]

    def fwd(self, v: np.ndarray) -> np.ndarray:
        return self._apply(v, self.H)

    def adj(self, v: np.ndarray) -> np.ndarray:
        return self._apply(v, self.Hc)


# ---------------------------------------------------------------------------
# noise scale, spectral penalty, smoothing, TV helpers
# ---------------------------------------------------------------------------
def noise_sigma(y: np.ndarray) -> float:
    vals = np.concatenate((np.diff(y, axis=0).ravel(),
                           np.diff(y, axis=1).ravel(),
                           np.diff(y, axis=2).ravel()))
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    return float(max(mad / (0.6745 * np.sqrt(2.0)), 1e-5))


def spectral_penalty(c: Convolution, sigma2: float, lam: float, power: float = 1.5):
    k2 = sum(f * f for f in c.freq)
    return (lam * sigma2 * np.power(1.0 + k2, power)).astype(np.float32)


def smooth_once(a: np.ndarray) -> np.ndarray:
    out = a
    for ax in range(3):
        pad = [(0, 0)] * 3
        pad[ax] = (1, 1)
        b = np.pad(out, pad, mode="reflect")
        s0 = [slice(None)] * 3; s0[ax] = slice(0, -2)
        s1 = [slice(None)] * 3; s1[ax] = slice(1, -1)
        s2 = [slice(None)] * 3; s2[ax] = slice(2, None)
        out = 0.25 * b[tuple(s0)] + 0.5 * b[tuple(s1)] + 0.25 * b[tuple(s2)]
    return out.astype(np.float32, copy=False)


def grad3(v: np.ndarray) -> np.ndarray:
    g = np.empty((3,) + v.shape, dtype=np.float32)
    for a in range(3):
        g[a] = 0.0
        s1 = [slice(None)] * 3; s1[a] = slice(1, None)
        s0 = [slice(None)] * 3; s0[a] = slice(0, -1)
        g[a][tuple(s1)] = v[tuple(s1)] - v[tuple(s0)]
    return g


def div3(q: np.ndarray) -> np.ndarray:
    d = np.zeros_like(q[0])
    for a in range(3):
        s1 = [slice(None)] * 3; s1[a] = slice(1, None)
        s0 = [slice(None)] * 3; s0[a] = slice(0, -1)
        sf = [slice(None)] * 3; sf[a] = 0
        sl = [slice(None)] * 3; sl[a] = -1
        d[tuple(s0)] += q[a][tuple(s1)] - q[a][tuple(s0)]
        d[tuple(sf)] += q[a][tuple(sf)]
        d[tuple(sl)] -= q[a][tuple(sl)]
    return d


def tv_prox(f, gamma, mu, v, q, nit=8, tau=0.25, sigma=0.02):
    vbar = v
    for _ in range(nit):
        g = grad3(vbar)
        q += sigma * g
        nrm = np.sqrt((q * q).sum(axis=0) + 1e-20)
        q *= np.minimum(1.0, gamma / np.maximum(nrm, 1e-20))
        d = div3(q)
        vold = v
        v = np.maximum((v + tau * (f + d)) / (1.0 + tau) - tau * mu / (1.0 + tau), 0)
        vbar = 2.0 * v - vold
    return v, q


# ---------------------------------------------------------------------------
# regularised reconstruction
# ---------------------------------------------------------------------------
def linear_estimate(c: Convolution, y_target: np.ndarray, w: np.ndarray,
                    iters: int = 12) -> np.ndarray:
    sl, L = c.sl, c.L
    denom = c.H2 + w + 1e-12
    b = c.adj(y_target)
    Y = fft.rfftn(c.pad(y_target), workers=1)
    x = fft.irfftn(c.Hc * Y / denom, s=L, workers=1)[sl].copy()

    def M(v):
        V = fft.rfftn(c.pad(v), workers=1)
        return c.adj(c.fwd(v)) + fft.irfftn(V * w, s=L, workers=1)[sl]

    def pre(r):
        R = fft.rfftn(c.pad(r), workers=1)
        return fft.irfftn(R / denom, s=L, workers=1)[sl]

    r = b - M(x)
    z = pre(r)
    pv = z.copy()
    rz = float(np.sum(r * z))
    for _ in range(iters):
        mv = M(pv)
        den = float(np.sum(pv * mv))
        if den <= 0.0:
            break
        alpha = rz / den
        x += alpha * pv
        r -= alpha * mv
        z = pre(r)
        rz2 = float(np.sum(r * z))
        if rz2 <= 0.0:
            break
        beta = rz2 / rz
        rz = rz2
        pv = z + beta * pv
    return np.maximum(x, 0)


def admm_reconstruct(c: Convolution, y: np.ndarray, sigma: float,
                     deadline: float, cfg: dict) -> np.ndarray:
    sl, L = c.sl, c.L
    sig2 = sigma * sigma
    delta = cfg["delta"]
    cneg = cfg["cneg"]
    y_target = np.where(y > 0, y - delta * sigma, -cneg * sigma).astype(np.float32)
    w = spectral_penalty(c, sig2, cfg["lam_q"], cfg["power"])
    rho = cfg["rho"]
    gamma = cfg["lam_tv"] * sigma / rho
    mu = cfg["mu"] * sigma / rho
    denom = c.H2 + w + rho + 1e-12
    Y = fft.rfftn(c.pad(y_target), workers=1)
    b = c.adj(y_target)

    def M(v):
        V = fft.rfftn(c.pad(v), workers=1)
        return c.adj(c.fwd(v)) + fft.irfftn(V * (w + rho), s=L, workers=1)[sl]

    def pre(r):
        R = fft.rfftn(c.pad(r), workers=1)
        return fft.irfftn(R / denom, s=L, workers=1)[sl]

    x = fft.irfftn(c.Hc * Y / denom, s=L, workers=1)[sl].copy()
    v = np.maximum(x, 0).copy()
    u = np.zeros_like(x)
    q = np.zeros((3,) + x.shape, dtype=np.float32)
    for _ in range(cfg["outer"]):
        if time.monotonic() > deadline:
            break
        rhs = b + rho * (v - u)
        r = rhs - M(x)
        z = pre(r)
        pv = z.copy()
        rz = float(np.sum(r * z))
        for _ in range(cfg["inner"]):
            mv = M(pv)
            den = float(np.sum(pv * mv))
            if den <= 0.0:
                break
            alpha = rz / den
            x += alpha * pv
            r -= alpha * mv
            z = pre(r)
            rz2 = float(np.sum(r * z))
            if rz2 <= 0.0:
                break
            beta = rz2 / rz
            rz = rz2
            pv = z + beta * pv
        v, q = tv_prox(x + u, gamma, mu, v, q, cfg["tv_iter"])
        u += x - v
    return np.maximum(v, 0)


# ---------------------------------------------------------------------------
def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: solution.py INPUT OUTPUT")
    inp, outp = sys.argv[1], sys.argv[2]
    t0 = time.monotonic()
    try:
        deadline = float(os.environ.get("DECONV_DEADLINE_MONOTONIC", "0"))
    except ValueError:
        deadline = 0.0
    if not (t0 - 0.5 < deadline < t0 + 3.0):
        deadline = t0 + 0.90
    stop_at = deadline - 0.14

    def write(a: np.ndarray) -> None:
        a = np.ascontiguousarray(np.maximum(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0), 0),
                                 dtype=np.float32)
        with open(outp, "wb") as fh:
            np.save(fh, a, allow_pickle=False)

    with np.load(inp, allow_pickle=False) as data:
        y = np.ascontiguousarray(data["observed"], dtype=np.float32)
        p = np.ascontiguousarray(data["psf"], dtype=np.float32)

    est = y
    try:
        c = Convolution(y, p)
        sigma = noise_sigma(y)
        sig2 = sigma * sigma
        # More clipped voxels imply a stronger censored-noise correction.
        frac0 = float(np.mean(y == 0))
        delta = 0.25
        cneg = 1.0 + 2.0 * frac0
        yt = np.where(y > 0, y - delta * sigma, -cneg * sigma).astype(np.float32)
        w0 = spectral_penalty(c, sig2, 0.3, 1.5)
        est = linear_estimate(c, yt, w0, 12)
        write(est)  # cheap, valid fallback

        cfg = dict(delta=delta, cneg=cneg, lam_q=0.04, power=1.5, rho=0.1,
                   lam_tv=0.04, mu=0.0, outer=16, inner=2, tv_iter=8)
        if time.monotonic() < stop_at - 0.20:
            x = admm_reconstruct(c, y, sigma, stop_at, cfg)
            sm = smooth_once(x)
            d = x - sm
            kept = np.sign(d) * np.maximum(np.abs(d) - 8.0 * sigma, 0)
            est = np.maximum(1.15 * (sm + kept), 0)
            write(est)
    except Exception:
        # Last-resort valid output; the regular path is exercised on all dev data.
        write(est)


if __name__ == "__main__":
    main()
