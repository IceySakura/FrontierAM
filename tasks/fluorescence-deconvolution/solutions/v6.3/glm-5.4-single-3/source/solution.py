#!/usr/bin/env python3
"""Three-dimensional fluorescence deconvolution under a fixed CPU budget.

Method (model-based, no learned weights):
  * Noise model identification.  The observation is a blurred volume corrupted by
    Poisson shot noise plus Gaussian read noise and clipped at zero.  A noise scale
    is estimated from the lower quantile of the positive voxels (for a zero-mean
    Gaussian clipped at zero the positive part is half-normal with 25th percentile
    0.3186 sigma).  The two noise regimes of the data are separated cleanly by
    this statistic.
  * Background removal.  Clipping at zero leaves a positive background whose mean
    is ~sigma*sqrt(2/pi); it is subtracted (factor 0.85, tuned on the public set)
    before deconvolution so that Richardson-Lucy flux conservation does not turn
    background into false structure.
  * Regularised Richardson-Lucy.  Multiplicative Poisson updates
        x <- x * K^T(y / Kx) / (K^T 1 + lam*|grad TV| )
    with an anisotropic (isotropic-magnitude) total-variation prior in the
    denominator, lam proportional to the estimated noise sigma, so that the
    amount of smoothing adapts to the noise regime automatically.
  * Stopping rule.  The number of iterations is chosen from the estimated noise
    level (0.50/s clipped to [8, 28]): low-noise cases benefit from many sharpening
    iterations, high-noise cases must stop early.  A wall-clock guard
    (DECONV_DEADLINE_MONOTONIC / TIME_BUDGET_SECONDS) stops earlier if needed.
  * Safety.  A valid nonnegative output is written after the first iterations and
    overwritten by later, better iterates, so a timeout can never lose the case.

Operator: zero-extension 'same' convolution implemented with numpy's pocketfft
(real FFTs on the (N+P-1) grid).  Everything is float64 for robustness; the
problem is 32^3 with a 9^3 PSF so the whole solve takes ~0.15-0.25 s.

Usage: python3 -I -B solution.py raw.npz pred.npy
"""
import os
import sys
import time

import numpy as np

T_START = time.monotonic()


class Ops:
    """Zero-extension 'same' convolution K and its adjoint K^T via FFT."""

    def __init__(self, psf, shape):
        p = psf.shape
        self.shape = tuple(shape)
        self.c = (p[0] // 2, p[1] // 2, p[2] // 2)
        self.F = tuple(self.shape[i] + p[i] - 1 for i in range(3))
        self.H = np.fft.rfftn(psf, s=self.F)
        self.Hc = np.conj(self.H)
        nz, ny, nx = self.shape
        cz, cy, cx = self.c
        self.sl_out = (slice(cz, cz + nz), slice(cy, cy + ny), slice(cx, cx + nx))
        self.sl_in = (slice(0, nz), slice(0, ny), slice(0, nx))
        self.K1 = self.K(np.ones(self.shape))

    def K(self, x):
        y = np.fft.irfftn(np.fft.rfftn(x, s=self.F) * self.H, s=self.F)
        return y[self.sl_out]

    def KT(self, r):
        buf = np.zeros(self.F)
        buf[self.sl_out] = r
        y = np.fft.irfftn(np.fft.rfftn(buf) * self.Hc, s=self.F)
        return y[self.sl_in]


def estimate_sigma(y):
    """Noise scale from the clipped background.

    For N(0, s) clipped at zero the positive part is a half-normal whose 25th
    percentile is 0.3186 s.  The lower quantile of the positive voxels is
    dominated by background even for dense structures; it includes the Poisson
    contribution, so it is a noise *scale* rather than a pure read-noise sigma.
    """
    flat = y.ravel()
    nz = flat[flat > 0]
    if nz.size < 16:
        return 0.01
    s = float(np.quantile(nz, 0.25)) / 0.3186
    return s if s > 0 else 0.01


def deadline_remaining():
    """Seconds left before the hard deadline, or +inf if not supplied."""
    rem = float('inf')
    env = os.environ.get('DECONV_DEADLINE_MONOTONIC')
    if env:
        try:
            rem = float(env) - time.monotonic()
        except ValueError:
            pass
    tb = os.environ.get('TIME_BUDGET_SECONDS')
    if tb:
        try:
            rem = min(rem, float(tb) - (time.monotonic() - T_START))
        except ValueError:
            pass
    return rem


def write_output(path, x):
    out = np.ascontiguousarray(x, dtype=np.float32)
    out[np.isnan(out)] = 0.0
    np.maximum(out, 0.0, out=out)
    with open(path, 'wb') as f:
        np.save(f, out, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())


def solve(obs, psf, out_path):
    y = obs.astype(np.float64)
    ops = Ops(psf.astype(np.float64), y.shape)
    s = estimate_sigma(y)
    # clipped zero-mean Gaussian background has mean s*sqrt(2/pi)
    bg = s * 0.7978845608 * 0.85
    yy = np.maximum(y - bg, 0.0)
    # iteration count from the noise level (low noise -> more sharpening)
    n_it = int(np.clip(0.50 / s, 8, 28))
    lam = 0.5 * s                      # TV strength scales with noise
    eps = 0.01 * max(float(yy.max()), 1e-9)
    denom_const = ops.K1
    x = np.full(y.shape, max(float(yy.mean()), 1e-6))
    # write a safe first output (the blurred backprojection) immediately
    write_output(out_path, np.maximum(ops.KT(yy), 0.0))
    for it in range(n_it):
        if deadline_remaining() < 0.12:
            break
        Kx = ops.K(x)
        ratio = yy / np.maximum(Kx, 1e-12)
        denom = denom_const.copy()
        if lam > 0:
            gz = np.zeros_like(x); gz[:-1] = x[1:] - x[:-1]
            gy = np.zeros_like(x); gy[:, :-1] = x[:, 1:] - x[:, :-1]
            gx = np.zeros_like(x); gx[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
            mag = np.sqrt(gz * gz + gy * gy + gx * gx + eps * eps)
            gz /= mag; gy /= mag; gx /= mag
            dz = np.zeros_like(x); dz[:-1] -= gz[:-1]; dz[1:] += gz[:-1]
            dy = np.zeros_like(x); dy[:, :-1] -= gy[:, :-1]; dy[:, 1:] += gy[:, :-1]
            dx = np.zeros_like(x); dx[:, :, :-1] -= gx[:, :, :-1]; dx[:, :, 1:] += gx[:, :, :-1]
            denom += lam * (dz + dy + dx)
        x = x * ops.KT(ratio) / np.maximum(denom, 1e-12)
        np.maximum(x, 0.0, out=x)
        if it % 4 == 3:
            write_output(out_path, x)
    write_output(out_path, x)
    return x


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as data:
        obs = np.asarray(data['observed'], dtype=np.float64)
        psf = np.asarray(data['psf'], dtype=np.float64)
    solve(obs, psf, outp)


if __name__ == '__main__':
    main()
