#!/usr/bin/env python3
"""Fast model-based 3D fluorescence deconvolution.

The solver uses an exact FFT implementation of cropped, zero-extended 3D
convolution, regularized Richardson-Lucy updates and a noise-adaptive 3D
nonlocal-means polish.  It depends only on NumPy.  A contract-compliant
fallback output is written before the main computation, and every refined
array is installed with an atomic rename.
"""
import os

# Keep numerical libraries on the single available logical CPU.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'

import sys
import time
import numpy as np

START = time.monotonic()
try:
    DEADLINE = float(os.environ.get('DECONV_DEADLINE_MONOTONIC', ''))
except (TypeError, ValueError):
    try:
        DEADLINE = START + float(os.environ.get('TIME_BUDGET_SECONDS', '1.25'))
    except ValueError:
        DEADLINE = START + 1.25
# Leave time for the final write, closing files and normal interpreter shutdown.
SOFT_DEADLINE = min(DEADLINE - 0.16, START + 1.02)


def save_array(path, arr):
    """Atomically write one plain float32 .npy array."""
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, np.ascontiguousarray(arr, dtype=np.float32), allow_pickle=False)
        f.flush()
    os.replace(tmp, path)


class Operator:
    """H and its adjoint for `same` convolution with zero extension."""

    def __init__(self, psf, shape):
        self.n = tuple(s + k - 1 for s, k in zip(shape, psf.shape))
        self.c = tuple((k - 1) // 2 for k in psf.shape)
        sl = tuple(slice(0, k) for k in psf.shape)
        pp = np.zeros(self.n, np.float32)
        qq = np.zeros(self.n, np.float32)
        pp[sl] = psf
        qq[sl] = psf[tuple(slice(None, None, -1) for _ in psf.shape)]
        self.P = np.fft.rfftn(pp)
        self.Q = np.fft.rfftn(qq)
        self.buf = np.zeros(self.n, np.float32)
        norm = self.back(np.ones(shape, np.float32))
        self.norm = np.ascontiguousarray(norm, np.float32)
        self.norm_inv = np.reciprocal(np.maximum(norm, 1e-3)).astype(np.float32)

    def _apply(self, a, kernel):
        self.buf[:] = 0
        self.buf[tuple(slice(0, s) for s in a.shape)] = a
        z = np.fft.irfftn(np.fft.rfftn(self.buf) * kernel, s=self.n)
        sl = tuple(slice(c, c + s) for c, s in zip(self.c, a.shape))
        return np.ascontiguousarray(z[sl], dtype=np.float32)

    def forward(self, x):
        return self._apply(x, self.P)

    def back(self, r):
        return self._apply(r, self.Q)


_GAUSS_KERNELS = {}


def gaussian_filter(a, sigma):
    """Separable truncated Gaussian with edge extension."""
    key = round(float(sigma), 6)
    kernel = _GAUSS_KERNELS.get(key)
    if kernel is None:
        r = int(4.0 * sigma + 0.5)
        x = np.arange(-r, r + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (x / sigma) ** 2).astype(np.float32)
        kernel /= kernel.sum()
        _GAUSS_KERNELS[key] = kernel
    r = (len(kernel) - 1) // 2
    out = a
    for axis in range(a.ndim):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        ap = np.pad(out, pad, mode='edge')
        z = np.zeros_like(out, dtype=np.float32)
        for j, w in enumerate(kernel):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(j, j + out.shape[axis])
            z += w * ap[tuple(sl)]
        out = np.ascontiguousarray(z, dtype=np.float32)
    return out


def estimate_read_sigma(y):
    """Infer the read-noise scale from the zero-censored intensity tail.

    For a sparse background, positive values of a clipped zero-mean Gaussian
    follow a half-normal law; its lower quartile is about 0.32 sigma.  Signal
    and a smoothly varying background raise that quartile, so the estimate is
    moderated by the observed zero fraction and the overall lower quartile.
    """
    pos = y[y > 0]
    if pos.size < y.size // 100:
        return 0.0
    p25 = float(np.quantile(pos, 0.25))
    q25 = float(np.quantile(y, 0.25))
    zeros = float(np.mean(y == 0))
    sigma = 2.2 * p25 * min(zeros / 0.4, 1.15)
    sigma /= 1.0 + q25 / max(p25, 1e-6)
    return max(0.0, min(sigma, 0.25 * float(y.max())))


def estimate_gain(y):
    """Robust slope of high-pass noise variance against local intensity.

    Under Poisson photon noise, high-pass variance grows approximately as
    `gain * local intensity`; the slope is used to set the nonlocal-means
    range.  Also returns a robust intensity scale.
    """
    sm = gaussian_filter(y, 1.0)
    hp = y - sm
    edges = np.quantile(sm, [0.25, 0.5, 0.75])
    means, variances = [], []
    for b in range(4):
        m = (sm >= edges[2]) if b == 3 else (sm < edges[b])
        if 0 < b < 3:
            m &= (sm >= edges[b - 1])
        v = hp[m]
        if v.size > 64:
            med = np.median(v)
            mad = np.float64(1.4826) * np.median(np.abs(v - med))
            means.append(float(np.mean(sm[m])))
            variances.append(float(mad * mad))
    if len(means) >= 3:
        a = np.array(means, np.float64)
        b = np.array(variances, np.float64)
        da = a - a.mean()
        slope = float(np.dot(da, b - b.mean()) / max(float(np.dot(da, da)), 1e-12))
    else:
        slope = 0.0
    scale = max(float(np.quantile(y, 0.995)), 0.25 * float(y.max()), 1e-4)
    return float(np.clip(slope, 0.0, 0.5 * scale)), scale


def nlmeans3(x, h, radius=1, patch_sigma=0.7):
    """Small-shift 3D nonlocal means; patch distances are Gaussian averaged."""
    x = np.ascontiguousarray(x, np.float32)
    padded = np.pad(x, radius, mode='constant')
    acc = np.zeros_like(x)
    wsum = np.zeros_like(x)
    invh2 = np.float32(1.0 / max(float(h), 1e-7) ** 2)
    nz, ny, nx = x.shape
    for dz in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                v = padded[radius + dz:radius + dz + nz,
                           radius + dy:radius + dy + ny,
                           radius + dx:radius + dx + nx]
                d = x - v
                dist = gaussian_filter(d * d, patch_sigma)
                w = np.exp(-invh2 * dist).astype(np.float32)
                acc += w * v
                wsum += w
    return (acc / np.maximum(wsum, 1e-9)).astype(np.float32)


def adaptive_range(y, sigma, gain, a=0.5, b=0.7, low=0.005, high=0.09):
    h = a * sigma + b * np.sqrt(max(gain * float(np.mean(y)), 0.0))
    return float(np.clip(h, low, high))


def tv_polish(u, dt, steps=2):
    """Two short total-variation gradient steps with zero boundary flux."""
    u = np.ascontiguousarray(u, np.float32)
    for _ in range(steps):
        grads = []
        for axis in range(3):
            last = np.take(u, [-1], axis=axis)
            grads.append(np.diff(u, axis=axis, append=last).astype(np.float32, copy=False))
        norm = np.sqrt(sum(g * g for g in grads) + np.float32(1e-8))
        div = np.zeros_like(u)
        for axis, g in enumerate(grads):
            q = g / norm
            n = q.shape[axis]
            prev = np.take(q, np.arange(-1, n - 1), axis=axis, mode='clip')
            sl = [slice(None)] * 3
            sl[axis] = 0
            prev[tuple(sl)] = 0
            div += q - prev
        u = np.maximum(u + np.float32(dt) * div, 0).astype(np.float32)
    return u


def reconstruct(y, psf, sigma, gain, iterations=24, smooth=0.5,
                bg_factor=0.25, censor_factor=0.8):
    # Turn the clipped observation into an approximately unbiased pseudo-observation.
    z = (y - np.float32(bg_factor * sigma)).astype(np.float32)
    z[y == 0] = np.float32(-censor_factor * sigma)

    op = Operator(psf, y.shape)
    floor = np.float32(0.03 * float(np.mean(np.maximum(z, 0))))
    x = np.maximum(z + floor, 1e-5).astype(np.float32)
    eps = np.float32(max(1e-5, 0.15 * sigma))
    inv = op.norm_inv
    for k in range(iterations):
        if time.monotonic() >= SOFT_DEADLINE:
            break
        h = np.maximum(op.forward(x), eps)
        update = x * op.back(z / h) * inv
        if k % 2 == 0 or k == iterations - 1:
            update = gaussian_filter(update, smooth)
        x = np.maximum(update, 0).astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0).astype(np.float32)
    if time.monotonic() < SOFT_DEADLINE:
        x = np.maximum(gaussian_filter(x, 0.25), 0).astype(np.float32)
        x = tv_polish(x, 0.03 * sigma, 2)

    # A modest gain compensates for peak shrinkage from the smoothed updates.
    # The two NLM passes remove residual speckle while retaining thin structures.
    if time.monotonic() < DEADLINE - 0.11:
        x = np.float32(1.1) * x
        x = nlmeans3(x, adaptive_range(y, sigma, gain))
        if time.monotonic() < DEADLINE - 0.07:
            x = nlmeans3(x, 0.01)
    return np.nan_to_num(np.maximum(x, 0), nan=0.0, posinf=0.0,
                         neginf=0.0).astype(np.float32)


def main():
    if len(sys.argv) != 3:
        print('usage: solution.py INPUT OUTPUT', file=sys.stderr)
        return 0
    inp, out = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as data:
        y = np.ascontiguousarray(data['observed'], dtype=np.float32)
        psf = np.ascontiguousarray(data['psf'], dtype=np.float32)
    fallback = np.maximum(y, 0)
    try:
        sigma = estimate_read_sigma(y)
        gain, _scale = estimate_gain(y)
        fallback = np.maximum(y - np.float32(0.25 * sigma), 0).astype(np.float32)
        # Always leave a contract-compliant output on disk before heavy work.
        save_array(out, fallback)
        x = reconstruct(y, psf, sigma, gain)
        if time.monotonic() < DEADLINE - 0.045:
            save_array(out, x)
    except Exception as exc:  # never let a numerical edge case abort the process
        print('solver fallback:', type(exc).__name__, file=sys.stderr)
        try:
            save_array(out, fallback)
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
