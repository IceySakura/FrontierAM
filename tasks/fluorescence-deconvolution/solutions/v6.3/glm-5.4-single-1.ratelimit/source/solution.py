#!/usr/bin/env python3
"""Three-dimensional fluorescence deconvolution.

Poisson Richardson-Lucy with an explicit fitted background component and
PSF-width dependent early stopping.  Single-threaded, no network access.
"""
import os
import sys
import time

import numpy as np


def _fft_mod():
    try:
        import scipy.fft as sf  # single precision transforms, faster than numpy
        return sf
    except Exception:  # pragma: no cover
        return np.fft


def _local_mean3(x):
    """3x3x3 box mean, zero-padded outside the volume (cheap noise estimate)."""
    s = np.zeros_like(x)
    c = np.zeros_like(x)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y = np.roll(np.roll(np.roll(x, dz, 0), dy, 1), dx, 2)
                valid = np.ones(x.shape, dtype=bool)
                if dz == -1:
                    valid[0] = False
                elif dz == 1:
                    valid[-1] = False
                if dy == -1:
                    valid[:, 0] = False
                elif dy == 1:
                    valid[:, -1] = False
                if dx == -1:
                    valid[:, :, 0] = False
                elif dx == 1:
                    valid[:, :, -1] = False
                s += y * valid
                c += valid
    return s / np.maximum(c, 1.0)


def _smooth_axis(x, axis, k):
    """Apply a symmetric 1-D kernel along one axis with edge replication."""
    n = x.shape[axis]
    half = len(k) // 2
    sl = [slice(None)] * 3
    out = np.zeros_like(x)
    for j, w in enumerate(k):
        off = j - half
        src = [slice(None)] * 3
        if off >= 0:
            src[axis] = slice(off, n)
            dst = [slice(None)] * 3
            dst[axis] = slice(0, n - off)
        else:
            src[axis] = slice(0, n + off)
            dst = [slice(None)] * 3
            dst[axis] = slice(-off, n)
        out[tuple(dst)] += w * x[tuple(src)]
    # Edge replication: add the weights of the taps that fell outside.
    left_missing = float(np.sum(k[:half]))
    right_missing = float(np.sum(k[half + 1:]))
    sl[axis] = 0
    out[tuple(sl)] += left_missing * x[tuple(sl)]
    sl[axis] = n - 1
    out[tuple(sl)] += right_missing * x[tuple(sl)]
    return out


def _gauss_kernel(sigma=0.4, radius=2):
    d = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (d / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _deconvolve(obs, psf, deadline):
    sf = _fft_mod()
    shape = obs.shape
    psf = np.asarray(psf, dtype=np.float64)
    psf = np.clip(psf, 0.0, None)
    psf = psf / max(float(psf.sum()), 1e-30)

    # PSF width (geometric mean of axis sigma), used for the stopping rule.
    q = psf
    idx = np.indices(q.shape, dtype=np.float64)
    ctr = [(idx[a] * q).sum() for a in range(3)]
    sig = np.array([
        np.sqrt(max(float(((idx[a] - ctr[a]) ** 2 * q).sum()), 1e-12))
        for a in range(3)
    ])
    sig_geo = float(np.prod(sig) ** (1.0 / 3.0))

    # Noise regime from the background fluctuation level.  The two regimes
    # differ by about a factor of three in Gaussian noise sigma.
    lm = _local_mean3(obs)
    dark = lm <= np.quantile(lm, 0.30)
    s30 = float(obs[dark].mean()) / 0.3989422804014327 if dark.any() else 0.0
    high_noise = s30 > 0.011

    nit = int(round((14.0 + 35.0 * (sig_geo - 1.15)) * (0.7 if high_noise else 1.0)))
    nit = max(4, min(nit, 60))

    # FFT sizes for exact zero-extended "same" convolution.
    pdim = psf.shape
    n = [shape[a] + pdim[a] - 1 for a in range(3)]
    # pad to a length that is a product of small primes (pocketfft-friendly)
    def nice(m):
        m = int(m)
        while True:
            k = m
            for p in (2, 3, 5, 7):
                while k % p == 0:
                    k //= p
            if k == 1:
                return m
            m += 1
    n = [nice(max(n[a], 8)) for a in range(3)]

    ppad = np.zeros(n, dtype=np.float32)
    ppad[:pdim[0], :pdim[1], :pdim[2]] = psf.astype(np.float32)
    P = sf.rfftn(ppad)

    off = [pdim[a] // 2 for a in range(3)]
    cen = tuple(slice(off[a], off[a] + shape[a]) for a in range(3))
    end = tuple(slice(0, shape[a]) for a in range(3))

    def fwd(x):
        xp = np.zeros(n, dtype=np.float32)
        xp[end] = x
        return sf.irfftn(sf.rfftn(xp) * P, s=n)[cen].astype(np.float32)

    def adj(y):
        yp = np.zeros(n, dtype=np.float32)
        yp[cen] = y
        return sf.irfftn(sf.rfftn(yp) * np.conj(P), s=n)[end].astype(np.float32)

    ones = np.ones(shape, dtype=np.float32)
    den = adj(ones)
    den = np.maximum(den, 1e-6).astype(np.float32)

    y = obs.astype(np.float32)
    b0 = 0.03
    x = np.full(shape, max(float(y.mean()) - b0, 1e-5), dtype=np.float32)
    b = float(b0)
    for _ in range(nit):
        a = fwd(x)
        denom = np.maximum(a + b, 1e-9)
        r = adj(y / denom)
        x = np.clip(x * (r / den), 0.0, 1.0).astype(np.float32)
        b = max(float(np.sum(y * b / denom)) / y.size, 0.0)
        if time.monotonic() > deadline:
            break

    # Mild edge-preserving smoothing: Gaussian sigma 0.4, separable 5-tap.
    k = _gauss_kernel(0.4, 2)
    for axis in range(3):
        x = _smooth_axis(x, axis, k)

    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    return x


def main():
    t0 = time.monotonic()
    deadline = t0 + 0.40
    env = os.environ.get("DECONV_DEADLINE_MONOTONIC")
    if env:
        try:
            deadline = float(env) - 0.06
        except ValueError:
            pass
    budget = os.environ.get("TIME_BUDGET_SECONDS")
    if budget:
        try:
            deadline = min(deadline, t0 + float(budget) - 0.10)
        except ValueError:
            pass

    if len(sys.argv) < 3:
        raise SystemExit("usage: solution.py INPUT OUTPUT")
    inp, outp = sys.argv[1], sys.argv[2]

    with np.load(inp, allow_pickle=False) as data:
        observed = np.asarray(data["observed"], dtype=np.float32)
        psf = np.asarray(data["psf"], dtype=np.float64)

    observed = np.nan_to_num(observed, nan=0.0, posinf=0.0, neginf=0.0)
    observed = np.clip(observed, 0.0, None)
    psf = np.nan_to_num(psf, nan=0.0, posinf=0.0, neginf=0.0)

    estimate = _deconvolve(observed, psf, deadline)
    estimate = np.asarray(estimate, dtype=np.float32)
    if estimate.shape != observed.shape:
        estimate = np.resize(estimate, observed.shape).astype(np.float32)
    estimate = np.nan_to_num(estimate, nan=0.0, posinf=0.0, neginf=0.0)
    estimate = np.clip(estimate, 0.0, 1.0)

    with open(outp, "wb") as f:
        np.save(f, estimate, allow_pickle=False)
        f.flush()


if __name__ == "__main__":
    main()
