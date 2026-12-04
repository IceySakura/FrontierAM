#!/usr/bin/env python3
"""Pure-NumPy inference for a compact learned linear deconvolution prior.

Only ``os`` and ``numpy`` are imported.  The module builds the same 13 base
channels as the offline NLM-baseline feature dataset (classical reconstruction,
debiased/raw observation, Gaussian-smoothed and residual channels, H and H^T
responses, boundary/noise/PSF constants), then augments them with sparse
3x3x3 stencils, local variance/edge statistics and pointwise interactions.
A single ridge dot product predicts the residual in units of q99.5(y).

``predict(observed, psf, classical)`` takes the current fine-RL + TV + NLM
classical reconstruction as its skip connection and returns a finite,
nonnegative float32 estimate.  ``build_feature_stack`` accepts an optional
object with research.Conv's forward/back/norm interface for offline training.
``_augment_base`` is used by the offline ridge trainer on cached base features.
"""

from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np

__all__ = ['predict', 'predict_with_weights', 'build_feature_stack',
           'load_weights', 'FFTConv', 'gaussian_filter3',
           'estimate_read_sigma', 'robust_scale', '_augment_base']

FEATURE_CLIP = 6.0
DEFAULT_DELTA_CLIP = 2.0
_WEIGHTS = None
_WEIGHTS_PATH = None
_GAUSS_KERNELS = {}
_FONES_CACHE = {}

BASE_NAMES = ['x', 'z', 'y', 'smooth_x', 'highpass_y', 'hT_residual',
              'hx', 'hT1_minus1', 'censor_mask', 'sigma_over_scale',
              'gain_over_scale', 'psf_z_std', 'psf_xy_std']
OFFSETS = [(1, 1, 1), (0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1),
           (1, 1, 0), (1, 1, 2)]
STENCIL_CHANNELS = [0, 1, 5, 6]


# ---------------------------------------------------------------------------
# Basic operators
# ---------------------------------------------------------------------------

def _gauss1d(sigma):
    s = float(sigma)
    key = round(s, 6)
    k = _GAUSS_KERNELS.get(key)
    if k is None:
        r = int(4.0 * s + 0.5)
        if r < 1:
            k = np.ones(1, np.float32)
        else:
            t = np.arange(-r, r + 1, dtype=np.float32)
            k = np.exp(-0.5 * (t / np.float32(s)) ** 2).astype(np.float32)
            k /= k.sum()
        _GAUSS_KERNELS[key] = k
    return k


def gaussian_filter3(a, sigma):
    """Separable truncated Gaussian with edge extension; 3D or (C,Z,Y,X)."""
    a = np.asarray(a, np.float32)
    k = _gauss1d(sigma)
    r = (len(k) - 1) // 2
    if r == 0:
        return np.ascontiguousarray(a, np.float32)
    axes = (1, 2, 3) if a.ndim == 4 else (0, 1, 2)
    out = a
    for axis in axes:
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode='edge')
        n = out.shape[axis]
        base = [slice(None)] * a.ndim
        acc = np.zeros(out.shape, np.float32)
        for j, w in enumerate(k):
            sl = list(base)
            sl[axis] = slice(j, j + n)
            acc += np.float32(w) * p[tuple(sl)]
        out = acc
    return np.ascontiguousarray(out, np.float32)


def _padded_ones(shape, n):
    key = (tuple(shape), tuple(n))
    F = _FONES_CACHE.get(key)
    if F is None:
        a = np.zeros(n, np.float32)
        a[:shape[0], :shape[1], :shape[2]] = 1
        F = np.fft.rfftn(a)
        _FONES_CACHE[key] = F
    return F


class FFTConv:
    """NumPy-only exact zero-extended H / H^T wrapper (research.Conv port)."""

    def __init__(self, psf, shape, norm_floor=1e-3):
        p = np.asarray(psf, np.float32)
        self.shape = tuple(int(s) for s in shape)
        self.n = tuple(s + k - 1 for s, k in zip(self.shape, p.shape))
        self.c = tuple((k - 1) // 2 for k in p.shape)
        sl = tuple(slice(0, k) for k in p.shape)
        pp = np.zeros(self.n, np.float32)
        qq = np.zeros(self.n, np.float32)
        pp[sl] = p
        qq[sl] = p[(slice(None, None, -1),) * 3]
        self.P = np.fft.rfftn(pp)
        self.Q = np.fft.rfftn(qq)
        self.buf = np.zeros(self.n, np.float32)
        self.Fones = _padded_ones(self.shape, self.n)
        self.norm = np.ascontiguousarray(
            self._crop(np.fft.irfftn(self.Fones * self.Q, s=self.n)), np.float32)
        self.norm_inv = np.reciprocal(np.maximum(self.norm, np.float32(norm_floor))).astype(np.float32)

    def _pad(self, a):
        self.buf[:] = 0
        self.buf[:a.shape[0], :a.shape[1], :a.shape[2]] = a
        return self.buf

    def _crop(self, z):
        return z[self.c[0]:self.c[0] + self.shape[0],
                 self.c[1]:self.c[1] + self.shape[1],
                 self.c[2]:self.c[2] + self.shape[2]]

    def _apply(self, a, kernel):
        z = np.fft.irfftn(np.fft.rfftn(self._pad(np.asarray(a, np.float32))) * kernel,
                          s=self.n)
        return np.ascontiguousarray(self._crop(z), np.float32)

    def forward(self, x):
        return self._apply(x, self.P)

    def back(self, r):
        return self._apply(r, self.Q)


def estimate_read_sigma(y):
    pos = y[y > 0]
    if pos.size < y.size // 100:
        return 0.0
    p25 = float(np.quantile(pos, 0.25))
    q25 = float(np.quantile(y, 0.25))
    zeros = float(np.mean(y == 0))
    sigma = 2.2 * p25 * min(zeros / 0.4, 1.15)
    sigma /= 1.0 + q25 / max(p25, 1e-6)
    return max(0.0, min(sigma, 0.25 * float(y.max())))


def robust_scale(y):
    """Robust q99.5 intensity scale with a max-based lower bound."""
    y = np.asarray(y, np.float32)
    return float(max(np.quantile(y, 0.995), 0.25 * float(y.max()), 1e-4))


def estimate_noise(y, smooth_y):
    """Gain proxy and q99.5 scale, matching the offline NLM feature dataset."""
    hp = (np.asarray(y, np.float32) - np.asarray(smooth_y, np.float32)).ravel()
    sm = np.asarray(smooth_y, np.float32).ravel()
    edges = np.quantile(sm, [0.25, 0.5, 0.75])
    means, variances = [], []
    for b in range(4):
        m = (sm >= edges[2]) if b == 3 else (sm < edges[b])
        if 0 < b < 3:
            m &= (sm >= edges[b - 1])
        v = hp[m]
        if v.size > 64:
            med = float(np.median(v))
            mad = 1.4826 * float(np.median(np.abs(v - med)))
            means.append(float(np.mean(sm[m])))
            variances.append(mad * mad)
    if len(means) >= 3:
        A = np.asarray(means, np.float64)
        B = np.asarray(variances, np.float64)
        slope = float(np.dot(A - A.mean(), B - B.mean()) /
                      max(float(np.dot(A - A.mean(), A - A.mean())), 1e-12))
    else:
        slope = 0.0
    scale = robust_scale(y)
    return float(np.clip(slope, 0.0, 0.5 * scale)), scale


def _psf_summary(psf):
    p = np.maximum(np.asarray(psf, np.float64), 0)
    s = float(p.sum())
    if s <= 0:
        return 1.0, 1.0
    zz, yy, xx = np.mgrid[:p.shape[0], :p.shape[1], :p.shape[2]]
    cz = float((zz * p).sum() / s)
    cy = float((yy * p).sum() / s)
    cx = float((xx * p).sum() / s)
    mz = float((((zz - cz) ** 2) * p).sum() / s)
    mxy = float(((((yy - cy) ** 2 + (xx - cx) ** 2) * p).sum() / s) / 2.0)
    return float(np.sqrt(max(mz, 1e-6))), float(np.sqrt(max(mxy, 1e-6)))


# ---------------------------------------------------------------------------
# Compact feature stack
# ---------------------------------------------------------------------------

def build_base13(observed, psf, classical, conv=None):
    """Return the exact 13-channel NLM-baseline feature stack and info."""
    y = np.ascontiguousarray(observed, np.float32)
    x = np.ascontiguousarray(classical, np.float32)
    if x.shape != y.shape:
        raise ValueError('shape mismatch')
    sig = estimate_read_sigma(y)
    z = (y - np.float32(0.25 * sig)).astype(np.float32)
    z[y == 0] = np.float32(-0.8 * sig)
    C = conv if conv is not None else FFTConv(psf, y.shape)
    # One 4D call smooths raw observation and classical reconstruction together.
    sm = gaussian_filter3(np.stack([y, x]), 1.0)
    smooth_y, smooth_x = sm[0], sm[1]
    gain, scale = estimate_noise(y, smooth_y)
    sf = np.float32(scale)
    hx = C.forward(x)
    ht = C.back(z - hx)
    sz, sxy = _psf_summary(psf)
    f = np.empty((13,) + y.shape, np.float32)
    f[0] = x / sf
    f[1] = z / sf
    f[2] = y / sf
    f[3] = smooth_x / sf
    f[4] = np.clip((y - smooth_y) / sf, -2.0, 2.0)
    f[5] = np.clip(ht / sf, -4.0, 4.0)
    f[6] = hx / sf
    f[7] = np.asarray(C.norm, np.float32) - 1.0
    f[8] = (y == 0)
    f[9] = np.float32(sig / scale)
    f[10] = np.float32(gain / scale)
    f[11] = np.float32(sz / 3.0)
    f[12] = np.float32(sxy / 3.0)
    info = dict(scale=scale, sigma=sig, gain=gain, classical=x, conv=C,
                names=list(BASE_NAMES))
    return f, info


def _augment_base(base):
    """Add sparse 3x3x3 stencils, local statistics and pointwise features."""
    b = np.asarray(base, np.float32)
    Z, Y, X = b.shape[1:]
    x, z, y, sx, hp, ht, hx, norm, cens, sig, gain, pz, pxy = b[:13]
    sel = np.stack([b[k] for k in STENCIL_CHANNELS])  # (4,Z,Y,X)
    p = np.pad(sel, ((0, 0), (1, 1), (1, 1), (1, 1)), mode='edge')
    views = np.stack([p[:, dz:dz + Z, dy:dy + Y, dx:dx + X]
                      for dz, dy, dx in OFFSETS], axis=0)  # (7,4,Z,Y,X)
    stencil = np.ascontiguousarray(views.transpose(1, 0, 2, 3, 4).reshape(28, Z, Y, X), np.float32)
    mean = views.mean(axis=0)
    std = np.sqrt(np.mean((views - mean[None]) ** 2, axis=0) + np.float32(1e-6))
    lap = views[0] - mean
    vmax, vmin = views.max(axis=0), views.min(axis=0)
    rng = vmax - vmin
    max_minus = vmax - views[0]
    minus_min = views[0] - vmin
    local = np.ascontiguousarray(np.stack([std, lap, rng, max_minus, minus_min],
                                          axis=0).reshape(20, Z, Y, X), np.float32)
    approx_smooth_y = y - hp
    pointwise = np.stack([
        x * x, x * z, x * hx, x * ht, x * sx,
        np.abs(x - sx), np.abs(z - approx_smooth_y),
        np.maximum(x - np.float32(0.02), 0), np.maximum(x - np.float32(0.10), 0),
        np.maximum(x - np.float32(0.30), 0),
        x * sig, x * gain, x * pz, x * pxy, x * norm, x * cens,
        ht * sig, ht * gain, hp * gain, hp * hp,
    ], axis=0).astype(np.float32, copy=False)

    names = list(BASE_NAMES)
    for tag in ('x', 'z', 'htr', 'hx'):
        for j, (dz, dy, dx) in enumerate(OFFSETS):
            names.append('sparse_%s_%d_%+d_%+d_%+d' % (tag, j, dz - 1, dy - 1, dx - 1))
    for stat in ('std', 'lap', 'range', 'max_minus', 'minus_min'):
        for tag in ('x', 'z', 'htr', 'hx'):
            names.append('local_%s_%s' % (stat, tag))
    names += ['x_sq', 'x_z', 'x_hx', 'x_htr', 'x_smooth', 'abs_x_smooth',
              'abs_z_smooth', 'hinge_x_002', 'hinge_x_010', 'hinge_x_030',
              'x_sigma', 'x_gain', 'x_psf_z', 'x_psf_xy', 'x_norm', 'x_censor',
              'htr_sigma', 'htr_gain', 'hp_gain', 'hp_sq']

    f = np.concatenate([b, stencil, local, pointwise], axis=0)
    f = np.ascontiguousarray(np.clip(f, -FEATURE_CLIP, FEATURE_CLIP), np.float32)
    np.nan_to_num(f, copy=False, nan=0.0, posinf=FEATURE_CLIP, neginf=-FEATURE_CLIP)
    return f, names


def build_feature_stack(observed, psf, classical, conv=None):
    """Return (F,Z,Y,X) float32 raw features and info for ridge inference."""
    base, info = build_base13(observed, psf, classical, conv=conv)
    f, names = _augment_base(base)
    info['names'] = names
    info['feature_clip'] = FEATURE_CLIP
    return f, info


# ---------------------------------------------------------------------------
# Linear predictor
# ---------------------------------------------------------------------------

def load_weights(path=None, force=False):
    global _WEIGHTS, _WEIGHTS_PATH
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'linear_model.npz')
    if (not force) and _WEIGHTS is not None and _WEIGHTS_PATH == path:
        return _WEIGHTS
    with np.load(path, allow_pickle=False) as d:
        W = {k: np.ascontiguousarray(d[k], np.float32) for k in d.files}
    _WEIGHTS, _WEIGHTS_PATH = W, path
    return W


def _scalar(W, key, default):
    if key not in W:
        return float(default)
    a = np.asarray(W[key]).reshape(-1)
    return float(a[0]) if a.size else float(default)


def predict_with_weights(observed, psf, classical, w, bias, beta,
                         delta_clip=DEFAULT_DELTA_CLIP, conv=None):
    y = np.asarray(observed, np.float32)
    x = np.asarray(classical, np.float32)
    f, info = build_feature_stack(y, psf, x, conv=conv)
    w = np.asarray(w, np.float32).reshape(-1)
    if w.size != f.shape[0]:
        raise ValueError('weight/feature count mismatch: %d vs %d' % (w.size, f.shape[0]))
    delta = np.dot(w, f.reshape(f.shape[0], -1)).reshape(y.shape) + np.float32(bias)
    delta = np.clip(delta, -float(delta_clip), float(delta_clip)).astype(np.float32)
    out = x + np.float32(float(beta) * info['scale']) * delta
    limit = np.float32(6.0 * info['scale'])
    out = np.nan_to_num(out, nan=0.0, posinf=float(limit), neginf=0.0)
    return np.ascontiguousarray(np.maximum(out, 0), np.float32)


def predict(y, psf, classical):
    """Return max(0, classical + beta*scale*ridge_residual), float32 (Z,Y,X).

    ``classical`` must be the current fine-RL + TV + two-NLM baseline.  The
    first call loads ``linear_model.npz``; later calls use a process-local cache.
    """
    W = load_weights()
    return predict_with_weights(y, psf, classical, W['w'],
                                _scalar(W, 'bias', 0.0),
                                _scalar(W, 'beta', 1.0),
                                _scalar(W, 'delta_clip', DEFAULT_DELTA_CLIP))
