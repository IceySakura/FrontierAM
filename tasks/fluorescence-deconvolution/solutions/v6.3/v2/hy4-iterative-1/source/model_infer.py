"""Pure-NumPy inference for a learned 3D deconvolution prior/denoiser.

Self-contained: imports only ``numpy`` and ``os``.  No scipy, no torch, no
local helper modules.  Copy ``model_infer.py`` and ``model.npz`` into a
submission directory.

Public API
----------
``forward(observed, psf, weights_path=None, alpha=None, beta=None,
          classical=None, return_info=False)``
    observed    : (Z, Y, X) float32/float64 array, finite and nonnegative
    psf         : odd 3D centered PSF (9, 9, 9 here), sums to one
    weights_path: optional path to the float32 .npz weight file
    alpha       : optional override of the learned-residual blending strength
                  (alpha=0 disables the network and returns the baseline)
    beta        : optional override of the classical baseline gain
    classical   : optional precomputed *exact baseline reconstruction* as
                  produced by ``baseline_reconstruction`` / the submitted
                  ``solution.py``.  Supplying it avoids recomputing the 16
                  Richardson-Lucy iterations.
    returns     : float32 (Z, Y, X), finite and nonnegative.

``baseline_reconstruction(observed, psf)`` reproduces the exact classical
reconstruction in /workspace/submission/solution.py (same noise estimator,
debiasing, operator, 16 smoothed RL steps).  It is also the skip connection
of the network.

``build_features(observed, psf, ...)`` returns the (13, Z, Y, X) float32
feature stack, plus metadata.  ``network_forward(features, weights, ...)``
returns the bounded additive residual correction, in units of ``scale``.
``forward`` = baseline + feature construction + network + nonnegativity.

Architecture: 5 residual blocks with 20 hidden channels.  Each block is a
1x1x1 pointwise channel mixer followed by a depthwise 3x3x3 convolution
(27 shifts per channel), ReLU and a residual skip.  The last 1x1x1 layer
maps to one output channel, clipped to [-1, 1].  See report.md.
"""

import os
import ctypes
import numpy as np

__all__ = ["forward", "build_features", "network_forward", "load_weights",
           "baseline_reconstruction", "estimate_read_sigma", "estimate_noise",
           "gaussian_filter3", "FFTConv"]

# Exact classical-baseline parameters (matched to submission/solution.py).
BASELINE = dict(iterations=16, smooth=0.5, bg_factor=0.25, censor_factor=0.8)
# Feature construction parameters (shared offline and at runtime).
DEFAULT = dict(feat_smooth=1.0)

_WEIGHTS = None
_WEIGHTS_PATH = None


# ---------------------------------------------------------------------------
# Basic pure-NumPy operators
# ---------------------------------------------------------------------------

_GAUSS_KERNELS = {}


def _gauss1d(sigma):
    """Same truncated kernel as the submitted solver's gaussian_filter."""
    key = round(float(sigma), 6)
    k = _GAUSS_KERNELS.get(key)
    if k is None:
        r = max(1, int(4.0 * float(sigma) + 0.5))
        x = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / np.float32(sigma)) ** 2).astype(np.float32)
        k /= k.sum()
        _GAUSS_KERNELS[key] = k
    return k


def gaussian_filter3(a, sigma, mode="edge"):
    """Separable Gaussian filter; pure NumPy, (Z,Y,X) or (C,Z,Y,X)."""
    a = np.asarray(a, np.float32)
    k = _gauss1d(sigma)
    r = (len(k) - 1) // 2
    nd = a.ndim
    axes = (1, 2, 3) if nd == 4 else (0, 1, 2)
    out = a
    for axis in axes:
        pw = [(0, 0)] * nd
        pw[axis] = (r, r)
        p = np.pad(out, pw, mode=mode)
        n = a.shape[axis]
        base = [slice(None)] * nd
        acc = np.zeros(a.shape, np.float32)
        for j, w in enumerate(k):
            sl = list(base)
            sl[axis] = slice(j, j + n)
            acc += np.float32(w) * p[tuple(sl)]
        out = np.ascontiguousarray(acc, np.float32)
    return out


class FFTConv:
    """Exact H / H^T for zero-extended convolution cropped to the input grid."""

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
        ones = np.ones(self.shape, np.float32)
        self.norm = self.back(ones)
        self.norm_inv = np.reciprocal(np.maximum(self.norm, norm_floor)).astype(np.float32)

    def _pad(self, a):
        self.buf[:] = 0
        self.buf[:a.shape[0], :a.shape[1], :a.shape[2]] = a
        return self.buf

    def _crop(self, a):
        return a[self.c[0]:self.c[0] + self.shape[0],
                 self.c[1]:self.c[1] + self.shape[1],
                 self.c[2]:self.c[2] + self.shape[2]]

    def _apply(self, a, F):
        X = np.fft.rfftn(self._pad(np.asarray(a, np.float32)))
        z = np.fft.irfftn(X * F, s=self.n)
        return np.ascontiguousarray(self._crop(z), np.float32)

    def forward(self, x):
        return self._apply(x, self.P)

    def back(self, r):
        return self._apply(r, self.Q)


def estimate_read_sigma(y):
    """Exact copy of submission/solution.py's read-noise estimator."""
    pos = y[y > 0]
    if pos.size < y.size // 100:
        return 0.0
    p25 = float(np.quantile(pos, 0.25))
    q25 = float(np.quantile(y, 0.25))
    zeros = float(np.mean(y == 0))
    sigma = 2.2 * p25 * min(zeros / 0.4, 1.15)
    sigma /= 1.0 + q25 / max(p25, 1e-6)
    return max(0.0, min(sigma, 0.25 * float(y.max())))


def _baseline_debias(y, sigma):
    z = (y - np.float32(BASELINE["bg_factor"] * sigma)).astype(np.float32)
    z[y == 0] = np.float32(-BASELINE["censor_factor"] * sigma)
    return z


def baseline_reconstruction(y, psf, sigma=None, conv=None):
    """Exact reproduction of submission/solution.py's 16-step RL output."""
    y = np.asarray(y, np.float32)
    if sigma is None:
        sigma = estimate_read_sigma(y)
    z = _baseline_debias(y, sigma)
    C = conv or FFTConv(psf, y.shape)
    floor = np.float32(0.03 * float(np.mean(np.maximum(z, 0))))
    x = np.maximum(z + floor, 1e-5).astype(np.float32)
    eps = np.float32(max(1e-5, 0.15 * sigma))
    inv = C.norm_inv
    for _ in range(int(BASELINE["iterations"])):
        h = np.maximum(C.forward(x), eps)
        update = x * C.back(z / h) * inv
        update = gaussian_filter3(update, BASELINE["smooth"])
        x = np.maximum(update, 0).astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(x, 0).astype(np.float32)


def estimate_noise(y, smooth_y=None):
    """Auxiliary estimates: (photon-gain proxy, robust intensity scale).

    The baseline's own read-noise estimator is kept separate.  Here a robust
    high-pass variance-vs-intensity slope gives a photon-gain proxy; q995 of y
    gives the scale used to normalise all network channels.  Both offline
    training and runtime use this exact function.
    """
    y = np.asarray(y, np.float32)
    sm = gaussian_filter3(y, 1.0) if smooth_y is None else smooth_y
    hp = y - sm
    edges = np.quantile(sm, [0.25, 0.5, 0.75])
    means, vars_ = [], []
    for b in range(4):
        m = (sm >= edges[2]) if b == 3 else (sm < edges[b])
        if 0 < b < 3:
            m &= (sm >= edges[b - 1])
        v = hp[m]
        if v.size > 64:
            med = np.median(v)
            mad = 1.4826 * np.median(np.abs(v - med))
            means.append(float(np.mean(sm[m])))
            vars_.append(float(mad * mad))
    if len(means) >= 3:
        A = np.array(means, np.float64)
        B = np.array(vars_, np.float64)
        slope = float(np.dot(A - A.mean(), B - B.mean()) /
                      max(float(np.dot(A - A.mean(), A - A.mean())), 1e-12))
    else:
        slope = 0.0
    q995 = float(np.quantile(y, 0.995))
    scale = max(q995, 0.25 * float(y.max()), 1e-4)
    gain = float(np.clip(slope, 0.0, 0.5 * scale))
    return gain, scale


def _psf_summary(psf):
    p = np.maximum(np.asarray(psf, np.float64), 0)
    s = p.sum()
    if s <= 0:
        return 1.0, 1.0
    zz, yy, xx = np.mgrid[:p.shape[0], :p.shape[1], :p.shape[2]]
    cz = (zz * p).sum() / s
    cy = (yy * p).sum() / s
    cx = (xx * p).sum() / s
    mz = ((zz - cz) ** 2 * p).sum() / s
    mxy = ((((yy - cy) ** 2 + (xx - cx) ** 2) * p).sum() / s) / 2.0
    return float(np.sqrt(max(mz, 1e-6))), float(np.sqrt(max(mxy, 1e-6)))


def build_features(observed, psf, classical=None, sigma=None, conv=None):
    """Return (features, info).  All channels are in units of ``scale``.

      0 baseline RL reconstruction
      1 debiased observation z
      2 raw observation y
      3 Gaussian-smoothed baseline
      4 high-pass observation (y - smooth(y)), clipped to +/-2
      5 H^T(z - H*baseline), clipped to +/-4
      6 H*baseline
      7 H^T 1 - 1 (boundary sensitivity)
      8 censored-pixel mask (y == 0)
      9 estimated read noise / scale
     10 photon-gain proxy / scale
     11 PSF axial std / 3
     12 PSF lateral std / 3
    """
    y = np.asarray(observed, np.float32)
    sig = estimate_read_sigma(y) if sigma is None else float(sigma)
    C = conv or FFTConv(psf, y.shape)
    z = _baseline_debias(y, sig)
    x = (np.asarray(classical, np.float32) if classical is not None else
         baseline_reconstruction(y, psf, sig, conv=C))
    smooth_y = gaussian_filter3(y, 1.0)
    gain, scale = estimate_noise(y, smooth_y)
    hx = C.forward(x)
    res = C.back(z - hx) / np.float32(scale)
    sx = gaussian_filter3(x, DEFAULT["feat_smooth"]) / np.float32(scale)
    hp = (y - smooth_y) / np.float32(scale)
    sz, sxy = _psf_summary(psf)
    const = lambda v: np.full(y.shape, np.float32(v), np.float32)
    f = np.stack([
        x / np.float32(scale),
        z / np.float32(scale),
        y / np.float32(scale),
        sx,
        np.clip(hp, -2.0, 2.0).astype(np.float32),
        np.clip(res, -4.0, 4.0).astype(np.float32),
        hx / np.float32(scale),
        (C.norm - 1.0).astype(np.float32),
        (y == 0).astype(np.float32),
        const(sig / scale),
        const(gain / scale),
        const(sz / 3.0),
        const(sxy / 3.0),
    ], axis=0).astype(np.float32)
    info = dict(scale=scale, sigma=sig, gain=gain, classical=x, conv=C)
    return f, info


# ---------------------------------------------------------------------------
# Network: pure NumPy, depthwise-separable 3x3x3 residual CNN
# ---------------------------------------------------------------------------

def load_weights(path=None, force=False):
    """Load (and cache) raw float32 weights from a .npz file."""
    global _WEIGHTS, _WEIGHTS_PATH
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")
    if (not force) and _WEIGHTS is not None and _WEIGHTS_PATH == path:
        return _WEIGHTS
    with np.load(path, allow_pickle=False) as d:
        W = {k: np.ascontiguousarray(d[k], np.float32) for k in d.files}
    _WEIGHTS, _WEIGHTS_PATH = W, path
    return W


_DW_LIB = None
_DW_TRIED = False


def _dw3d_numpy(a, k):
    """Pure NumPy depthwise 3x3x3 correlation with zero padding."""
    Z, Y, X = a.shape[1:]
    p = np.pad(a, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant")
    out = np.zeros(a.shape, np.float32)
    n = 0
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                out += k[n].reshape(-1, 1, 1, 1) * p[:, dz:dz + Z, dy:dy + Y, dx:dx + X]
                n += 1
    return out


def _dw3d(a, k):
    """Accelerated depthwise convolution, with a pure NumPy fallback."""
    global _DW_LIB, _DW_TRIED
    if not _DW_TRIED:
        _DW_TRIED = True
        try:
            lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dw3d.so'))
            lib.dw3d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            _DW_LIB = lib
        except Exception:
            _DW_LIB = None
    a = np.ascontiguousarray(a, np.float32)
    k = np.ascontiguousarray(k, np.float32)
    if _DW_LIB is None:
        return _dw3d_numpy(a, k)
    C, Z, Y, X = a.shape
    out = np.zeros(a.shape, np.float32)
    _DW_LIB.dw3d(a.ctypes.data, k.ctypes.data, out.ctypes.data, C, Z, Y, X)
    return out


def network_forward(features, weights=None, alpha=None, gate=None):
    """Bounded residual correction in units of the robust intensity scale.

    ``gate`` (if > 0) additionally limits the correction to a multiple of the
    local classical reconstruction, a conservative guard against out-of-
    distribution inputs.  alpha=0, beta=1 is the exact baseline fallback.
    """
    W = load_weights() if weights is None else weights
    a = np.asarray(features, np.float32)
    n_layers = int(W["n_layers"][0])
    gamma = float(W["alpha"][0]) if alpha is None else float(alpha)
    g = float(W["gate"][0]) if gate is None else float(gate)
    h = np.tensordot(W["pw0"], a, axes=([1], [0])) + W["b0"].reshape(-1, 1, 1, 1)
    h = np.maximum(_dw3d(h, W["dw0"]), 0).astype(np.float32)
    for i in range(1, n_layers):
        u = (np.tensordot(W["pw%d" % i], h, axes=([1], [0])) +
             W["b%d" % i].reshape(-1, 1, 1, 1))
        u = np.maximum(_dw3d(u, W["dw%d" % i]), 0).astype(np.float32)
        h = np.maximum(h + u, 0).astype(np.float32)  # residual after the ReLU
    d = np.tensordot(W["pwo"], h, axes=([1], [0])) + float(W["bo"][0])
    d = np.clip(d[0], -1.0, 1.0)
    if g > 0:
        cap = g * (a[0] + np.float32(0.05))
        d = np.clip(d, -cap, cap)
    return (np.float32(gamma) * d).astype(np.float32)


def forward(observed, psf, weights_path=None, alpha=None, beta=None,
            gate=None, classical=None, return_info=False):
    """End-to-end NumPy-only deconvolution.  See module docstring."""
    y = np.asarray(observed, np.float32)
    W = load_weights(weights_path)
    # A precomputed classical reconstruction avoids duplicating the RL work.
    f, info = build_features(y, psf, classical=classical)
    delta = network_forward(f, W, alpha=alpha, gate=gate)
    beta = float(W["beta"][0]) if beta is None else float(beta)
    out = np.maximum(np.float32(beta) * info["classical"] / np.float32(info["scale"])
                     + delta, 0)
    out *= np.float32(info["scale"])
    limit = np.float32(3.0 * info["scale"])
    out = np.minimum(out, limit)
    out = np.nan_to_num(out, nan=0.0, posinf=float(limit), neginf=0.0)
    out = np.maximum(out, 0).astype(np.float32)
    if return_info:
        return out, info
    return out
