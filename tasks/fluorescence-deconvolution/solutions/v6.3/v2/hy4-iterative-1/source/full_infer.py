"""NumPy/C inference for a compact full-convolution 3D deconvolution prior.

Runtime dependencies are NumPy, the Python standard library, and the optional
prebuilt ``conv3d.so`` beside this file.  PyTorch is used only by the offline
training/check scripts.  The public entry point is

    predict(y, psf, classical, weights_path=None) -> float32 (Z,Y,X)

where ``classical`` is the current fine-RL + NLM reconstruction already
computed by the submission solver.  Supplying it avoids recomputing the
classical baseline.  If the shared library is missing, every convolution falls
back to pure NumPy.

The network has 13 input channels, 8 hidden channels and six dense 3x3x3
convolutions: one in each of two 32^3 residual blocks, one stride-2 downsample,
and one in each of four 16^3 residual blocks.  Dilations up to 3 and a
nearest-neighbour 2x upsample supply a much larger receptive field than a
strictly local 3^3 postprocessor.  A cheap preconditioned adjoint-gradient /
data-consistency stage is unrolled before the CNN and also enters its output
through a learned local gain.  See report.md and train_fullcnn.py.
"""

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '1')

import ctypes
import numpy as np

__all__ = ["predict", "build_features", "network_forward", "load_weights",
           "FFTConv", "baseline_reconstruction", "c_backend_available"]

BASELINE = dict(iterations=16, smooth=0.5, bg_factor=0.25, censor_factor=0.8)
DEFAULT = dict(feat_smooth=1.0)
_WEIGHTS = None
_WEIGHTS_PATH = None
_LIB = None
_LIB_TRIED = False
_FPTR = ctypes.c_void_p

# ---------------------------------------------------------------------------
# Exact copies of the minimal FFT/feature operators used to make data_nlm.npz
# ---------------------------------------------------------------------------

_GAUSS_KERNELS = {}


def _gauss1d(sigma):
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
    """Standalone fallback: the 16-step *plain* RL reconstruction.

    Integration should pass the exact fine+NLM reconstruction instead; this is
    only used when ``classical=None``.
    """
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
    """Construct the exact 13-channel stack used for offline training.

    0 classical/scale, 1 debiased observation/scale, 2 observation/scale,
    3 smoothed classical/scale, 4 clipped high-pass observation,
    5 clipped H^T(z-H*classical)/scale, 6 H*classical/scale,
    7 H^T1-1, 8 censoring mask, 9 read-noise/scale, 10 gain/scale,
    11 PSF axial std/3, 12 PSF lateral std/3.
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
# Weight file, C library, and generic dense convolutions
# ---------------------------------------------------------------------------

def load_weights(path=None, force=False):
    global _WEIGHTS, _WEIGHTS_PATH
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")
    if (not force) and _WEIGHTS is not None and _WEIGHTS_PATH == path:
        return _WEIGHTS
    with np.load(path, allow_pickle=False) as d:
        W = {k: np.ascontiguousarray(d[k], np.float32) for k in d.files}
    _WEIGHTS, _WEIGHTS_PATH = W, path
    return W


def _load_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conv3d.so")
        try:
            lib = ctypes.CDLL(path)
            # 5 pointers, 13 ints, 1 float.
            lib.conv3d.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 13 + [ctypes.c_float]
            lib.conv3d.restype = ctypes.c_int
            _LIB = lib
        except (OSError, AttributeError):
            _LIB = None
    return _LIB


def c_backend_available():
    return _load_lib() is not None


def _conv_numpy(a, w, b, residual=None, relu=False, res_scale=1.0,
                stride=1, dilation=1, pad=0):
    cout, cin, kvol = w.shape
    ksize = int(round(kvol ** (1.0 / 3.0)))
    nz, ny, nx = a.shape[1:]
    eff = dilation * (ksize - 1)
    oz = (nz + 2 * pad - eff - 1) // stride + 1
    oy = (ny + 2 * pad - eff - 1) // stride + 1
    ox = (nx + 2 * pad - eff - 1) // stride + 1
    if ksize ** 3 != kvol or oz <= 0 or oy <= 0 or ox <= 0:
        raise ValueError("invalid convolution geometry")
    p = np.pad(a, ((0, 0), (pad, pad), (pad, pad), (pad, pad)), mode="constant")
    out = np.zeros((cout, oz, oy, ox), np.float32)
    for k in range(kvol):
        dz = k // (ksize * ksize)
        dy = (k // ksize) % ksize
        dx = k % ksize
        z0, y0, x0 = dz * dilation, dy * dilation, dx * dilation
        v = p[:, z0:z0 + stride * oz:stride,
              y0:y0 + stride * oy:stride,
              x0:x0 + stride * ox:stride]
        out += np.tensordot(w[:, :, k], v, axes=([1], [0])).astype(np.float32, copy=False)
    out += b.reshape(cout, 1, 1, 1)
    if residual is not None:
        out += np.float32(res_scale) * residual
    if relu:
        np.maximum(out, 0, out=out)
    return np.ascontiguousarray(out, np.float32)


def _conv(a, w, b, residual=None, relu=False, res_scale=1.0,
          stride=1, dilation=1, pad=0, use_c=True):
    a = np.ascontiguousarray(a, np.float32)
    w = np.ascontiguousarray(w, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    cout, cin, kvol = w.shape
    ksize = int(round(kvol ** (1.0 / 3.0)))
    nz, ny, nx = a.shape[1:]
    eff = dilation * (ksize - 1)
    oz = (nz + 2 * pad - eff - 1) // stride + 1
    oy = (ny + 2 * pad - eff - 1) // stride + 1
    ox = (nx + 2 * pad - eff - 1) // stride + 1
    lib = _load_lib() if use_c else None
    if lib is not None:
        out = np.empty((cout, oz, oy, ox), np.float32)
        if residual is not None:
            residual = np.ascontiguousarray(residual, np.float32)
        rp = None if residual is None else residual.ctypes.data
        ret = lib.conv3d(a.ctypes.data, w.ctypes.data, b.ctypes.data,
                         out.ctypes.data, rp,
                         int(cin), int(cout), int(nz), int(ny), int(nx),
                         int(oz), int(oy), int(ox), int(ksize), int(stride),
                         int(dilation), int(pad), int(bool(relu)),
                         float(res_scale))
        if ret == 0:
            return out
    return _conv_numpy(a, w, b, residual, relu, res_scale,
                       stride, dilation, pad)


def _point(a, w, b, relu=False, use_c=True):
    return _conv(a, w, b, relu=relu, use_c=use_c)


def _dense(a, w, b, residual=None, relu=False, dilation=1, stride=1,
           use_c=True):
    ksize = 3
    pad = dilation if stride == 1 else 1
    return _conv(a, w, b, residual=residual, relu=relu,
                 stride=stride, dilation=dilation, pad=pad, use_c=use_c)


# ---------------------------------------------------------------------------
# Multi-scale full-convolution residual network + one unrolled DC stage
# ---------------------------------------------------------------------------

def _dc_gradient(features, dc_w):
    c0 = features[0]
    norm = np.maximum(np.float32(1.0) + features[7], np.float32(0.1))
    dc = np.clip(features[5] / norm, -2.0, 2.0).astype(np.float32)
    xdc = np.maximum(c0 + np.float32(dc_w) * dc, 0).astype(np.float32)
    f = features.copy()
    f[0] = xdc
    f[5] = dc
    f[6] = features[6] + (xdc - c0)
    return np.ascontiguousarray(f, np.float32), xdc, dc


def network_forward(features, weights=None, alpha=None, gate=None,
                    dc_gain=None, backend="numpy", return_parts=False):
    """Return the bounded correction to ``classical/scale``.

    ``backend`` is 'auto', 'c', or 'numpy'.  The returned correction already
    includes the unrolled data-consistency step, the CNN residual and its
    locally modulated second gradient term.  alpha/gate are conservative
    post-training safety controls fitted only on held-out synthetic cases.
    """
    W = load_weights() if weights is None else weights
    a = np.ascontiguousarray(features, np.float32)
    C = int(W["meta"][1])
    nlow = int(W["meta"][2])
    dils = np.asarray(W["dilations"], np.int32)
    hi1_dil = int(dils[0])
    low_dils = [int(v) for v in dils[1:1 + nlow]]
    hi2_dil = int(dils[1 + nlow])
    use_c = backend != "numpy" and (backend == "auto" or backend == "c") and c_backend_available()
    gamma = float(W["alpha"][0]) if alpha is None else float(alpha)
    gcap = float(W["gate"][0]) if gate is None else float(gate)
    local_gain = float(W["dc_gain"][0]) if dc_gain is None else float(dc_gain)

    f, xdc, dc = _dc_gradient(a, float(W["dc_w"][0]))
    h = _point(f, W["stem_w"], W["stem_b"], relu=True, use_c=use_c)
    skip = h
    u = _point(h, W["hi1_pw_w"], W["hi1_pw_b"], relu=True, use_c=use_c)
    h = _dense(u, W["hi1_conv_w"], W["hi1_conv_b"], residual=h,
               relu=True, dilation=hi1_dil, use_c=use_c)
    low = _dense(h, W["down_w"], W["down_b"], relu=True,
                 stride=2, dilation=1, use_c=use_c)
    for i, dil in enumerate(low_dils):
        u = _point(low, W["low%d_pw_w" % i], W["low%d_pw_b" % i],
                   relu=True, use_c=use_c)
        low = _dense(u, W["low%d_conv_w" % i], W["low%d_conv_b" % i],
                     residual=low, relu=True, dilation=dil, use_c=use_c)
    up = np.repeat(np.repeat(np.repeat(low, 2, axis=1), 2, axis=2), 2, axis=3)
    cat = np.ascontiguousarray(np.concatenate([skip, up], axis=0), np.float32)
    h = _point(cat, W["fuse_w"], W["fuse_b"], relu=True, use_c=use_c)
    u = _point(h, W["hi2_pw_w"], W["hi2_pw_b"], relu=True, use_c=use_c)
    h = _dense(u, W["hi2_conv_w"], W["hi2_conv_b"], residual=h,
               relu=True, dilation=hi2_dil, use_c=use_c)
    out = _point(h, W["head_w"], W["head_b"], relu=False, use_c=use_c)
    d = np.clip(out[0], -1.0, 1.0).astype(np.float32)
    gain = np.clip(out[1], -1.0, 1.0).astype(np.float32)
    raw = (xdc - a[0]) + d + np.float32(local_gain) * gain * dc
    delta = np.float32(gamma) * raw
    if gcap > 0:
        cap = np.float32(gcap) * (a[0] + np.float32(0.05))
        delta = np.clip(delta, -cap, cap)
    delta = np.ascontiguousarray(delta, np.float32)
    if return_parts:
        return delta, dict(dc=dc, xdc=xdc, cnn=d, gain=gain, raw=raw,
                           dc_w=float(W["dc_w"][0]), dc_gain=local_gain)
    return delta


def _sanitize(out, scale=1.0):
    limit = np.float32(1e20)
    out = np.nan_to_num(out, nan=0.0, posinf=float(limit), neginf=0.0)
    out = np.maximum(np.minimum(out, limit), 0)
    return np.ascontiguousarray(out, np.float32)


def predict(y, psf, classical, weights_path=None, alpha=None, gate=None,
            dc_gain=None, backend="numpy", return_info=False):
    """Return a finite nonnegative float32 estimate on the observation grid.

    ``classical`` should be the exact fine+NLM reconstruction from the caller.
    The network is a bounded correction; if weights, the C library or feature
    construction fail, the classical reconstruction is returned unchanged.
    """
    y = np.asarray(y, np.float32)
    if classical is None:
        try:
            classical = baseline_reconstruction(y, psf)
        except Exception:
            classical = y
    x = np.asarray(classical, np.float32)
    if x.shape != y.shape:
        x = np.maximum(y, 0).astype(np.float32)
    fallback = _sanitize(x)
    try:
        W = load_weights(weights_path)
        f, info = build_features(y, psf, classical=x)
        delta = network_forward(f, W, alpha=alpha, gate=gate,
                                dc_gain=dc_gain, backend=backend)
        beta = float(W["beta"][0])
        out = np.maximum(np.float32(beta) * f[0] + delta, 0) * np.float32(info["scale"])
        out = _sanitize(out, info["scale"])
    except Exception:
        out = fallback
    if return_info:
        return out, dict(classical=fallback, weights=weights_path)
    return out
