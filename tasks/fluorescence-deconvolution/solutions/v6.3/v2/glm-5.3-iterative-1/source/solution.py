#!/usr/bin/env python3
"""3D fluorescence deconvolution under a fixed CPU budget.

Pipeline:
  1. estimate the noise model var(y|lam) = a*lam + b with y = max(z, 0)
     (Poisson + Gaussian read noise, clipped at zero) from the observation alone;
  2. a short censored-model Richardson-Lucy warm start (FFT operator);
  3. K unrolled steps: data-consistency step (RL-style multiplicative update with the
     censored mean model) followed by a small 3D convolutional prior (weights trained
     offline on synthetic volumes simulated from the problem statement);
  4. nonnegative output.

Only numpy/scipy are used at runtime; the network forward pass is a hand-written
conv3d (shifted GEMM) so no deep-learning framework is imported.
"""
import os
import sys
import time
import numpy as np
import scipy.fft as sfft
from scipy.special import erf

SZ = 32
NPAD = 40
SQ2 = float(np.sqrt(2.0))
INV_SQRT2PI = 1.0 / float(np.sqrt(2 * np.pi))
CHI2_MED = 0.4549364231195  # median of chi^2(1)
A_CAL = 0.49               # calibration of the Poisson slope estimator


# --------------------------------------------------------------------- operator
class Ops:
    """'same' convolution with zero extension (np.convolve convention) and its adjoint."""

    def __init__(self, psf):
        hp = np.zeros((NPAD, NPAD, NPAD))
        hp[:9, :9, :9] = np.asarray(psf, np.float64)
        self.H = sfft.rfftn(hp, workers=1)
        self.Hc = np.conj(self.H)
        yp = np.zeros((NPAD, NPAD, NPAD))
        yp[4:36, 4:36, 4:36] = 1.0
        self.sens = np.maximum(
            sfft.irfftn(sfft.rfftn(yp, workers=1) * self.Hc, s=(NPAD,) * 3, workers=1)[:SZ, :SZ, :SZ],
            1e-9)

    def fwd(self, x):
        xp = np.zeros((NPAD, NPAD, NPAD))
        xp[:SZ, :SZ, :SZ] = x
        c = sfft.irfftn(sfft.rfftn(xp, workers=1) * self.H, s=(NPAD,) * 3, workers=1)
        return c[4:36, 4:36, 4:36]

    def adj(self, y):
        yp = np.zeros((NPAD, NPAD, NPAD))
        yp[4:36, 4:36, 4:36] = y
        c = sfft.irfftn(sfft.rfftn(yp, workers=1) * self.Hc, s=(NPAD,) * 3, workers=1)
        return c[:SZ, :SZ, :SZ]


def cens_mean(lam, a, b):
    """E[max(z,0)] for z ~ N(lam, a*lam + b)."""
    v = np.maximum(a * lam + b, 1e-12)
    s = np.sqrt(v)
    u = lam / s
    Phi = 0.5 * (1.0 + erf(u / SQ2))
    phi = np.exp(-0.5 * u * u) * INV_SQRT2PI
    return lam * Phi + s * phi


RL_ITERS = 20
RL_SIGMA = 1.4


def rl_init(y, ops, a, b, niter=RL_ITERS, sigma=RL_SIGMA, eps=1e-8, stop=None):
    """Regularised censored-model Richardson-Lucy warm start."""
    from scipy import ndimage
    x = np.full((SZ, SZ, SZ), max(float(y.mean()), 1e-6))
    for i in range(niter):
        if stop is not None and (i & 3) == 3 and time.monotonic() > stop:
            break
        lam = np.maximum(ops.fwd(x), eps)
        mu = np.maximum(cens_mean(lam, a, b), eps)
        r = ndimage.gaussian_filter(y / mu, sigma, mode='nearest')
        x = np.maximum(x * ops.adj(r) / ops.sens, 0.0)
    return x


# --------------------------------------------------------------------- noise model
def _d4(y, ax):
    """4th-order difference along one axis (annihilates smooth signal)."""
    p = np.pad(y, 2, mode='constant')
    out = None
    for k, c in ((0, 1), (1, -4), (2, 6), (3, -4), (4, 1)):
        s = [slice(2, 34)] * 3
        s[ax] = slice(k, k + 32)
        t = c * p[tuple(s)]
        out = t if out is None else out + t
    return out


def _loo_mean(y):
    """26-neighbour mean excluding the centre (avoids selection bias)."""
    p = np.pad(y, 1, mode='constant')
    acc = np.zeros_like(y)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                acc += p[1 + dz:33 + dz, 1 + dy:33 + dy, 1 + dx:33 + dx]
    return acc / 26.0


def estimate_noise(y):
    """Return (a, b) of var(y|lam) = a*lam + b, y = max(z, 0)."""
    loo = _loo_mean(y)
    l2 = (_d4(y, 0) ** 2 + _d4(y, 1) ** 2 + _d4(y, 2) ** 2) / 3.0
    edges = np.quantile(loo, np.linspace(0.03, 0.99, 10))
    xs, vs = [], []
    for i in range(9):
        sel = (loo >= edges[i]) & (loo < edges[i + 1]) if i < 8 else (loo >= edges[i])
        if sel.sum() < 400:
            continue
        xs.append(float(np.mean(loo[sel])))
        vs.append(float(np.median(l2[sel])) / (70.0 * CHI2_MED))
    a, b = 0.02, 1e-4
    if len(xs) >= 3:
        xs = np.asarray(xs)
        vs = np.asarray(vs)
        A = np.stack([xs, np.ones_like(xs)], 1)
        w = np.ones_like(xs)
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(A * w[:, None], vs * w, rcond=None)
            r = vs - A @ coef
            sc = max(np.median(np.abs(r)), 1e-12)
            w = 1.0 / (1.0 + (r / sc) ** 2)
        a = float(np.clip(coef[0], 1e-6, 10.0)) * A_CAL
    dk = loo <= edges[1]
    if dk.sum() > 200:
        b = 2.0 * float(np.mean(y[dk] ** 2))
    b = float(np.clip(b, 0.0, 0.02))
    a = float(np.clip(a, 5e-4, 0.3))
    return a, b


# --------------------------------------------------------------------- conv net
def conv3d(x, w, b):
    """x: (32,32,32,Cin) float32, w: (3,3,3,Cin,Cout), b: (Cout,) -> (32,32,32,Cout)."""
    Cin, Cout = w.shape[3], w.shape[4]
    p = np.zeros((34, 34, 34, Cin), np.float32)
    p[1:33, 1:33, 1:33] = x
    acc = np.zeros((SZ * SZ * SZ, Cout), np.float32)
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                v = p[dz:dz + 32, dy:dy + 32, dx:dx + 32].reshape(SZ * SZ * SZ, Cin)
                acc += v @ w[dz, dy, dx]
    acc += b[None, :]
    return acc.reshape(SZ, SZ, SZ, Cout)


class Net:
    def __init__(self, arrays, depth):
        self.w = [arrays[f'w{i}'] for i in range(depth)]
        self.b = [arrays[f'b{i}'] for i in range(depth)]
        self.depth = depth

    def __call__(self, x):
        h = x
        for i in range(self.depth - 1):
            h = conv3d(h, self.w[i], self.b[i])
            np.maximum(h, 0.0, out=h)
        return conv3d(h, self.w[-1], self.b[-1])


# --------------------------------------------------------------------- solver
def solve(y, psf, arrays, depth, steps, beta, budget):
    ops = Ops(psf)
    a, b = estimate_noise(y)
    x = rl_init(y, ops, a, b, stop=budget)
    net = Net(arrays, depth) if (steps > 0 and beta > 0) else None
    for k in range(steps):
        if net is None or time.monotonic() > budget:
            break
        lam = np.maximum(ops.fwd(x), 0.0)
        mu = np.maximum(cens_mean(lam, a, b), 1e-6)
        ratio = np.minimum(y / mu, 20.0)
        u = np.maximum(x * ops.adj(ratio) / ops.sens, 0.0)
        v = np.sqrt(np.maximum(a * lam + b, 1e-12)) * 30.0
        inp = np.stack([x, u, y, v], axis=-1).astype(np.float32)
        d = net(inp)
        x = np.clip(x + beta * d[..., 0], 0.0, max(5.0, 2.0 * y.max()))
    return x


def fallback(y):
    """Gaussian smoothing of the observation (never used unless the net path fails)."""
    from scipy import ndimage
    return np.maximum(ndimage.gaussian_filter(y, 1.0), 0.0)


def main():
    t0 = time.monotonic()
    inp, outp = sys.argv[1], sys.argv[2]
    try:
        deadline = float(os.environ.get('DECONV_DEADLINE_MONOTONIC', t0 + 1.10))
    except (TypeError, ValueError):
        deadline = t0 + 1.10
    budget = min(deadline - 0.10, t0 + 0.95)
    with np.load(inp, allow_pickle=False) as d:
        y = np.asarray(d['observed'], np.float64)
        psf = np.asarray(d['psf'], np.float64)
    try:
        if y.shape != (SZ, SZ, SZ) or psf.shape != (9, 9, 9):
            raise ValueError('unexpected input shape')
        here = os.path.dirname(os.path.abspath(__file__))
        with np.load(os.path.join(here, 'weights.npz'), allow_pickle=False) as d:
            arrays = {k: np.asarray(d[k]) for k in d.files}
        depth = int(arrays['depth'])
        steps = int(arrays['steps'])
        beta = float(arrays['beta']) if 'beta' in arrays else 1.0
        x = solve(y, psf, arrays, depth, steps, beta, budget)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError('bad net output')
    except Exception:
        x = fallback(y)
    x = np.ascontiguousarray(np.clip(x, 0.0, None), dtype=np.float32)
    if not np.isfinite(x).all():
        x = np.zeros_like(y, dtype=np.float32)
    np.save(outp, x)


if __name__ == '__main__':
    main()
