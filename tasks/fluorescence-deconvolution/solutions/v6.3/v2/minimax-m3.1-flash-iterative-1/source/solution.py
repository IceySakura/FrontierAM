#!/usr/bin/env python3
"""3D fluorescence deconvolution under a hard per-case wall-clock limit.

Usage:  python3 -I -B solution.py INPUT.npz OUTPUT.npy

INPUT.npz holds float32 arrays 'observed' (Z,Y,X) and 'psf' (odd sided, centred,
summing to one).  The forward model is a 'same' 3D convolution with zero
extension outside the grid, followed by Poisson+Gaussian noise and clipping at
zero.  We recover a non-negative estimate of the clean volume.

Method
------
1.  The convolution operator and its exact adjoint (the data are cropped, so
    the adjoint is a correlation with the flipped PSF) are evaluated with
    padded FFTs.

2.  A small *unrolled* deconvolution network is applied: K steps of
    "gradient data-consistency step with the exact operator, then a small
    residual 3D convolutional prior".  The prior was trained offline on
    synthetic volumes simulated from the description in problem.md; the
    weights are shipped in unrolled_weights.npz and executed here with NumPy
    only (the 3x3x3 convolutions are evaluated with FFTs).

3.  Everything is expressed in units of the estimated read noise so that the
    network sees a unit-noise image and the signal-to-noise ratio of the case
    is directly visible to it.  The read-noise level is estimated robustly
    from the data (MAD of the residual to a 3x3x3 box mean).

4.  A classical ridge-regularised deconvolution is kept as a fallback: if the
    weights are missing or anything goes wrong, it is used instead, so a case
    can never fail to produce a valid output.
"""
import os
import sys
import time

T_START = time.monotonic()

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# operator
# --------------------------------------------------------------------------
class Op:
    """Exact 'same' convolution (zero extension) and its adjoint, via FFTs."""

    def __init__(self, psf, shape):
        Z, Y, X = shape
        pz, py, px = psf.shape
        self.shape = shape
        self.psf = psf
        self.nz, self.ny, self.nx = Z + pz - 1, Y + py - 1, X + px - 1
        P = np.zeros((self.nz, self.ny, self.nx))
        P[:pz, :py, :px] = psf
        self.otf = np.fft.rfftn(P)
        Pk = np.zeros((self.nz, self.ny, self.nx))
        Pk[:pz, :py, :px] = psf[::-1, ::-1, ::-1]
        self.otf_k = np.fft.rfftn(Pk)
        self.cz, self.cy, self.cx = pz // 2, py // 2, px // 2

    def _conv(self, x, otf):
        Z, Y, X = self.shape
        Xp = np.zeros((self.nz, self.ny, self.nx))
        Xp[:Z, :Y, :X] = x
        c = np.fft.irfftn(np.fft.rfftn(Xp) * otf, s=(self.nz, self.ny, self.nx))
        return c[self.cz:self.cz + Z, self.cy:self.cy + Y, self.cx:self.cx + X]

    def fwd(self, x):
        return self._conv(x, self.otf)

    def adj(self, v):
        return self._conv(v, self.otf_k)

    def diag_AtA(self):
        o2 = Op(self.psf ** 2, self.shape)
        return o2.fwd(np.ones(self.shape))


# --------------------------------------------------------------------------
# robust noise level
# --------------------------------------------------------------------------
def box3(y):
    """3x3x3 box filter (edge replicated)."""
    p = np.pad(y, 1, mode='edge')
    c = np.cumsum(np.cumsum(np.cumsum(p, 0), 1), 2)
    c = np.pad(c, ((1, 0), (1, 0), (1, 0)))
    return (c[3:, 3:, 3:] - c[:-3, 3:, 3:] - c[3:, :-3, 3:] - c[3:, 3:, :-3]
            + c[:-3, :-3, 3:] + c[:-3, 3:, :-3] + c[3:, :-3, :-3] - c[:-3, :-3, :-3]) / 27.0


def mad(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def estimate_noise(y):
    """Robust estimates: read-noise sigma and Poisson slope alpha."""
    sel = y > 0
    if int(sel.sum()) < 100:
        sel = np.ones_like(y, dtype=bool)
    r = (y - box3(y))[sel]
    sigma = mad(r) / np.sqrt(1.0 - 1.0 / 27.0)
    mu = box3(y)
    mu_s = mu.ravel()[sel.ravel()]
    r_s = r
    order = np.argsort(mu_s)
    mu_s = mu_s[order]
    r_s = r_s[order]
    xs, ys = [], []
    for b in np.array_split(np.arange(len(mu_s)), 6):
        if len(b) < 100:
            continue
        xs.append(mu_s[b].mean())
        ys.append(mad(r_s[b]) ** 2 / (1.0 - 1.0 / 27.0))
    alpha = 0.0
    if len(xs) >= 3:
        A = np.stack([np.array(xs), np.ones(len(xs))], 1)
        coef, _, _, _ = np.linalg.lstsq(A, np.array(ys), rcond=None)
        alpha = float(max(coef[0], 0.0))
    return float(sigma), float(alpha)


# --------------------------------------------------------------------------
# unrolled prior (numpy inference of the trained network)
# --------------------------------------------------------------------------
class Refiner:
    """Learned refiner: K blocks of "gradient data-consistency step + residual
    3D CNN".  The 3x3x3 CNN convolutions are evaluated as im2col + BLAS."""

    def __init__(self, w):
        self.blocks = []
        for k in range(int(w['_K'][0])):
            p = 'blocks.%d.' % k
            self.blocks.append((
                np.ascontiguousarray(w[p + 'c1.weight']), w[p + 'c1.bias'],
                np.ascontiguousarray(w[p + 'c2.weight']), w[p + 'c2.bias'],
                np.ascontiguousarray(w[p + 'c3.weight']), w[p + 'c3.bias']))
        self.tau = float(np.asarray(w['tau']).ravel()[0])
        self.K = int(w['_K'][0])
        self._spec = {}

    def conv(self, x, w, b, shape):
        """x: (Cin,Z,Y,X) -> (Cout,Z,Y,X); matches torch conv3d(padding=1).

        Implemented as im2col + one BLAS matrix product, which is much
        cheaper than evaluating the convolution in the Fourier domain here
        (the kernel spectra would have to be recomputed in every process).
        """
        Cin = x.shape[0]
        Z, Y, X = shape
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1)))
        sw = np.lib.stride_tricks.sliding_window_view(xp, (3, 3, 3), axis=(1, 2, 3))
        wt = np.ascontiguousarray(w.reshape(w.shape[0], Cin * 27).T)
        out = np.empty((Z * Y * X, w.shape[0]), dtype=np.float32)
        for z in range(Z):
            blk = sw[:, z:z + 1].transpose(1, 2, 3, 0, 4, 5, 6).reshape(Y * X, Cin * 27)
            out[z * Y * X:(z + 1) * Y * X] = blk @ wt
        if b is not None:
            out += b[None, :]
        return out.reshape(Z, Y, X, -1).transpose(3, 0, 1, 2)

    def block(self, inp, bw, shape):
        w1, b1, w2, b2, w3, b3 = bw
        h = np.maximum(self.conv(inp, w1, b1, shape), 0.0)
        h = np.maximum(self.conv(h, w2, b2, shape), 0.0)
        return inp + self.conv(h, w3, b3, shape)

    def run(self, xr, y, op, shape, deadline=None, t_class=None):
        """xr, y: (Z,Y,X) in noise units -> refined estimate (noise units).

        The deadline (absolute time.monotonic()) is honoured between blocks:
        if the budget runs out the partially refined estimate is returned.
        `t_class` is the time the classical estimate took, used to guess how
        expensive one refinement block will be on a possibly slow machine.
        """
        x = xr.astype(np.float32)
        t0 = time.monotonic()
        for i, bw in enumerate(self.blocks):
            now = time.monotonic()
            if deadline is not None:
                if now > deadline:
                    break
                if i > 0:
                    per = (now - t0) / i
                    if now + per > deadline:
                        break
                elif t_class is not None and now + 4.0 * t_class > deadline:
                    break
            r = y - op.fwd(x.astype(np.float64))
            z = x + np.float32(self.tau) * op.adj(r).astype(np.float32)
            inp = np.stack([z, y.astype(np.float32)], 0)
            x = self.block(inp, bw, shape)[0]
        return np.maximum(x, 0.0)


# --------------------------------------------------------------------------
# classical fallback
# --------------------------------------------------------------------------
def cg_solve(op, y, lam, iters=8, precond=None):
    """Conjugate gradients for (A^T A + lam I) x = A^T y, x >= 0."""
    b = op.adj(y)
    x = np.zeros_like(y)
    if precond is None:
        precond = np.ones_like(y)
    r = b - op.adj(op.fwd(x)) - lam * x
    z = r / precond
    p = z.copy()
    rz = float(np.sum(r * z))
    for _ in range(iters):
        Ap = op.adj(op.fwd(p)) + lam * p
        pAp = float(np.sum(p * Ap))
        if not (pAp > 0.0):
            break
        a = rz / pAp
        x = x + a * p
        np.maximum(x, 0.0, out=x)
        r = r - a * Ap
        z = r / precond
        rzn = float(np.sum(r * z))
        if rz == 0.0:
            break
        p = z + (rzn / rz) * p
        rz = rzn
    return x


LAM_FIXED = 0.22
LAM_W = 0.6


def lam_rule(sigma, y):
    m2 = float((y * y).mean())
    adapt = (sigma * sigma) / max(m2, 1e-12)
    adapt = min(max(adapt, 1e-6), 1e4)
    lam = float(np.exp(LAM_W * np.log(LAM_FIXED) + (1.0 - LAM_W) * np.log(adapt)))
    return float(min(max(lam, 0.02), 3.0))


def classical(op, y, sigma):
    dg = op.diag_AtA()
    lam = lam_rule(sigma, y)
    return np.maximum(cg_solve(op, y, lam, iters=8, precond=dg + lam), 0.0)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def load_net(path=None):
    p = path or os.path.join(HERE, 'refiner_weights.npz')
    if not os.path.exists(p):
        return None
    try:
        with np.load(p) as d:
            w = {k: d[k] for k in d.files}
        return Refiner(w)
    except Exception:
        return None


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    budget = float(os.environ.get('TIME_BUDGET_SECONDS', '1.25'))
    dl = float(os.environ.get('DECONV_DEADLINE_MONOTONIC', '0') or 0)
    hard = T_START + budget * 0.92
    if dl > T_START + 0.10:
        # a sane absolute deadline: leave a small margin for writing the output
        hard = min(hard, dl - 0.04)
    with np.load(inp, allow_pickle=False) as d:
        y = np.asarray(d['observed'], dtype=np.float64)
        psf = np.asarray(d['psf'], dtype=np.float64)
    out = None
    x = None
    try:
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        op = Op(psf, y.shape)
        sigma, alpha = estimate_noise(y)
        nets = []
        net = load_net()
        if net is not None:
            nets.append(net)
        net2 = load_net(os.path.join(HERE, 'refiner_weights2.npz'))
        if net2 is not None:
            nets.append(net2)
        tc = time.monotonic()
        x = classical(op, y, sigma)
        t_class = time.monotonic() - tc
        if nets and time.monotonic() + 4.0 * t_class < hard - 0.05:
            try:
                s = max(sigma, 1e-4 * float(y.max()), 1e-9)
                yn = (y / s).astype(np.float32)
                xrn = (x / s).astype(np.float32)
                acc = np.zeros(y.shape)
                used = 0
                for net_i in nets:
                    if used and time.monotonic() > hard - 0.10:
                        break
                    xr = net_i.run(xrn, yn, op, y.shape, deadline=hard - 0.05,
                                   t_class=t_class)
                    if not np.all(np.isfinite(xr)):
                        break
                    acc += np.maximum(np.asarray(xr, dtype=np.float64), 0.0)
                    used += 1
                if used:
                    x = acc / used * s
            except Exception:
                pass          # keep the classical estimate
    except Exception:
        pass
    if x is None or not np.all(np.isfinite(x)):
        x = np.maximum(y, 0.0)
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(x, 0.0, out=x)
    with open(outp, 'wb') as fh:
        np.save(fh, x.astype(np.float32))
        fh.flush()


if __name__ == '__main__':
    main()
