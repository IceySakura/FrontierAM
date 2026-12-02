#!/usr/bin/env python3
"""3D fluorescence deconvolution under a fixed CPU budget.

Method (model-based, no learned weights, numpy only):
  Minimise  0.5||A x - y||^2 + lam1 ||x||_1 + lam_tv TV(x)   subject to x >= 0,
  where A is the supplied-PSF convolution with zero extension (implemented as a circular
  convolution on a grid padded by the PSF radius, numpy rfftn/irfftn), TV is the isotropic
  total variation with Neumann boundary differences, lam1 = 0.011. The problem is solved
  for two TV weights (lam_tv = 0.001 and 0.004) and the two solutions are averaged: thin
  structures (tubes, points) prefer the smaller weight and extended blobs the larger one,
  so the average is a robust hedge over the structure-dependent optimum.
  Each problem is solved with FISTA (accelerated proximal gradient, exact proximal step for
  L1 + nonnegativity) with adaptive restart for 30 iterations; the partially converged
  iterate is used (early stopping acts as additional regularisation suited to the MSE metric).

Stopping is driven by the supplied DECONV_DEADLINE_MONOTONIC / TIME_BUDGET_SECONDS:
the solver checks the remaining time every 5 iterations and returns the current iterate
if less than 120 ms remain, so the process always exits well before the deadline.
"""
import os
import sys
import time

import numpy as np

T_START = time.monotonic()

DEADLINE = float(os.environ.get('DECONV_DEADLINE_MONOTONIC', '0') or 0)
BUDGET = float(os.environ.get('TIME_BUDGET_SECONDS', '0.5') or 0.5)


def time_left():
    if DEADLINE > 0:
        return DEADLINE - time.monotonic()
    return BUDGET - (time.monotonic() - T_START)


def fft_kernel(psf, shape):
    q = psf.shape
    r = tuple(qq // 2 for qq in q)
    k = np.zeros(shape)
    k[:q[0], :q[1], :q[2]] = psf
    return np.fft.rfftn(np.roll(k, shift=(-r[0], -r[1], -r[2]), axis=(0, 1, 2)))


class Ops:
    def __init__(self, obs, psf):
        n = obs.shape
        r = tuple(qq // 2 for qq in psf.shape)
        self.n = n
        self.shape = tuple(2 * ri + ni for ri, ni in zip(r, n))
        self.sl = tuple(slice(ri, ri + ni) for ri, ni in zip(r, n))
        self.fp = fft_kernel(psf, self.shape)
        self.fpi = np.conj(self.fp)

    def fwd(self, x):
        xp = np.zeros(self.shape); xp[self.sl] = x
        return np.fft.irfftn(np.fft.rfftn(xp) * self.fp, s=self.shape)[self.sl]

    def bwd(self, y):
        yp = np.zeros(self.shape); yp[self.sl] = y
        return np.fft.irfftn(np.fft.rfftn(yp) * self.fpi, s=self.shape)[self.sl]


def grad(u):
    g = np.zeros((3,) + u.shape)
    g[0, :-1] = u[1:] - u[:-1]
    g[1, :, :-1] = u[:, 1:] - u[:, :-1]
    g[2, ..., :-1] = u[..., 1:] - u[..., :-1]
    return g


def negdiv(g):
    d = np.zeros(g.shape[1:])
    d[0] = g[0, 0]; d[1:-1] = g[0, 1:-1] - g[0, :-2]; d[-1] = -g[0, -2]
    d[:, 0] += g[1, :, 0]; d[:, 1:-1] += g[1, :, 1:-1] - g[1, :, :-2]; d[:, -1] -= g[1, :, -2]
    d[..., 0] += g[2, ..., 0]; d[..., 1:-1] += g[2, ..., 1:-1] - g[2, ..., :-2]; d[..., -1] -= g[2, ..., -2]
    return d


def fista_tv_l1(ops, obs, lam1, lam_tv, iters):
    """min 0.5||Ax-y||^2 + lam1*||x||_1 + lam_tv*TV(x), x>=0, FISTA with adaptive restart.
    Stops early if the time budget is nearly exhausted (the current iterate is always a valid output)."""
    x = np.maximum(obs, 0).copy(); z = x.copy(); t = 1.0
    L = 1.0 + 8.0 * lam_tv
    for it in range(iters):
        if it % 5 == 4 and time_left() < 0.12:
            break
        g = ops.bwd(ops.fwd(z) - obs)
        gz = grad(z)
        nr = np.sqrt(gz[0] ** 2 + gz[1] ** 2 + gz[2] ** 2) + 1e-8
        g -= lam_tv * negdiv(gz / nr[None])
        xn = np.maximum(z - g / L - lam1 / L, 0)
        if np.sum((xn - x) * (z - xn)) > 0:
            t = 1.0
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = xn + ((t - 1.0) / tn) * (xn - x)
        x, t = xn, tn
    return x


def model_based(obs, psf):
    """Average of two TV-regularised solutions (lam_tv = 0.001 and 0.004): a hedge over the
    structure-dependent choice of the TV weight that was more robust than any single weight
    on the public examples (thin tubes/points prefer the smaller, extended blobs the larger)."""
    ops = Ops(obs, psf)
    x1 = fista_tv_l1(ops, obs, lam1=0.011, lam_tv=0.001, iters=30)
    x2 = fista_tv_l1(ops, obs, lam1=0.011, lam_tv=0.004, iters=30)
    return 0.5 * (x1 + x2)


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as d:
        obs = np.asarray(d['observed'], dtype=np.float64)
        psf = np.asarray(d['psf'], dtype=np.float64)
    obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(obs, 0.0, out=obs)
    psf_sum = float(psf.sum())
    if np.isfinite(psf_sum) and psf_sum > 1e-12:
        psf = psf / psf_sum
    psf = np.nan_to_num(psf, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(psf, 0.0, out=psf)

    est = model_based(obs, psf)
    est = np.asarray(est, dtype=np.float64)
    est = np.nan_to_num(est, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(est, 0.0, out=est)
    out = est.astype(np.float32)
    with open(outp, 'wb') as f:
        np.save(f, out, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())


if __name__ == '__main__':
    main()
