#!/usr/bin/env python3
"""Noise-adaptive nonnegative 3-D fluorescence deconvolution."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import time

START = time.monotonic()
DEADLINE = min(
    float(os.environ.get("DECONV_DEADLINE_MONOTONIC", START + 1.20)),
    START + 1.20,
) - 0.20

import numpy as np
from scipy import fft, ndimage, special


class Operator:
    def __init__(self, psf, shape):
        self.shape = shape
        self.full = tuple(fft.next_fast_len(s+k-1) for s,k in zip(shape, psf.shape))
        self.crop = tuple(slice(0, s) for s in shape)
        kernel = np.zeros(self.full, np.float32)
        kernel[tuple(slice(0, s) for s in psf.shape)] = psf
        kernel = np.roll(kernel, tuple(-(s//2) for s in psf.shape), axis=(0, 1, 2))
        self.h = fft.rfftn(kernel, workers=1)
        self.ht = self.h.conj()
        self.sens = self.adj(np.ones(shape, np.float32))

    def fwd(self, x):
        return fft.irfftn(fft.rfftn(x, self.full, workers=1)*self.h,
                         self.full, workers=1)[self.crop]

    def adj(self, x):
        return fft.irfftn(fft.rfftn(x, self.full, workers=1)*self.ht,
                         self.full, workers=1)[self.crop]


def estimate_read_noise(y):
    smoothed = ndimage.gaussian_filter(y, 1.5)
    center_weight = (1/(np.sqrt(2*np.pi)*1.5))**3
    independent_mean = (smoothed-center_weight*y)/(1-center_weight)
    interior = independent_mean[3:-3, 3:-3, 3:-3]
    if not interior.size:
        interior = independent_mean
    mask = independent_mean < np.percentile(interior, 15)
    if not np.any(mask):
        return 0.
    values = y[mask]
    pzero = np.clip(np.mean(values == 0), .001, .5)
    a = -special.ndtri(pzero)
    return float(np.mean(values)/(np.exp(-a*a/2)/np.sqrt(2*np.pi)+a*(1-pzero)))


def initialize(y, op):
    x = np.maximum(y, 0)
    z = x.copy()
    momentum = 1.
    step = 1/1.36
    for i in range(45):
        g = op.adj(op.fwd(z)-y) - .03*ndimage.laplace(z, mode="nearest")
        xn = np.maximum(z-step*g, 0)
        next_momentum = .5*(1+np.sqrt(1+4*momentum*momentum))
        z = xn + ((momentum-1)/next_momentum)*(xn-x)
        x, momentum = xn, next_momentum
        if i % 8 == 7 and time.monotonic() > DEADLINE:
            break
    return x


def refine(y, op, x, regularization):
    xbar = x.copy()
    dual = np.zeros((6, *y.shape), np.float32)
    sigma, tau = .0032, .9
    pairs = ((0, 1), (0, 2), (1, 2))
    root2 = np.float32(np.sqrt(2))
    for iteration in range(180):
        if iteration % 4 == 0 and time.monotonic() > DEADLINE:
            break
        for j in range(3):
            dual[j] += sigma*(np.roll(xbar, 1, j)+np.roll(xbar, -1, j)-2*xbar)
            edge = [slice(None)]*3
            edge[j] = [0, -1]
            dual[j][tuple(edge)] = 0
        for k, (j1, j2) in enumerate(pairs, 3):
            d = np.roll(xbar, -1, j1)-xbar
            dual[k] += sigma*root2*(np.roll(d, -1, j2)-d)
            for j in (j1, j2):
                edge = [slice(None)]*3
                edge[j] = -1
                dual[k][tuple(edge)] = 0
        norm = np.sqrt(np.sum(dual*dual, axis=0))
        dual /= np.maximum(norm/regularization, 1)
        g = op.adj(op.fwd(x)-y)
        for j in range(3):
            g += np.roll(dual[j], 1, j)+np.roll(dual[j], -1, j)-2*dual[j]
        for k, (j1, j2) in enumerate(pairs, 3):
            d = np.roll(dual[k], 1, j1)-dual[k]
            g += root2*(np.roll(d, 1, j2)-d)
        xn = np.maximum(x-tau*g, 0)
        xbar = 2*xn-x
        x = xn
    return x


def solve(y, psf):
    if not np.any(y):
        return np.zeros_like(y)
    op = Operator(psf, y.shape)
    sigma = estimate_read_noise(y)
    directory = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(os.path.join(directory, "weights.npz")) and os.path.isfile(os.path.join(directory, "kernels.so")):
        sys.path.insert(0, directory)
        from prior import learned_solve
        return learned_solve(y, psf, op, sigma, DEADLINE, directory)
    corrected = np.where(y == 0, -sigma*.798, y)
    highpass = np.diff(np.diff(np.diff(corrected, axis=0), axis=1), axis=2)
    variance = float(np.mean(highpass*highpass)/8)
    x = initialize(corrected, op)
    rms = max(float(np.sqrt(np.mean(x*x))), 1e-8)
    q = float(np.sum(psf*psf))
    density = max(float(corrected.mean()/op.sens.mean()/rms), .01)
    factor = max(.7, (density/.35)**1.5)**(1/(1+(q/.015)**3))
    regularization = max(7*variance/rms*q/(1+12*q)*factor, 1e-9)
    return refine(corrected, op, x, regularization)


def main():
    with np.load(sys.argv[1], allow_pickle=False) as data:
        y = np.asarray(data["observed"], dtype=np.float32)
        psf = np.asarray(data["psf"], dtype=np.float32)
    result = solve(y, psf)
    result = np.nan_to_num(result, copy=False, nan=0., posinf=0., neginf=0.)
    np.maximum(result, 0, out=result)
    with open(sys.argv[2], "wb") as output:
        np.save(output, result.astype(np.float32, copy=False), allow_pickle=False)


if __name__ == "__main__":
    main()
