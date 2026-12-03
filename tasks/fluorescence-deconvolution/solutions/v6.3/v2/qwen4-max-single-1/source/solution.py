import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.fft import rfftn, irfftn


class SameConv:
    def __init__(self, psf, shape):
        self.shape = shape
        self.radius = tuple(k // 2 for k in psf.shape)
        self.pad = tuple(n + 2 * r for n, r in zip(shape, self.radius))
        self.crop = tuple(slice(r, r + n) for n, r in zip(shape, self.radius))
        self.H = rfftn(psf, s=self.pad)
        self.Hadj = rfftn(psf[::-1, ::-1, ::-1], s=self.pad)

    def forward(self, x):
        return irfftn(rfftn(x, s=self.pad) * self.H, s=self.pad)[self.crop]

    def adjoint(self, x):
        return irfftn(rfftn(x, s=self.pad) * self.Hadj, s=self.pad)[self.crop]


def grad_to(x, out):
    for a in range(3):
        src1 = [slice(None)] * 3
        src0 = [slice(None)] * 3
        dst = [slice(None)] * 3
        src1[a] = slice(1, None)
        src0[a] = slice(0, -1)
        dst[a] = slice(0, -1)
        out[a][tuple(dst)] = x[tuple(src1)] - x[tuple(src0)]
        last = [slice(None)] * 3
        last[a] = -1
        out[a][tuple(last)] = 0.0


def add_div_to(q, out):
    for a in range(3):
        out -= q[a]
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[a] = slice(1, None)
        src[a] = slice(0, -1)
        out[tuple(dst)] += q[a][tuple(src)]


def reconstruct(y, psf, deadline):
    shape = y.shape
    conv = SameConv(psf, shape)
    lam = float(np.clip(0.03 + 0.35 * float(psf.max()), 0.03, 0.22))
    tau = 0.25
    sigma = 0.25
    x = np.full(shape, max(float(y.mean()), 1e-6), dtype=np.float64)
    p = np.zeros(shape, dtype=np.float64)
    q = np.zeros((3,) + shape, dtype=np.float64)
    g = np.empty_like(q)
    xb = x.copy()
    four_sigma_y = 4.0 * sigma * y

    for it in range(120):
        v = p + sigma * conv.forward(xb)
        p = (v + 1.0 - np.sqrt((v - 1.0) ** 2 + four_sigma_y)) * 0.5
        grad_to(xb, g)
        q += sigma * g
        norm = np.sqrt(np.sum(q * q, axis=0))
        q *= lam / np.maximum(norm, lam)
        step = conv.adjoint(p)
        add_div_to(q, step)
        xn = np.maximum(0.0, x - tau * step)
        xb = 2.0 * xn - x
        x = xn
        if it % 5 == 4 and time.monotonic() > deadline - 0.15:
            break

    here = os.path.dirname(os.path.abspath(__file__))
    try:
        w = np.load(os.path.join(here, "weights.npy"), allow_pickle=False)
        if w.shape == (344,) and min(shape) >= 7:
            kernel = w[:343].reshape(7, 7, 7)
            pad = tuple(n + 6 for n in shape)
            crop = tuple(slice(3, 3 + n) for n in shape)
            x = irfftn(rfftn(x, s=pad) * rfftn(kernel, s=pad), s=pad)[crop] + w[343]
            np.maximum(x, 0.0, out=x)
    except Exception:
        pass
    return x


def main():
    inp, out = sys.argv[1], sys.argv[2]
    with np.load(inp, allow_pickle=False) as data:
        y = np.asarray(data["observed"], dtype=np.float64)
        psf = np.asarray(data["psf"], dtype=np.float64)
    try:
        deadline = float(os.environ["DECONV_DEADLINE_MONOTONIC"])
    except Exception:
        deadline = time.monotonic() + 1.0
    x = reconstruct(y, psf, deadline)
    np.save(out, x.astype(np.float32))


if __name__ == "__main__":
    main()
