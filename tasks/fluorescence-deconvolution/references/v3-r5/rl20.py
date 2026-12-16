"""Independent public RL20 control (Richardson 1972, Lucy 1974)."""
import sys

import numpy as np


def solve(observed, psf):
    y = observed.astype(np.float64)
    full = tuple(n + k - 1 for n, k in zip(y.shape, psf.shape))
    inner = tuple(slice(n) for n in y.shape)
    same = tuple(slice(k // 2, n + k // 2) for n, k in zip(y.shape, psf.shape))
    axes = (0, 1, 2)
    h = np.fft.rfftn(psf.astype(np.float64), full, axes=axes)
    ht = h.conj()
    buf = np.zeros(full)

    def adjoint(r):
        buf[same] = r
        return np.fft.irfftn(np.fft.rfftn(buf) * ht, full, axes=axes)[inner]

    eps = 1e-12
    sensitivity = np.maximum(adjoint(np.ones_like(y)), eps)
    x = np.full_like(y, max(y.mean(), eps))
    for _ in range(20):
        mu = np.fft.irfftn(np.fft.rfftn(x, full, axes=axes) * h, full, axes=axes)[same]
        grad = adjoint(y / np.maximum(mu, eps))
        x *= np.maximum(grad, 0.) / sensitivity
    return x


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as data:
        output = solve(data['observed'], data['psf'])
    np.save(sys.argv[2], output, allow_pickle=False)
