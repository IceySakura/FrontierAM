"""Same 20 Richardson–Lucy updates as the supplied reference, with cached kernel transforms."""
import sys

import numpy as np
from scipy.fft import irfftn, next_fast_len, rfftn


def restore(observed, psf):
    shape = tuple(next_fast_len(n + k - 1, real=True) for n, k in zip(observed.shape, psf.shape))
    crop = tuple(slice(k // 2, k // 2 + n) for n, k in zip(observed.shape, psf.shape))
    forward = rfftn(psf, shape)
    adjoint = rfftn(psf[::-1, ::-1, ::-1], shape)

    def convolve(volume, transform):
        return irfftn(rfftn(volume, shape) * transform, shape)[crop].copy()

    x = np.full_like(observed, max(float(observed.mean()), 1e-6))
    for _ in range(20):
        blurred = convolve(x, forward)
        x *= convolve(observed / np.maximum(blurred, 1e-7), adjoint)
        np.maximum(x, 0.0, out=x)
    return x


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as data:
        reconstruction = restore(data['observed'].astype(np.float32), data['psf'].astype(np.float32))
    np.save(sys.argv[2], reconstruction)
