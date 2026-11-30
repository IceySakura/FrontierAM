"""fluorescence-deconvolution reference r2: Richardson-Lucy (Richardson 1972; Lucy 1974) with the sensitivity correction
A^T 1 and zero-boundary linear convolution (as the maintainer references), optional heavy-ball momentum or Biggs-Andrews
(1997) vector extrapolation, and optional total-variation regularisation (Dey et al. 2006) and l1 sparsity
(the Poisson sparse-reconstruction family of Harmany, Marcia and Willett 2012), numpy only, a fixed number
of iterations. Parameters: the FD_* environment variables during the selection sweep (SELECTION.md); the defaults are
the frozen configuration (CALIBRATION.md).

Usage: python3 solution.py INPUT.npz OUTPUT.npy
"""
import os
import sys

import numpy as np

K = int(os.environ.get('FD_K', '80'))                      # iterations
ACCEL = os.environ.get('FD_ACCEL', 'momentum')             # none | momentum | biggs
BETA = float(os.environ.get('FD_BETA', '0.4'))             # momentum coefficient, or Biggs-Andrews cap
TV = float(os.environ.get('FD_TV', '0'))                   # fixed TV weight
TV_C = float(os.environ.get('FD_TV_C', '0'))               # TV weight = TV_C x noise estimate (used when > 0)
L1_C = float(os.environ.get('FD_L1_C', '0'))               # l1 weight = L1_C x noise estimate (sparsity, SPIRAL-type)
EPS = 1e-7


def noise_level(observed: np.ndarray) -> float:
    """Relative noise estimate: median absolute deviation of a discrete Laplacian, over the mean intensity."""
    lap = 6 * observed[1:-1, 1:-1, 1:-1] - sum(
        observed[1 + dz:observed.shape[0] - 1 + dz, 1 + dy:observed.shape[1] - 1 + dy, 1 + dx:observed.shape[2] - 1 + dx]
        for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))
    mad = float(np.median(np.abs(lap - np.median(lap)))) / 0.6745 / np.sqrt(42.0)
    return mad / max(float(observed.mean()), EPS)


def tv_divergence(x: np.ndarray) -> np.ndarray:
    """div(grad x / |grad x|) with forward differences and a small smoothing constant (Dey et al. 2006)."""
    gz = np.diff(x, axis=0, append=x[-1:])
    gy = np.diff(x, axis=1, append=x[:, -1:])
    gx = np.diff(x, axis=2, append=x[:, :, -1:])
    norm = np.sqrt(gz * gz + gy * gy + gx * gx + 1e-8 * max(float(x.mean()), EPS) ** 2)
    gz, gy, gx = gz / norm, gy / norm, gx / norm
    return (gz - np.roll(gz, 1, axis=0) * (np.arange(x.shape[0]) > 0)[:, None, None]
            + gy - np.roll(gy, 1, axis=1) * (np.arange(x.shape[1]) > 0)[None, :, None]
            + gx - np.roll(gx, 1, axis=2) * (np.arange(x.shape[2]) > 0)[None, None, :])


def main(input_path: str, output_path: str) -> None:
    with np.load(input_path, allow_pickle=False) as data:
        observed = np.asarray(data['observed'], dtype=np.float64)
        psf = np.asarray(data['psf'], dtype=np.float64)
    shape, kernel = observed.shape, psf.shape
    full = tuple(s + k - 1 for s, k in zip(shape, kernel))
    offset = tuple((k - 1) // 2 for k in kernel)
    same = tuple(slice(o, o + s) for o, s in zip(offset, shape))
    inner = tuple(slice(0, s) for s in shape)
    H = np.fft.rfftn(psf, full, axes=(0, 1, 2))
    Hc = np.conj(H)

    def forward(x: np.ndarray) -> np.ndarray:      # zero-boundary convolution, centred ("same")
        return np.fft.irfftn(np.fft.rfftn(x, full, axes=(0, 1, 2)) * H, full, axes=(0, 1, 2))[same]

    def adjoint(r: np.ndarray) -> np.ndarray:
        padded = np.zeros(full)
        padded[same] = r
        return np.fft.irfftn(np.fft.rfftn(padded, axes=(0, 1, 2)) * Hc, full, axes=(0, 1, 2))[inner]

    sensitivity = np.maximum(adjoint(np.ones(shape)), EPS)
    sigma = noise_level(observed)
    weight = TV_C * sigma if TV_C > 0 else TV
    l1 = L1_C * sigma
    estimate = np.full(shape, max(float(observed.mean()), 1e-6))
    previous, last_step = estimate.copy(), None
    for iteration in range(K):
        if ACCEL == 'momentum' and iteration > 0:
            point = np.maximum(estimate + BETA * (estimate - previous), 0.0)
        elif ACCEL == 'biggs' and last_step is not None and iteration > 1:
            alpha = float(np.sum(step * last_step) / max(float(np.sum(last_step * last_step)), 1e-30))
            point = np.maximum(estimate + min(max(alpha, 0.0), BETA) * (estimate - previous), 0.0)
        else:
            point = estimate
        ratio = adjoint(observed / np.maximum(forward(point), EPS))
        denominator = sensitivity - weight * tv_divergence(point) if weight > 0 else sensitivity
        if l1 > 0:   # d/dx of l1 * sum(x) on the nonnegative orthant, in the multiplicative update's denominator
            denominator = denominator + l1 * sensitivity
        updated = np.maximum(point * ratio / np.maximum(denominator, 0.1 * sensitivity), 0.0)
        if ACCEL == 'biggs':
            last_step = step if iteration > 0 else None
            step = updated - point
        previous, estimate = estimate, updated
    np.save(output_path, np.nan_to_num(estimate, nan=0.0, posinf=0.0).astype(np.float32))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
