"""fluorescence-deconvolution reference r2: Richardson-Lucy (Richardson 1972; Lucy 1974) with the sensitivity correction
A^T 1 and zero-boundary linear convolution (as the maintainer references), optional heavy-ball momentum or Biggs-Andrews
(1997) vector extrapolation, and optional total-variation regularisation (Dey et al. 2006) and l1 sparsity; or the same
TV + l1 model solved by the Chambolle-Pock (2011) primal-dual algorithm with a Poisson KL or least-squares data term;
or DeconvolutionLab2's classics (Sage et al. 2017): regularised inverse filter, ICTM, projected Landweber
(the Poisson sparse-reconstruction family of Harmany, Marcia and Willett 2012), numpy only, a fixed number
of iterations. Parameters: the FD_* environment variables during the selection sweep (SELECTION.md); the defaults are
the frozen configuration (r3, 2026-12-03, selected on the v2 public cases: primal-dual, Poisson KL, 120 iterations,
TV 0.1 x the noise estimate, no l1; ../CALIBRATION.md).

Usage: python3 solution.py INPUT.npz OUTPUT.npy
"""
import os
import sys

import numpy as np

K = int(os.environ.get('FD_K', '120'))                      # iterations
ACCEL = os.environ.get('FD_ACCEL', 'none')             # none | momentum | biggs
BETA = float(os.environ.get('FD_BETA', '0.4'))             # momentum coefficient, or Biggs-Andrews cap
TV = float(os.environ.get('FD_TV', '0'))                   # fixed TV weight
TV_C = float(os.environ.get('FD_TV_C', '0.1'))            # TV weight = TV_C x noise estimate (used when > 0)
L1_C = float(os.environ.get('FD_L1_C', '0'))             # l1 weight = L1_C x noise estimate (sparsity, SPIRAL-type)
METHOD = os.environ.get('FD_METHOD', 'pd')                 # rl | pd (Chambolle-Pock) | rif | ictm | landweber
LAMBDA = float(os.environ.get('FD_LAMBDA', '0'))           # rif / ictm regularisation weight
DATA = os.environ.get('FD_DATA', 'kl')                     # pd data term: kl (Poisson) | ls (least squares)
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


def gradient(x: np.ndarray) -> np.ndarray:
    """Forward differences with a zero last difference (Neumann), stacked on a leading axis."""
    g = np.zeros((3,) + x.shape)
    g[0, :-1] = x[1:] - x[:-1]
    g[1, :, :-1] = x[:, 1:] - x[:, :-1]
    g[2, :, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    return g


def divergence(g: np.ndarray) -> np.ndarray:
    """Negative adjoint of gradient()."""
    d = np.zeros(g.shape[1:])
    d[:-1] += g[0, :-1]
    d[1:] -= g[0, :-1]
    d[:, :-1] += g[1, :, :-1]
    d[:, 1:] -= g[1, :, :-1]
    d[:, :, :-1] += g[2, :, :, :-1]
    d[:, :, 1:] -= g[2, :, :, :-1]
    return d


def primal_dual(observed, forward, adjoint, iterations, tv, l1, data):
    """Chambolle-Pock (2011) for min_{x>=0} D(b, Ax) + tv TV(x) + l1 |x|_1 with D the Poisson KL or least squares."""
    step = 0.99 / np.sqrt(1.0 + 12.0)          # |A| <= 1 (nonnegative PSF of unit sum), |grad|^2 <= 12 in 3-D
    x = np.full(observed.shape, max(float(observed.mean()), 1e-6))
    bar = x.copy()
    y1 = np.zeros(observed.shape)
    y2 = np.zeros((3,) + observed.shape)
    for _ in range(iterations):
        v = y1 + step * forward(bar)
        if data == 'kl':                          # prox of the conjugate of z - b log z
            y1 = 0.5 * (v + 1.0 - np.sqrt((v - 1.0) ** 2 + 4.0 * step * observed))
        else:                                     # prox of the conjugate of 0.5 |z - b|^2
            y1 = (v - step * observed) / (1.0 + step)
        if tv > 0:
            y2 = y2 + step * gradient(bar)
            norm = np.sqrt(np.sum(y2 * y2, axis=0))
            y2 = y2 / np.maximum(1.0, norm / tv)
        previous = x
        x = np.maximum(x - step * (adjoint(y1) - (divergence(y2) if tv > 0 else 0.0) + l1), 0.0)
        bar = 2.0 * x - previous
    return x


def regularised_inverse(observed: np.ndarray, psf: np.ndarray, weight: float) -> np.ndarray:
    """Regularised inverse filter (Tikhonov with a Laplacian, periodic FFT on the image grid; DeconvolutionLab2's RIF)."""
    kernel = np.zeros(observed.shape)
    kernel[tuple(slice(0, k) for k in psf.shape)] = psf
    kernel = np.roll(kernel, tuple(-(k // 2) for k in psf.shape), axis=(0, 1, 2))
    lap = np.zeros(observed.shape)
    lap[0, 0, 0] = 6.0
    for axis in range(3):
        for sign in (1, -1):
            idx = [0, 0, 0]
            idx[axis] = sign % observed.shape[axis]
            lap[tuple(idx)] = -1.0
    H = np.fft.rfftn(kernel, axes=(0, 1, 2))
    L = np.fft.rfftn(lap, axes=(0, 1, 2))
    B = np.fft.rfftn(observed, axes=(0, 1, 2))
    x = np.fft.irfftn(np.conj(H) * B / (np.abs(H) ** 2 + weight * np.abs(L) ** 2 + 1e-12), observed.shape, axes=(0, 1, 2))
    return np.maximum(x, 0.0)


def tikhonov_miller(observed, forward, adjoint, iterations, weight):
    """Iterative constrained Tikhonov-Miller (projected gradient on 0.5|Ax-b|^2 + 0.5 weight |grad x|^2, x >= 0)."""
    step = 1.0 / (1.0 + 12.0 * weight)
    x = np.maximum(observed.copy(), 0.0)
    for _ in range(iterations):
        g = adjoint(forward(x) - observed)
        if weight > 0:
            g = g - weight * divergence(gradient(x))
        x = np.maximum(x - step * g, 0.0)
    return x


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
    if METHOD in ('rif', 'ictm', 'landweber'):
        if METHOD == 'rif':
            estimate = regularised_inverse(observed, psf, LAMBDA)
        else:
            estimate = tikhonov_miller(observed, forward, adjoint, K, LAMBDA if METHOD == 'ictm' else 0.0)
        np.save(output_path, np.nan_to_num(estimate, nan=0.0, posinf=0.0).astype(np.float32))
        return
    if METHOD == 'pd':
        estimate = primal_dual(observed, forward, adjoint, K, weight, l1, DATA)
        np.save(output_path, np.nan_to_num(estimate, nan=0.0, posinf=0.0).astype(np.float32))
        return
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
