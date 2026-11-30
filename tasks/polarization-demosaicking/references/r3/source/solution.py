"""polarization-demosaicking reference r3: LEIC (Liu et al. 2024; the authors' LEPD/LEIC code, k = 1 in their example)
reimplemented in numpy only, with the mirror extension of the maintainer reference, and LEIC's own parameters tuned on
the public feedback scenes (SELECTION.md, CALIBRATION.md). PL_* environment variables override the parameters during the
selection sweep; the defaults are the frozen configuration.
"""
import os

import numpy as np

K = float(os.environ.get('PL_K', '0.5'))          # gradient classifier temperature (author: 1)
G = float(os.environ.get('PL_G', '1'))            # LEIC correction gain (author: 1)
R = float(os.environ.get('PL_R', '1'))            # neighbour / orthogonal weight ratio (author: sqrt 2)
S = float(os.environ.get('PL_S', '1'))            # second-order correction multiplier (author: 1)
KERNEL = os.environ.get('PL_KERNEL', 'bilinear3')  # bilinear3 (author) | binomial5
PAPER_ORDER = [2, 1, 0, 3]
PAD = 6


def expit(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def convolve_zero(image, taps):
    """Separable 2-D convolution with zero padding (scipy.ndimage.convolve, mode constant, of outer(taps, taps))."""
    r = len(taps) // 2
    h, w = image.shape
    padded = np.pad(image, ((r, r), (0, 0)))
    rows = sum(t * padded[i:i + h] for i, t in enumerate(taps))
    padded = np.pad(rows, ((0, 0), (r, r)))
    return sum(t * padded[:, j:j + w] for j, t in enumerate(taps))


def recon(raw):
    """LEPD then LEIC for the [0,45;135,90] mosaic, 0..255 units; planes (0, 45, 90, 135)."""
    height, width = raw.shape

    def at(image, row=0, col=0):
        return image[2 + row:height - 2 + row, 2 + col:width - 2 + col]

    def diagonal_estimate(col):
        near, far = at(raw, -1, col), at(raw, 1, -col)
        second = (2 * at(raw) - at(raw, -2, 2 * col) - at(raw, 2, -2 * col)) / 8
        variation = abs(near - far) / (2 ** 1.5) + (2 ** 1.5) * abs(second)
        return (near + far) / 2 + S * second, variation

    d, vd = diagonal_estimate(1)
    a, va = diagonal_estimate(-1)
    weight = expit(K * (va - vd))
    diagonal = np.zeros_like(raw)
    at(diagonal)[:] = weight * d + (1 - weight) * a
    residual = np.zeros_like(raw)
    at(residual)[:] = at(raw) - at(diagonal)

    def axis_estimate(row, col):
        contrast = abs(at(residual, row, col) - at(residual, -row, -col)) / 2
        curvature = (2 * at(residual) - at(residual, 2 * row, 2 * col) - at(residual, -2 * row, -2 * col)) / 4
        correction = S * (2 * at(raw) - at(raw, 2 * row, 2 * col) - at(raw, -2 * row, -2 * col)) / 4
        same = (at(raw, -row, -col) + at(raw, row, col)) / 2 + correction
        orthogonal = (at(diagonal, -row, -col) + at(diagonal, row, col)) / 2 + correction
        return contrast + 2 * abs(curvature), same, orthogonal

    vh, h_same, h_orth = axis_estimate(0, 1)
    vv, v_same, v_orth = axis_estimate(1, 0)
    wh = expit(K * (vv - vh))
    horizontal = wh * h_same + (1 - wh) * v_orth
    vertical = wh * h_orth + (1 - wh) * v_same
    phase = ((0, 1), (3, 2))
    planes = np.zeros((4, height, width))
    for row in range(2):
        for col in range(2):
            for channel, field in ((phase[row][col], at(raw)), (phase[1 - row][1 - col], at(diagonal)),
                                   (phase[row][1 - col], horizontal), (phase[1 - row][col], vertical)):
                at(planes[channel])[row::2, col::2] = field[row::2, col::2]
    taps = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 8.0 if KERNEL == 'binomial5' else np.array([1.0, 2.0, 1.0]) / 2.0
    w_orth, w_other = 1.0 / (1.0 + 2.0 * R), R / (1.0 + 2.0 * R)
    result = np.empty_like(planes)
    for row in range(2):
        for col in range(2):
            channel = phase[row][col]
            neighbours = (((channel - 1) % 4, w_other), ((channel + 1) % 4, w_other), ((channel + 2) % 4, w_orth))
            # the correction is linear in the residuals: one convolution of their weighted sum per channel
            diff = np.zeros_like(raw)
            diff[row::2, col::2] = sum(wt * (raw[row::2, col::2] - planes[n, row::2, col::2]) for n, wt in neighbours)
            result[channel] = sum(wt * planes[n] for n, wt in neighbours) + G * convolve_zero(diff, taps)
    return result


def reconstruct(raw):
    """(0, 45, 90, 135) float planes for the [[90, 45], [135, 0]] polarimeter, as the maintainer's reflect reference."""
    raw = np.asarray(raw, dtype=np.float64)
    span = float(np.ptp(raw))
    gain = 255 / span if span else 1.0
    extended = np.pad(raw, PAD, mode='reflect')
    planes = recon(extended * gain) / gain
    return planes[:, PAD:-PAD, PAD:-PAD][PAPER_ORDER]
