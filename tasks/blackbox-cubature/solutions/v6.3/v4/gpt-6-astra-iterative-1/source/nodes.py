"""Reproducible low-discrepancy point designs."""
import numpy as np
from scipy.stats import qmc


def make_points(d, n, seed, design="sobol"):
    seed = int(seed) % (1 << 64)
    power = int(np.ceil(np.log2(n)))
    if design in ("lattice", "tentlattice"):
        # First coordinates of Kuo's published embedded lattice generating vector.
        g = np.array([1, 182667, 213731, 255351, 96013, 116671, 479315, 424089], dtype=np.int64)[:d]
        size = 1 << power
        indices = np.arange(size, dtype=np.int64)
        reverse = np.zeros(size, dtype=np.int64)
        for j in range(power):
            reverse = (reverse << 1) | ((indices >> j) & 1)
        shift = np.random.default_rng(seed).random(d)
        x = ((reverse[:, None] * g[None, :]) % size) / size
        x = (x + shift) % 1
        if design == "tentlattice":
            x = np.abs(2 * x - 1)
    elif design.startswith("interlace"):
        from qmcpy import DigitalNetB2
        alpha = int(design[-1])
        x = DigitalNetB2(d, seed=seed, alpha=alpha)(1 << power)
    elif design == "antisobol":
        z = qmc.Sobol(d, scramble=True, seed=seed).random_base2(max(0, power - 1))
        x = np.vstack((z, 1 - z))
    else:
        x = qmc.Sobol(d, scramble=True, seed=seed).random_base2(power)
    return x[:n]
