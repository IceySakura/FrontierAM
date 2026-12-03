"""Per-dimension integration strategy on the unit cube; values come from ev(points).

d <= 2: tensor Gauss-Legendre (spectrally accurate on smooth parts at this point density).
d >= 3: one full scrambled Sobol' net of 2^m <= budget points (randomized QMC); on the sample
functions this beat tensor Gauss-Legendre, stratified-adaptive variants and Legendre
regression control variates.
"""
import math

import numpy as np

from cub import gl_tensor


def sobol_points(d, n, seed):
    from scipy.stats import qmc
    m = int(math.floor(math.log2(max(n, 1))))
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2(m)


def integrate(ev, d, budget, seed):
    if budget < 1:
        return None
    if d == 1:
        return gl_tensor(ev, [min(budget, 200)])[0]
    if d == 2:
        n = int(math.floor(math.sqrt(budget) + 1e-9))
        return gl_tensor(ev, [n, n])[0]
    X = sobol_points(d, budget, seed)
    y = ev(X)
    y = y[np.isfinite(y)]
    return float(np.mean(y)) if y.size else None
