import numpy as np
from scipy.special import roots_legendre


def gauss_integrate(query, dimension, budget):
    n = int(budget ** (1.0 / dimension) + 1e-8)
    nodes, weights = roots_legendre(n)
    points = np.array(np.meshgrid(*([(nodes + 1) / 2] * dimension), indexing="ij")).reshape(dimension, -1).T
    ww = weights / 2
    for _ in range(dimension - 1):
        ww = np.multiply.outer(ww, weights / 2)
    y = query(points)
    if np.ptp(y) == 0:
        return float(y[0])
    scale = float(np.max(np.abs(y)))
    if scale > 1e100 or 0 < scale < 1e-100:
        value = ww.ravel() @ (y / scale)
        return float(scale * np.clip(value, -1.0, 1.0))
    return float(ww.ravel() @ y)
