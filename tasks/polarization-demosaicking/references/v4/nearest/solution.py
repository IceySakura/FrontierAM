"""polarization-demosaicking v4 weak reference (the 0-point anchor): each angle's sample copied over its 2 x 2 cell."""
import numpy as np

PATTERN = ((90, 45), (135, 0))


def reconstruct(mosaic, sigma_n):
    mosaic = np.asarray(mosaic, dtype=np.float64)
    planes = []
    for angle in (0, 45, 90, 135):
        row, col = next((i, j) for i in range(2) for j in range(2) if PATTERN[i][j] == angle)
        planes.append(np.repeat(np.repeat(mosaic[row::2, col::2], 2, axis=0), 2, axis=1))
    return np.stack(planes)
