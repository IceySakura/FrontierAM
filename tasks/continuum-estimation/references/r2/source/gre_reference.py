#!/usr/bin/env python3
"""GRE (Oates, Karvonen, Teckentrup, Strocchi & Niederer, JRSS-B 2024): y(x) = mu + x^r g(x), g a Gaussian process with
a Matern or Gaussian kernel; mu is the generalised least-squares estimate under the hyperparameters chosen on a fixed
grid. r2 tunes only the grid and the selection on the public cases (../SELECTION.md): CONFIG keeps the two smooth
kernels (Matern 5/2 and Gaussian); with s 'all' it reproduces the maintainer's reference exactly."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

GRIDS = {
    'r': {'base': [.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3], 'fine': [0.25 * k for k in range(1, 17)]},
    's': {'all': [0, 1, 2, math.inf], 'no0': [1, 2, math.inf], 'smooth': [2, math.inf]},
    'ell': {'base': [.1, .2, .5, 1, 2, 5, 10, 15, 20, 100], 'log16': [float(v) for v in np.geomspace(0.05, 200, 16)]},
}
CONFIG = {'r': 'base', 's': 'smooth', 'ell': 'base', 'select': 'ml', 'nugget': 1e-12}
if os.environ.get('GRE_CONFIG'):
    CONFIG = {**CONFIG, **json.loads(os.environ['GRE_CONFIG'])}


def kernel(D, s):
    if s == 0:
        return np.exp(-D)
    if s == 1:
        z = math.sqrt(3) * D
        return (1 + z) * np.exp(-z)
    if s == 2:
        z = math.sqrt(5) * D
        return (1 + z + z * z / 3) * np.exp(-z)
    return np.exp(-D * D)


def gre(x, y, config=None):
    config = config or CONFIG
    x = np.asarray(x, float).reshape(-1, 1)
    y = np.asarray(y, float)
    xn = x / max(x)
    n = len(y)
    I = np.eye(n)
    models = []
    for r in GRIDS['r'][config['r']]:
        b = xn[:, 0] ** r
        A1 = 1 / b
        A2 = y * A1
        for s in GRIDS['s'][config['s']]:
            for ell in GRIDS['ell'][config['ell']]:
                D = np.abs(xn - xn.T) / ell
                K = kernel(D, s) + config['nugget'] * I
                sign, ld = np.linalg.slogdet(K)
                if sign <= 0:
                    continue
                try:
                    Ki = np.linalg.solve(K, I)
                except np.linalg.LinAlgError:
                    continue
                den = float(A1 @ Ki @ A1)
                cr = float(A1 @ Ki @ A2)
                if den <= 0:
                    continue
                A4 = cr / den
                A5 = max(np.finfo(float).eps, float((A2 @ Ki @ A2 - cr * cr / den) / n))
                nlql = n * math.log(A5) + 2 * float(np.log(b).sum()) + float(ld)
                models.append((nlql, A4, A5))
    if not models:
        raise RuntimeError('no GRE model')
    if config['select'] == 'ml':
        best = models[0]
        for model in models[1:]:
            if model[0] < best[0]:
                best = model
        return float(best[1]), float(math.sqrt(best[2]))
    low = min(m[0] for m in models)
    weights = np.array([math.exp(-(m[0] - low) / 2) for m in models])
    weights /= weights.sum()
    mean = float(weights @ np.array([m[1] for m in models]))
    return mean, float(math.sqrt(weights @ np.array([m[2] for m in models])))


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: gre_reference.py INPUT OUTPUT')
    obj = json.loads(Path(sys.argv[1]).read_text())
    est, _ = gre(obj['x'], obj['y'])
    Path(sys.argv[2]).write_text(json.dumps({'estimate': est}, allow_nan=False))


if __name__ == '__main__':
    main()
