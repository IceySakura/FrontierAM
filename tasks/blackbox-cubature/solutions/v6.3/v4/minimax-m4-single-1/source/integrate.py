"""Black-box cubature on [0,1]^d with a fixed budget of function evaluations.

Strategy
--------
d = 2 : tensor Gauss-Legendre, 45 x 45 = 2025 nodes (spectral accuracy for the smooth
        part of the integrand; the weights are the exact product weights).
d >= 3: randomized (scrambled) Sobol quasi-Monte Carlo, the mean of `budget` points.
        Tensor grids cannot reach a useful resolution in more dimensions and measured
        worse than the randomized net on the development samples.

The point set is decided from the problem dimension and the budget that are given in
the init message; the estimate is then computed from the returned function values.
The seed makes the randomized design reproducible.
"""
import json
import sys

import numpy as np

MAX_BATCH = 512


def gl_nodes(n):
    """Gauss-Legendre nodes/weights mapped to [0,1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def tensor_gl(orders):
    """Tensor-product Gauss-Legendre rule with per-dimension orders."""
    xs, ws = zip(*[gl_nodes(n) for n in orders])
    grids = np.meshgrid(*xs, indexing='ij')
    X = np.stack([g.ravel() for g in grids], axis=1)
    w = np.array([1.0])
    for wi in ws:
        w = np.multiply.outer(w, wi)
    return X, w.ravel()


def sobol(n, d, seed):
    from scipy.stats import qmc
    eng = qmc.Sobol(d, scramble=True, seed=seed)
    return eng.random(n)


def design(d, budget, seed):
    """returns (points, weights or None).  weights=None -> plain sample mean."""
    if d == 2:
        n = int(np.floor(np.sqrt(budget)))
        while n * n > budget:
            n -= 1
        X, W = tensor_gl([n, n])
        return X, W
    if d == 3:
        return sobol(budget, d, seed), None
    return sobol(budget, d, seed), None


def main():
    init = json.loads(sys.stdin.readline())
    d, budget, seed = int(init['dimension']), int(init['budget']), int(init.get('seed', 0))
    X, W = design(d, budget, seed)
    X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
    n = min(len(X), budget)
    X, W = X[:n], (None if W is None else W[:n])

    values = np.empty(n, dtype=float)
    for start in range(0, n, MAX_BATCH):
        pts = X[start:start + MAX_BATCH]
        sys.stdout.write(json.dumps({'type': 'query', 'points': pts.tolist()}) + '\n')
        sys.stdout.flush()
        reply = json.loads(sys.stdin.readline())
        values[start:start + len(pts)] = np.asarray(reply['values'], dtype=float)

    if W is None:
        est = float(np.mean(values))
    else:
        est = float(np.dot(W, values))
    if not np.isfinite(est):
        est = float(np.mean(values)) if np.all(np.isfinite(values)) else 0.0
    sys.stdout.write(json.dumps({'type': 'result', 'estimate': est}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
