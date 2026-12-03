"""blackbox-cubature v4 strong reference: per-dimension choice among published cubature methods (../SELECTION.md).

  pcubature  p-adaptive Clenshaw-Curtis cubature (S. G. Johnson's cubature library, as in HumanPortfolio-v1)
  dnb2       randomized base-2 digital net (Sobol' with linear matrix scrambling and digital shift; QMCPy), mean
  lattice    randomly shifted rank-1 lattice (QMCPy), optionally periodized (baker's transform), mean
  halton     randomized Halton (QMCPy), mean
  qreg-p     quasi-regression (Owen 1992; regression control variates): least squares on the randomized points with the
             tensor Legendre polynomials of total degree <= p, the integral of the fit plus the mean residual
  qreg-cv    the same with p in 0..4 chosen by 8-fold cross-validation on the points

Every value comes from a query (batches of at most 512 points, the budget 2048). The configuration (method per
dimension) is CONFIG; R4_CONFIG (JSON) overrides it for the selection sweep only.
"""
import ctypes
import itertools
import json
import math
import os
import sys

import numpy as np

CONFIG = {'2': 'pcubature', '3': 'lattice-baker', '5': 'lattice-baker', '8': 'lattice-baker'}   # ../CALIBRATION.md
if os.environ.get('R4_CONFIG'):
    CONFIG = json.loads(os.environ['R4_CONFIG'])


def points(kind: str, d: int, n: int, seed: int) -> np.ndarray:
    import qmcpy
    if kind == 'dnb2':
        return np.asarray(qmcpy.DigitalNetB2(d, seed=seed)(n), dtype=float)
    if kind == 'halton':
        return np.asarray(qmcpy.Halton(d, seed=seed)(n), dtype=float)
    return np.asarray(qmcpy.Lattice(d, seed=seed)(n), dtype=float)


def qmc_mean(f, d, budget, seed, kind, transform=None):
    x = points(kind, d, budget, seed)
    if transform == 'baker':   # periodizing: integral unchanged, f(baker(x)) is periodic
        x = 1 - np.abs(2 * x - 1)
    return float(np.mean(f(x)))


def legendre_design(x: np.ndarray, degree: int) -> np.ndarray:
    """Orthonormal tensor Legendre polynomials on [0,1]^d of total degree <= degree (first column constant 1)."""
    d = x.shape[1]
    t = 2 * x - 1
    P = [np.ones_like(t), t]
    for k in range(2, degree + 1):
        P.append(((2 * k - 1) * t * P[k - 1] - (k - 1) * P[k - 2]) / k)
    cols = []
    for total in range(degree + 1):
        for alpha in itertools.product(range(total + 1), repeat=d):
            if sum(alpha) != total:
                continue
            col = np.ones(len(x))
            for j, a in enumerate(alpha):
                if a:
                    col = col * P[a][:, j] * math.sqrt(2 * a + 1)
            cols.append(col)
    return np.stack(cols, axis=1)


def qreg_fit(x, y, degree):
    A = legendre_design(x, degree)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0] + np.mean(y - A @ coef))


def max_degree(d: int, n: int) -> int:
    p = 0
    while p < 4 and math.comb(d + p + 1, p + 1) <= n // 4:
        p += 1
    return p


def qreg(f, d, budget, seed, degree):
    x = points('dnb2', d, budget, seed)
    y = np.asarray(f(x), dtype=float)
    if degree == 'cv':
        folds = np.arange(len(y)) % 8
        best, best_p = None, 0
        for p in range(max_degree(d, int(len(y) * 7 / 8)) + 1):
            err = 0.0
            for k in range(8):
                train, test = folds != k, folds == k
                A = legendre_design(x[train], p)
                coef, *_ = np.linalg.lstsq(A, y[train], rcond=None)
                err += float(np.sum((legendre_design(x[test], p) @ coef - y[test]) ** 2))
            if best is None or err < best:
                best, best_p = err, p
        degree = best_p
    return qreg_fit(x, y, min(int(degree), max_degree(d, len(y))))


def pcubature(f, d, budget):
    lib = ctypes.CDLL(os.environ['FRONTIS_PCUBATURE_LIB'])
    CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ctypes.c_double), ctypes.c_void_p,
                          ctypes.c_uint, ctypes.POINTER(ctypes.c_double))
    fn = lib.pcubature
    fn.argtypes = [ctypes.c_uint, CB, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_double),
                   ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                   ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    fn.restype = ctypes.c_int
    count = [0]

    @CB
    def callback(ndim, xptr, _data, _fdim, yptr):
        if count[0] >= budget:
            return 1
        yptr[0] = float(f(np.ctypeslib.as_array(xptr, shape=(ndim,)).copy()[None, :])[0])
        count[0] += 1
        return 0

    lo, hi = (ctypes.c_double * d)(*([0.0] * d)), (ctypes.c_double * d)(*([1.0] * d))
    value, error = (ctypes.c_double * 1)(), (ctypes.c_double * 1)()
    fn(1, callback, None, d, lo, hi, budget, 0.0, 0.0, 0, value, error)
    return float(value[0])


def estimate(f, d: int, budget: int, seed: int, method: str) -> float:
    if method == 'pcubature':
        return pcubature(f, d, budget)
    if method in ('dnb2', 'halton', 'lattice'):
        return qmc_mean(f, d, budget, seed, method)
    if method == 'lattice-baker':
        return qmc_mean(f, d, budget, seed, 'lattice', 'baker')
    if method.startswith('qreg-'):
        return qreg(f, d, budget, seed, method.split('-', 1)[1])
    raise ValueError(method)


def main():
    init = json.loads(sys.stdin.readline())
    d, budget, seed = int(init['dimension']), int(init['budget']), int(init['seed'])

    def ask(x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = []
        for start in range(0, len(x), 512):
            print(json.dumps({'type': 'query', 'points': x[start:start + 512].tolist()}), flush=True)
            out += json.loads(sys.stdin.readline())['values']
        return np.asarray(out, dtype=float)

    value = estimate(ask, d, budget, seed, CONFIG[str(d)])
    print(json.dumps({'type': 'result', 'estimate': value}), flush=True)


if __name__ == '__main__':
    main()
