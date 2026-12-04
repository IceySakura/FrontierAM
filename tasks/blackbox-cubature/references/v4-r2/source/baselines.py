"""Exact baseline methods from blackbox-cubature v4 reference (12 configurations)."""
import ctypes
import itertools
import math
import os

import numpy as np


def qmc_points(kind: str, d: int, n: int, seed: int) -> np.ndarray:
    try:
        import qmcpy
        if kind == 'dnb2':
            return np.asarray(qmcpy.DigitalNetB2(d, seed=seed)(n), dtype=float)
        if kind == 'halton':
            return np.asarray(qmcpy.Halton(d, seed=seed)(n), dtype=float)
        return np.asarray(qmcpy.Lattice(d, seed=seed)(n), dtype=float)
    except ImportError:
        from scipy.stats import qmc
        if kind == 'halton':
            return np.asarray(qmc.Halton(d, scramble=True, seed=seed).random(n), dtype=float)
        m = int(round(math.log2(n)))
        if 2 ** m == n:
            return np.asarray(qmc.Sobol(d, scramble=True, seed=seed).random_base2(m), dtype=float)
        return np.asarray(qmc.Sobol(d, scramble=True, seed=seed).random(n), dtype=float)


def qmc_mean(f, d: int, budget: int, seed: int, kind: str, transform=None) -> float:
    x = qmc_points(kind, d, budget, seed)
    if transform == 'baker':
        x = 1.0 - np.abs(2.0 * x - 1.0)
    return float(np.mean(f(x)))


def legendre_design(x: np.ndarray, degree: int) -> np.ndarray:
    """Orthonormal tensor Legendre polynomials on [0,1]^d of total degree <= degree (first column constant 1)."""
    d = x.shape[1]
    t = 2.0 * x - 1.0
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


def qreg_fit(x: np.ndarray, y: np.ndarray, degree: int) -> float:
    A = legendre_design(x, degree)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0] + np.mean(y - A @ coef))


def max_degree(d: int, n: int) -> int:
    p = 0
    while p < 4 and math.comb(d + p + 1, p + 1) <= n // 4:
        p += 1
    return p


def qreg(f, d: int, budget: int, seed: int, degree) -> float:
    x = qmc_points('dnb2', d, budget, seed)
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


def pcubature(f, d: int, budget: int) -> float:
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


GM = {'l2': math.sqrt(9 / 70), 'l4': math.sqrt(9 / 10), 'l5': math.sqrt(9 / 19)}


def genz_malik_points(d: int) -> tuple[np.ndarray, list]:
    """Offsets (in half-widths) of the Genz-Malik degree-7 rule and the slices of its five point groups."""
    rows, groups = [np.zeros(d)], [slice(0, 1)]
    start = 1
    for lam in (GM['l2'], GM['l4']):
        for i in range(d):
            for sign in (1, -1):
                e = np.zeros(d)
                e[i] = sign * lam
                rows.append(e)
        groups.append(slice(start, start + 2 * d))
        start += 2 * d
    for i, j in itertools.combinations(range(d), 2):
        for si, sj in itertools.product((1, -1), repeat=2):
            e = np.zeros(d)
            e[i], e[j] = si * GM['l4'], sj * GM['l4']
            rows.append(e)
    groups.append(slice(start, start + 2 * d * (d - 1)))
    start += 2 * d * (d - 1)
    for signs in itertools.product((1, -1), repeat=d):
        rows.append(np.array(signs) * GM['l5'])
    groups.append(slice(start, start + 2 ** d))
    return np.array(rows), groups


def hcubature(f, d: int, budget: int) -> float:
    offsets, (g1, g2, g3, g4, g5) = genz_malik_points(d)
    n = len(offsets)
    w = [(12824 - 9120 * d + 400 * d * d) / 19683, 980 / 6561, (1820 - 400 * d) / 19683, 200 / 19683, 6859 / 19683 / 2 ** d]
    we = [(729 - 950 * d + 50 * d * d) / 729, 245 / 486, (265 - 100 * d) / 1458, 25 / 729]

    def rule(center, half):
        y = np.asarray(f(center + offsets * half), dtype=float)
        s = [y[g1].sum(), y[g2].sum(), y[g3].sum(), y[g4].sum(), y[g5].sum()]
        vol = float(np.prod(2 * half))
        r7 = vol * sum(wi * si for wi, si in zip(w, s))
        r5 = vol * sum(wi * si for wi, si in zip(we, s[:4]))
        c = y[0]
        diff = [abs(y[1 + 2 * i] + y[2 + 2 * i] - 2 * c - (y[1 + 2 * d + 2 * i] + y[2 + 2 * d + 2 * i] - 2 * c) / 7)
                for i in range(d)]
        return r7, abs(r7 - r5), int(np.argmax(diff))

    import heapq
    center, half = np.full(d, 0.5), np.full(d, 0.5)
    r, err, axis = rule(center, half)
    heap, used, total = [(-err, 0, center, half, r, axis)], n, r
    tick = 1
    while heap and used + 2 * n <= budget:
        _, _, c, h, r, axis = heapq.heappop(heap)
        total -= r
        h2 = h.copy()
        h2[axis] /= 2
        for sign in (-1, 1):
            c2 = c.copy()
            c2[axis] += sign * h2[axis]
            r2, e2, a2 = rule(c2, h2)
            total += r2
            heapq.heappush(heap, (-e2, tick, c2, h2, r2, a2))
            tick += 1
        used += 2 * n
    return float(total)


def gauss_tensor(f, d: int, budget: int) -> float:
    m = max(1, int(math.floor(budget ** (1 / d) + 1e-9)))
    nodes, weights = np.polynomial.legendre.leggauss(m)
    nodes, weights = (nodes + 1) / 2, weights / 2
    grid = np.array(list(itertools.product(nodes, repeat=d)))
    wts = np.array([math.prod(t) for t in itertools.product(weights, repeat=d)])
    return float(np.asarray(f(grid), dtype=float) @ wts)
