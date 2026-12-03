from itertools import combinations
import numpy as np


def indices(d, degree, kind="total"):
    out = [np.zeros(d, dtype=np.int16)]
    if kind == "total":
        def visit(prefix, left, j):
            if j == d:
                if any(prefix):
                    out.append(np.array(prefix, dtype=np.int16))
                return
            for k in range(left + 1):
                visit(prefix + [k], left - k, j + 1)
        visit([], degree, 0)
    else:
        def visit(prefix, product, j):
            if j == d:
                if any(prefix):
                    out.append(np.array(prefix, dtype=np.int16))
                return
            for k in range(degree // product):
                visit(prefix + [k], product * (k + 1), j + 1)
        visit([], 1, 0)
    return np.stack(out)


def features(x, ix):
    n, d = x.shape
    degree = int(ix.max())
    z = 2 * x - 1
    p = np.ones((n, d, degree + 1))
    if degree:
        p[:, :, 1] = z
    for k in range(2, degree + 1):
        p[:, :, k] = ((2 * k - 1) * z * p[:, :, k - 1]
                      - (k - 1) * p[:, :, k - 2]) / k
    p *= np.sqrt(2 * np.arange(degree + 1) + 1)
    a = np.ones((n, len(ix)))
    for j in range(d):
        a *= p[:, j, ix[:, j]]
    return a
