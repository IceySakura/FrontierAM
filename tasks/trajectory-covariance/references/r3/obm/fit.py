"""Independent NumPy implementation of mcmcse 1.5-0, mcse.multi(..., method="obm",
adjust=FALSE, r=1). Weak control only, never used to fit the strong estimator.

Source for the conventions: CRAN mcmcse 1.5-0, R/batchSize.R, R/mcse_multi.R,
the C++ eureka / arp_approx / batchsize_cpp routines and src/mobmc.cpp.
Not used for r3 predictions. See SELECTION.md for the comparison policy.
"""
import sys

import numpy as np


def _pilot(acov, n):
    # Thresholded Levinson recursion. Preserve the release's *paired*
    # update of the inner coefficients (odd-length middle is skipped).
    phi = np.empty(0)
    poly = np.ones(1)
    innovation = prediction = acov[0]
    for j in range(1, len(acov)):
        if j > 1:
            rhs = poly @ acov[j-1:0:-1]
            last = -rhs / prediction
            inner = poly[1:].copy()
            half = len(inner) // 2
            if half:
                inner[:half] += last * poly[:-(half+1):-1]
                inner[-half:] += last * poly[half:0:-1]
            poly = np.r_[1.0, inner, last]
            prediction += last * rhs
        pacf = (acov[j] - phi @ acov[j-1:0:-1]) / prediction
        if abs(pacf) <= 1.959963984540054 / np.sqrt(n):
            break
        phi = np.r_[phi + pacf * poly[:0:-1], pacf]
        innovation *= 1 - pacf**2

    order = len(phi)
    denom = 1.0 - phi.sum()
    spectrum = innovation * n / (n - order - 1) / denom**2
    # sum_i phi_i sum_{k=1}^i k gamma_{i-k}
    integrated = np.cumsum(np.cumsum(acov[:order]))
    slope = (2 * (phi @ integrated) +
             (spectrum - acov[0]) * (phi @ np.arange(1, order + 1))) / denom
    return spectrum, slope


def _batch(x):
    n, p = x.shape
    y = x[-50000:]
    y = y - y.mean(axis=0)
    order = min(p, n - 1, int(10 * np.log10(n)))
    cov = np.array([(y[k:] * y[:len(y)-k]).mean(axis=0) * ((len(y)-k) / len(y))
                    for k in range(order + 1)])
    if np.any(cov[0] == 0):
        return 1
    f, g = np.array([_pilot(series, n) for series in cov.T]).T
    b = (1.5 * n * ((g @ g) / (f @ f))) ** (1/3)
    return max(1, min(int(b), n // (p + 1), n // 10))


def estimate(x):
    b = _batch(x)
    if b == 1:
        return np.cov(x, rowvar=False)
    # mobmC uses b/n, not nb/((n-b)(n-b+1)).
    sums = np.vstack((np.zeros(x.shape[1]), np.cumsum(x - x.mean(axis=0), axis=0)))
    means = (sums[b:] - sums[:-b]) / b
    return (means.T @ means) * (b / len(x))


if __name__ == "__main__":
    result = estimate(np.load(sys.argv[1], allow_pickle=False))
    np.save(sys.argv[2], np.ascontiguousarray(result, dtype="<f8"), allow_pickle=False)
