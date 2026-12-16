"""Pure-Python fallback solver (NumPy/SciPy only).

Used only when the compiled solver is unavailable. Same mathematics as the C++ solver:
adaptive Chebyshev expansion of exp(-tL) and phi1(-tL) on the Gershgorin interval of L.
"""
import sys
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, 'sdk')
from wire import ready, read_header, write_result


def bessel_ive(nu, K):
    ks = max(K + 60, int(np.ceil(nu)) + 60)
    f = np.zeros(ks + 2)
    f[ks + 1] = 1.0
    for k in range(ks, 0, -1):
        f[k - 1] = f[k + 1] + (2.0 * k / nu) * f[k]
        if abs(f[k - 1]) > 1e150:
            f[k - 1:] *= 1e-150
    return f[:K + 1] / (f[0] + 2.0 * np.sum(f[1:]))


def coeffs(a, b, K):
    nu, mu = (b - a) / 2.0, (a + b) / 2.0
    ive = bessel_ive(nu, K + 2)
    ea = np.exp(-a)
    c0 = np.zeros(K + 3)
    c0[0] = ea * ive[0]
    c0[1:] = 2.0 * ea * ive[1:] * (-1.0) ** np.arange(1, K + 3)
    d = -c0.copy()
    d[0] = 1.0 - c0[0]
    c1 = np.zeros(K + 3)
    for k in range(K + 1, 1, -1):
        c1[k - 1] = (2.0 / nu) * (d[k] - mu * c1[k]) - c1[k + 1]
    c1[0] = (d[1] - mu * c1[1] - 0.5 * nu * c1[2]) / nu
    c0, c1 = c0[:K + 1], c1[:K + 1]
    t0 = np.concatenate([np.cumsum(np.abs(c0)[::-1])[::-1], [0.0]])
    t1 = np.concatenate([np.cumsum(np.abs(c1)[::-1])[::-1], [0.0]])
    return c0, c1, t0, t1


def cheb_request(X, t, c0, c1, t0, t1, b0, b1, atol, rtol, safety=6.0):
    """Adaptive Chebyshev evaluation; returns (y, degree) or (None, k) if the coefficients ran out."""
    y = c0[0] * b0 + t * c1[0] * b1
    tp0, tp1 = b0, b1
    tc0, tc1 = X(b0), X(b1)
    y = y + c0[1] * tc0 + t * c1[1] * tc1
    win = [max(np.abs(tp0).max(), np.abs(tp1).max()), max(np.abs(tc0).max(), np.abs(tc1).max())]
    k = 1
    while True:
        k += 1
        if k + 1 > len(c0) - 1:
            return None, k
        tn0, tn1 = 2.0 * X(tc0) - tp0, 2.0 * X(tc1) - tp1
        y = y + c0[k] * tn0 + t * c1[k] * tn1
        win = (win + [max(np.abs(tn0).max(), np.abs(tn1).max())])[-8:]
        est = max(win) * (t0[k + 1] + t * t1[k + 1])
        if est <= (atol + rtol * np.abs(y).max()) / safety or k > 100000:
            return y, k
        tp0, tp1, tc0, tc1 = tc0, tc1, tn0, tn1


def main():
    ready()
    h = read_header()
    n, t, rtol, atol = h['n'], float(h['t']), float(h['rtol']), float(h['atol'])
    L = sp.csr_matrix((h['data'], h['indices'], h['indptr'].astype(np.int64)), shape=(n, n))
    hi = float(np.abs(L).sum(1).max())
    if t == 0.0 or hi == 0.0:
        for _ in range(h['requests']):
            b0 = np.frombuffer(sys.stdin.buffer.read(8 * n), dtype='<f8')
            b1 = np.frombuffer(sys.stdin.buffer.read(8 * n), dtype='<f8')
            write_result(b0 + t * b1)
        return
    lo = 0.0
    X = lambda v: (2.0 * (L @ v) - (lo + hi) * v) / (hi - lo)
    nu = 0.5 * t * (hi - lo)
    tol = (atol + rtol * 0.1) / 6.0
    mpred = np.sqrt(2.0 * nu * np.log(1.0 / max(tol, 1e-300))) + 8.0
    K = int(mpred + 30.0 * nu / mpred + 200)
    c0, c1, t0, t1 = coeffs(t * lo, t * hi, K)
    for _ in range(h['requests']):
        b0 = np.frombuffer(sys.stdin.buffer.read(8 * n), dtype='<f8')
        b1 = np.frombuffer(sys.stdin.buffer.read(8 * n), dtype='<f8')
        while True:
            y, k = cheb_request(X, t, c0, c1, t0, t1, b0, b1, atol, rtol)
            if y is not None:
                break
            K = 2 * K + 400          # coefficients truncated too early: widen and restart the request
            c0, c1, t0, t1 = coeffs(t * lo, t * hi, K)
        write_result(y)


if __name__ == '__main__':
    main()
