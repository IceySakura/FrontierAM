#!/usr/bin/env python3
"""Estimate the long-run covariance matrix H = lim n Cov(X_bar_n) of one trajectory.

Method: VAR(p) prewhitening (Yule-Walker, order by AICc restricted to stable,
positive-definite fits) followed by a Bartlett-kernel sum of the residual
autocovariances, mapped back through Psi(1) = (I - sum A_i)^{-1}.

Usage: run.py input.npy output.npy
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

# ---------------------------------------------------------------- autocovariance
def autocov(X, K):
    """Biased autocovariance Gamma(k) = (1/M) sum_t x_t x_{t+k}^T, k = 0..K.

    FFT based; components are handled one at a time to bound peak memory.
    The divisor M keeps the sequence a positive semidefinite one.
    """
    M, d = X.shape
    K = min(K, M - 1)
    Xc = np.ascontiguousarray(X - X.mean(0))
    n = 1 << int(2 * M - 1).bit_length()
    Z = np.fft.rfft(Xc, n=n, axis=0)
    del Xc
    out = np.empty((K + 1, d, d))
    Zc = Z.conj()
    for j in range(d):
        # blk[m, k] = sum_t x_j(t+m) x_k(t)  =>  Gamma(m)[k, j]
        blk = Z[:, j:j + 1] * Zc
        ac = np.fft.irfft(blk, n=n, axis=0)
        out[:, :, j] = ac[:K + 1]
        del blk, ac
    del Z, Zc
    return out / M


# ------------------------------------------------------------------ VAR helpers
def block_toeplitz(G, p):
    """Block Toeplitz covariance of (x_{t-1},...,x_{t-p}): T[i,j] = G[i-j]."""
    d = G.shape[1]
    T = np.empty((p * d, p * d))
    for i in range(p):
        Ti = T[i * d:(i + 1) * d]
        for j in range(p):
            k = i - j
            Ti[:, j * d:(j + 1) * d] = G[k] if k >= 0 else G[-k].T
    return T


def var_yw_all(G, P):
    """Yule-Walker VAR(p) fits for p = 0..P; returns [(A, V)] with A (p,d,d)."""
    d = G.shape[1]
    res = [(None, G[0].copy())]
    if P <= 0:
        return res
    T = block_toeplitz(G, P)
    rhs = np.ascontiguousarray(np.concatenate([G[k] for k in range(1, P + 1)], 0))
    for p in range(1, P + 1):
        n = p * d
        Tp = np.ascontiguousarray(T[:n, :n])
        try:
            Y = np.linalg.solve(Tp, rhs[:n])
        except np.linalg.LinAlgError:
            try:
                Y = np.linalg.solve(Tp + 1e-12 * float(np.trace(Tp)) / n * np.eye(n), rhs[:n])
            except np.linalg.LinAlgError:
                res.append((None, None))
                continue
        A = Y.T.reshape(p, d, d)
        V = G[0] - sum(A[i] @ G[i + 1] for i in range(p))
        res.append((A, V))
    return res


def companion_radius(A):
    p, d, _ = A.shape
    comp = np.zeros((p * d, p * d))
    comp[:d, :] = np.concatenate([A[i] for i in range(p)], 1)
    if p > 1:
        comp[d:, :d * (p - 1)] = np.eye(d * (p - 1))
    return float(np.abs(np.linalg.eigvals(comp)).max())


def select_order(fits, M, rad_max=0.999):
    """AICc over orders with a finite, PD, stable fit."""
    d = fits[0][1].shape[0]
    best_p, best_sc = 0, np.inf
    for p, (A, V) in enumerate(fits):
        if p == 0:
            k = 0
        else:
            if A is None:
                continue
            k = p * d * d
            try:
                if np.linalg.eigvalsh(V)[0] <= 0.0:
                    continue
            except np.linalg.LinAlgError:
                continue
            if companion_radius(A) > rad_max:
                continue
        sc = M * np.linalg.slogdet(V)[1] + 2.0 * k
        if k:
            sc += 2.0 * k * (k + 1.0) / max(M - k - 1.0, 1.0)
        if sc < best_sc:
            best_p, best_sc = p, sc
    return best_p


def residuals(X, A):
    M, d = X.shape
    p = 0 if A is None else A.shape[0]
    if p == 0:
        return X - X.mean(0)
    U = X[p:].copy()
    for i in range(p):
        U -= X[p - 1 - i:M - 1 - i] @ A[i].T
    return U


def kernel_sum(Gu, L):
    """Bartlett-weighted symmetric sum of autocovariances up to lag L."""
    S = Gu[0].copy()
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        if w > 0.0:
            S += w * (Gu[k] + Gu[k].T)
    return S


# ---------------------------------------------------------------- main estimator
PMAX = 40
LMAX = 512
BLOCK = 32
CSIG = 2.0


def block_lag(Gu, M, B=BLOCK, c=CSIG, Lmax=LMAX):
    """Kernel bandwidth from block-wise significance of the cumulative
    residual autocovariance.

    Individual residual autocovariances can be individually insignificant yet
    still accumulate to a meaningful amount, so lags are tested in blocks of
    B: the block sum is compared with its own sampling noise.
    """
    K = min(Gu.shape[0] - 1, Lmax)
    d = Gu.shape[1]
    Li = np.linalg.inv(np.linalg.cholesky(Gu[0]))
    thr = c * np.sqrt(B * 1.0 / M) * d
    L = 0
    j = 0
    while (j + 1) * B <= K:
        blk = np.zeros_like(Gu[0])
        for k in range(j * B + 1, (j + 1) * B + 1):
            blk = blk + Gu[k] + Gu[k].T
        W = Li @ blk @ Li.T
        if np.linalg.norm(W, 'fro') > thr:
            L = (j + 1) * B
            j += 1
        else:
            break
    return L


def estimate(X, Pmax=PMAX, Lmax=LMAX):
    M, d = X.shape
    P = int(min(Pmax, max(1, (M - 3) // (2 * d))))
    Lr = int(min(Lmax, M - 2))
    G = autocov(X, P)
    fits = var_yw_all(G, P)
    p = select_order(fits, M)
    A, V = fits[p]
    if A is None:
        Gf = autocov(X, Lr)
        return kernel_sum(Gf, block_lag(Gf, M))
    Psi = np.linalg.inv(np.eye(d) - A.sum(0))
    U = residuals(X, A)
    Gu = autocov(U, Lr)
    Lam = kernel_sum(Gu, block_lag(Gu, M))
    return Psi @ Lam @ Psi.T


def project_psd(H):
    """Symmetrise and clip negative eigenvalues beyond the allowed tolerance."""
    H = np.asarray(H, dtype=np.float64)
    H = (H + H.T) / 2.0
    if not np.isfinite(H).all():
        return np.zeros_like(H)
    ev, V = np.linalg.eigh(H)
    s = max(1.0, float(np.abs(ev).max()))
    if ev[0] < -1e-10 * s:
        ev = np.maximum(ev, 0.0)
        H = (V * ev) @ V.T
        H = (H + H.T) / 2.0
    return H


def shrink_factor(H, H1, H2, lo=0.8, hi=1.0):
    """MSE-optimal shrinkage of H toward zero, from a split-half replication.

    For an estimate whose whitened error is dominated by variance, scaling by
    c = d/(d+v) with v the estimated squared whitened error minimises the
    expected Frobenius error; v is estimated from the disagreement between the
    two half-sample estimates (each roughly twice as variable as the full one).
    """
    d = H.shape[0]
    try:
        s = max(float(np.trace(H)) / d, 1e-300)
        A = H + 1e-8 * s * np.eye(d)
        Lc = np.linalg.cholesky(A)
        W = np.linalg.solve(Lc, H1 - H2)
        W = np.linalg.solve(Lc, W.T).T
        v = float(np.sum(W ** 2)) / 4.0
        c = d / (d + v)
        return min(max(c, lo), hi)
    except Exception:
        return 1.0


def main(inp, outp):
    X = np.load(inp, allow_pickle=False)
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    M, d = X.shape
    H = None
    if M >= 8 and d >= 1:
        try:
            H = estimate(X)
        except Exception:
            H = None
        if H is not None and np.isfinite(H).all() and M >= 64:
            h = M // 2
            try:
                H1 = estimate(np.ascontiguousarray(X[:h]))
                H2 = estimate(np.ascontiguousarray(X[h:]))
                if (np.isfinite(H1).all() and np.isfinite(H2).all()
                        and H1.shape == H.shape and H2.shape == H.shape):
                    H = shrink_factor(H, H1, H2) * H
            except Exception:
                pass
        if H is None or not np.isfinite(H).all():
            try:
                G = autocov(X, min(M - 1, 32))
                H = G[0].copy()
            except Exception:
                H = None
    if H is None:
        H = np.zeros((d, d))
    H = project_psd(H)
    np.save(outp, np.ascontiguousarray(H, dtype='<f8'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
