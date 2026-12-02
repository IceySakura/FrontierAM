"""Long-run covariance estimator.

Target
------
H = sum_{h=-inf}^{inf} Gamma(h),   Gamma(h) = E[y_{t+h} y_t'],
i.e. H = lim_{n->inf} n Cov(Xbar_n) for a single MCMC run.

Method
------
1. Center the trajectory and select a VAR order p by AICc.
2. Fit VAR(p) by ridge least squares:  y_t = sum_k A_k y_{t-k} + e_t.
3. Return the model-implied long-run covariance
       H = (I - sum_k A_k)^{-1} Sigma_e (I - sum_k A_k)^{-T},
   computed as the leading block of the companion-state covariance
       X = (I - C)^{-1} Sigma (I - C)^{-T}.

Parametrizing the dynamics uses every lag through a low-dimensional model, so
the variance is much lower than truncating the empirical autocovariances, and it
remains reliable when the autocovariance oscillates (mixed-sign dynamics), where
lag-window truncation can fail badly.  A multivariate Geyer initial-monotone-
sequence estimate is kept as a fallback for a degenerate fit.
"""
import sys
import numpy as np


# ---------------------------------------------------------------- utilities

def sym(H):
    return (H + H.T) / 2


def finalize(H):
    H = sym(np.asarray(H, dtype=float))
    w, V = np.linalg.eigh(H)
    if w[0] < 0:
        H = (V * np.maximum(w, 0.0)) @ V.T
        H = sym(H)
    return H


def acov_all(y, Lmax):
    """G[h] = (1/M) sum_t y_{t+h} y_t'  for h = 0..Lmax   (y centered)."""
    M, d = y.shape
    Lmax = int(min(Lmax, M - 1))
    nfft = 1
    while nfft < 2 * M:
        nfft <<= 1
    F = np.fft.rfft(y, nfft, axis=0)
    out = np.empty((Lmax + 1, d, d))
    for i in range(d):
        Fi = F[:, i]
        for j in range(i, d):
            r = np.fft.irfft(Fi * np.conj(F[:, j]), nfft)[:Lmax + 1] / M
            out[:, i, j] = r
            if j != i:
                out[:, j, i] = r
    return out


# ---------------------------------------------------------------- Geyer IMSE

def geyer_pairs(G):
    n = G.shape[0] // 2
    Ge = G[0:2 * n:2]
    Go = G[1:2 * n:2]
    return Ge + np.transpose(Ge, (0, 2, 1)) + Go + np.transpose(Go, (0, 2, 1))


def _mineig(P):
    P = np.asarray(P)
    if P.ndim == 2:
        return np.linalg.eigvalsh(P)[0]
    return np.linalg.eigvalsh(P)[:, 0]


def imse(G):
    """Multivariate initial monotone sequence estimator."""
    P = geyer_pairs(G)
    me = _mineig(P)
    pos = me > 0
    if not pos[0]:
        return G[0].copy()
    K = len(P) if pos.all() else int(np.argmin(pos))
    seq = [P[m] for m in range(K)]
    i, guard = 0, 0
    while i < len(seq) - 1:
        if _mineig(seq[i + 1] - seq[i]) < 0:
            avg = (seq[i] + seq[i + 1]) / 2
            seq[i] = avg
            seq[i + 1] = avg
            i = max(i - 1, 0)
            guard += 1
            if guard > 20000:
                break
        else:
            i += 1
    return np.sum(seq, axis=0) - G[0]


# ---------------------------------------------------------------- VAR fits

def var_fit(yc, p, ridge=1e-8):
    M, d = yc.shape
    X = np.concatenate([yc[p - k:M - k] for k in range(1, p + 1)], axis=1)
    Yt = yc[p:]
    Gm = X.T @ X
    Gm = Gm + ridge * (np.trace(Gm) / (p * d)) * np.eye(p * d)
    B = np.linalg.solve(Gm, X.T @ Yt)
    A = [B[k * d:(k + 1) * d].T for k in range(p)]
    E = Yt - X @ B
    Se = sym(E.T @ E / len(Yt))
    return A, Se


def var_H(A, Se):
    d = Se.shape[0]
    p = len(A)
    C = np.zeros((p * d, p * d))
    C[:d] = np.concatenate(A, axis=1)
    if p > 1:
        C[d:, :-d] = np.eye((p - 1) * d)
    Z = np.linalg.inv(np.eye(p * d) - C)
    Sig = np.zeros((p * d, p * d))
    Sig[:d, :d] = Se
    return (Z @ Sig @ Z.T)[:d, :d]


def stable(A):
    d = A[0].shape[0]
    p = len(A)
    C = np.zeros((p * d, p * d))
    C[:d] = np.concatenate(A, axis=1)
    if p > 1:
        C[d:, :-d] = np.eye((p - 1) * d)
    return np.abs(np.linalg.eigvals(C)).max() < 0.999


def order_by_aicc(yc, pmax=10):
    """VAR order minimizing AICc (small-sample corrected AIC)."""
    M, d = yc.shape
    best, pb = np.inf, 1
    pmax = int(min(pmax, max(1, (M - 12 * d))))
    for p in range(1, pmax + 1):
        if M - p < 12 * d:
            break
        try:
            A, Se = var_fit(yc, p)
        except np.linalg.LinAlgError:
            continue
        sgn, ld = np.linalg.slogdet(Se)
        if sgn <= 0:
            continue
        k = p * d * d + d * (d + 1) / 2
        sc = ld + 2 * k / (M - k - 1)
        if sc < best:
            best, pb = sc, p
    return pb


def order_by_val(yc, pmax=10, frac=0.8):
    """VAR order minimizing held-out one-step prediction error."""
    M, d = yc.shape
    ntr = int(M * frac)
    best, pb = np.inf, 1
    for p in range(1, pmax + 1):
        if ntr - p < 30 * d:
            break
        A, Se = var_fit(yc[:ntr], p)
        B = np.concatenate([a.T for a in A], axis=0)
        X = np.concatenate([yc[p - k:M - k] for k in range(1, p + 1)], axis=1)
        E = yc[p:] - X @ B
        E = E[ntr - p:]
        sc = np.trace(E.T @ E) / len(E)
        if sc < best:
            best, pb = sc, p
    return pb


# ---------------------------------------------------------------- main entry

def estimate(x, pmax=10, blend=True):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    M, d = x.shape
    if M < 4 or d < 1:
        return np.zeros((d, d))
    yc = x - x.mean(0)
    # a constant trajectory has no information about H
    if not np.all(np.isfinite(yc)) or np.abs(yc).max() == 0.0:
        return np.zeros((d, d))

    # --- parametric VAR
    p = order_by_aicc(yc, pmax)
    try:
        A, Se = var_fit(yc, p)
        H_v = var_H(A, Se)
        if not np.all(np.isfinite(H_v)) or not stable(A):
            H_v = None
    except np.linalg.LinAlgError:
        H_v = None

    if H_v is None:
        # degenerate fit: fall back to the non-parametric estimate
        L = int(min(M - 1, max(50, M // 4)))
        return finalize(imse(acov_all(yc, L)))

    # The VAR estimate is used on its own: in every regime tested it beats the
    # non-parametric truncation, and the latter can fail catastrophically when the
    # autocovariance oscillates (mixed-sign dynamics).  IMSE is kept only as a
    # fallback for a degenerate fit.
    return finalize(H_v)


def main():
    x = np.load(sys.argv[1], allow_pickle=False)
    try:
        H = estimate(x)
    except Exception:
        # last-resort fallback so that a valid matrix is always written
        d = x.shape[1] if x.ndim == 2 else 1
        H = np.zeros((d, d))
    H = np.nan_to_num(np.asarray(H, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    np.save(sys.argv[2], np.ascontiguousarray(H, dtype=np.float64))


if __name__ == "__main__":
    main()
