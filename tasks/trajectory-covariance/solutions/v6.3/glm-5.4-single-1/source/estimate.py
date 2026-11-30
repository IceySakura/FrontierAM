"""Long-run covariance estimation from a single MCMC trajectory.

The estimator uses a sieve approach: an OLS VAR(p) is fitted for p=0..8,
with p=0 corresponding to the iid model H=C0.  The order is selected by AIC
(with the innovation covariance parameter count included in the constant).
The implied long-run covariance of the selected VAR is used when the order
is small.  A high selected order signals dynamics that a low-order VAR does
not capture (for example moving-average or long-memory behaviour), so a
flat-top lag-window estimate is used instead.
"""
import numpy as np

PMAX = 8
FALLBACK_C = 1.5


def autocov(X, maxlag):
    """Symmetrized biased autocovariances G[0..maxlag]."""
    M, d = X.shape
    Xc = X - X.mean(0)
    n = 1
    while n < 2 * M:
        n <<= 1
    F = np.fft.rfft(Xc, n=n, axis=0)
    G = np.empty((maxlag + 1, d, d))
    for i in range(d):
        Fi = F[:, i]
        for j in range(d):
            c = np.fft.irfft(Fi * np.conj(F[:, j]), n=n)
            G[:, i, j] = c[(n - np.arange(maxlag + 1)) % n] / M
    return 0.5 * (G + np.transpose(G, (0, 2, 1)))


def var_ols(X, p):
    """OLS VAR(p).  Returns A (p,d,d), Sigma_e, residual matrix."""
    M, d = X.shape
    Xc = X - X.mean(0)
    Y = Xc[p:]
    Z = np.hstack([Xc[p - j:M - j] for j in range(1, p + 1)])
    B, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    # B[j*d+b, a] is the coefficient of X_{t-j,b} in equation a.
    A = B.reshape(p, d, d).transpose(0, 2, 1)
    E = Y - Z @ B
    Sig = E.T @ E / max(M - p, 1)
    Sig = 0.5 * (Sig + Sig.T)
    return A, Sig, E


def var_h(A, Sig):
    d = Sig.shape[0]
    A1 = np.eye(d) - A.sum(axis=0)
    Ai = np.linalg.solve(A1, np.eye(d))
    H = Ai @ Sig @ Ai.T
    return 0.5 * (H + H.T)


def sample_cov(X):
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / max(X.shape[0], 1)
    return 0.5 * (C + C.T)


def flat_top(X, K):
    G = autocov(X, K)
    H = G[0].copy()
    for k in range(1, K + 1):
        u = k / K
        w = 1.0 if u <= 0.5 else 2.0 * (1.0 - u)
        H += 2.0 * w * G[k]
    return 0.5 * (H + H.T)


def project_psd(H):
    H = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
    H = 0.5 * (H + H.T)
    try:
        w, V = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        return np.diag(np.maximum(np.diag(H), 0.0))
    if w[0] < 0.0:
        H = (V * np.maximum(w, 0.0)) @ V.T
        H = 0.5 * (H + H.T)
    return H


def estimate(X):
    M, d = X.shape
    if M < 8 or d < 1:
        return project_psd(sample_cov(X))

    H0 = sample_cov(X)
    best_val = np.log(np.linalg.det(H0)) if np.linalg.det(H0) > 0 else np.inf
    best_p = 0
    best_H = H0
    # p=0 has no VAR parameters.  The innovation covariance parameter count
    # d(d+1)/2 is common to every model and cancels out.
    for p in range(1, min(PMAX, M - 2) + 1):
        try:
            A, Sig, E = var_ols(X, p)
            w = np.linalg.eigvalsh(Sig)
            if w[0] <= 0.0:
                continue
            val = np.log(np.linalg.det(Sig)) + (d * d * p) * 2.0 / M
            if val < best_val:
                A1 = np.eye(d) - A.sum(axis=0)
                if np.linalg.cond(A1) > 1e14:
                    continue
                H = var_h(A, Sig)
                scale0 = max(1.0, np.linalg.norm(H0))
                if np.isfinite(H).all() and np.linalg.norm(H) <= 1e10 * scale0:
                    best_val = val
                    best_p = p
                    best_H = H
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue

    if best_p <= 6:
        return project_psd(best_H)

    # High-order dynamics: use a flat-top lag window.  Its bandwidth is a
    # compromise between variance (small K) and truncation bias (large K).
    K = max(2, int(round(FALLBACK_C * M ** (1.0 / 3.0))))
    K = min(K, M - 2)
    try:
        H = flat_top(X, K)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        H = sample_cov(X)
    return project_psd(H)


def main():
    import sys
    inp, outp = sys.argv[1], sys.argv[2]
    X = np.load(inp, allow_pickle=False)
    if X.ndim == 1:
        X = X[:, None]
    X = np.asarray(X, dtype=np.float64)
    H = estimate(X)
    H = np.ascontiguousarray(H, dtype=np.float64)
    np.save(outp, H, allow_pickle=False)


if __name__ == "__main__":
    main()
