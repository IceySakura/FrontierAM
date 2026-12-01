"""Long-run covariance (integrated autocovariance) estimation from one trajectory.

Input: x (M, d) float64, rows in time order.  Output: d x d PSD matrix H estimating
    Sigma = lim_{n->inf} n Cov(mean of n consecutive draws) = sum_{k=-inf}^{inf} Gamma(k),
where Gamma(k) = Cov(x_t, x_{t+k}).

All estimators are built from the empirical autocovariance sequence
    G[k] = (1/M) sum_t (x_t - xbar)(x_{t+k} - xbar)^T ,  k = 0 .. K-1 ,
computed with FFTs.  Estimation is done in coordinates whitened by G[0] so that
the empirical lag-0 covariance is the identity; this keeps every step well
conditioned and makes the whole procedure equivariant under invertible linear
changes of the input coordinates (the score is invariant to those).
"""

import numpy as np

# ----------------------------------------------------------------------------
# autocovariance
# ----------------------------------------------------------------------------


def _next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


def autocov(xc, kmax):
    """Autocovariance G[k] (k=0..kmax) of centred series xc (M,d), normalised by M.

    G[k] = (1/M) sum_{t=0}^{M-1-k} xc_t xc_{t+k}^T   (so G[k]^T = G[-k]; G[k] is
    NOT symmetric for k >= 1).  Computed with zero-padded FFTs (all d^2 pairs).
    """
    M, d = xc.shape
    kmax = int(min(kmax, M - 1))
    n = _next_pow2(2 * M)
    F = np.fft.rfft(xc, n=n, axis=0)
    K = kmax + 1
    G = np.empty((K, d, d))
    for i in range(d):
        Fi = np.conj(F[:, i])
        for j in range(d):
            G[:, i, j] = np.fft.irfft(Fi * F[:, j], n=n)[:K]
    return G / M


def _chol_sqrt(A):
    """Cholesky with an eigenvalue fallback; returns L with A ~ L L^T."""
    try:
        return np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (A + A.T))
        w = np.maximum(w, max(1e-12 * max(float(w.max()), 1.0), 1e-300))
        return V * np.sqrt(w)


def whiten(G, L):
    """R[k] = L^{-1} G[k] L^{-T} for all k."""
    B = np.linalg.solve(L, G)
    R = np.linalg.solve(L, B.transpose(0, 2, 1))
    return R.transpose(0, 2, 1)


def _sym(A):
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def _psd(A):
    A = _sym(A)
    w, V = np.linalg.eigh(A)
    if w[0] < 0.0:
        A = (V * np.maximum(w, 0.0)) @ V.T
        A = _sym(A)
    return A


def _loewner_min(A, B):
    """min(A,B) in the Loewner order for symmetric PSD A, B."""
    w, V = np.linalg.eigh(B)
    w = np.maximum(w, 1e-14)
    Bi = _sym((V / w) @ V.T)
    S = _sym(Bi @ A @ Bi)
    q, U = np.linalg.eigh(S)
    S2 = (U * np.minimum(q, 1.0)) @ U.T
    L = np.linalg.cholesky(_psd(B) + 1e-14 * np.eye(B.shape[0]))
    return L @ S2 @ L.T


# ----------------------------------------------------------------------------
# VAR fitting (on the whitened ACF R with R[0] = I)
# ----------------------------------------------------------------------------


def companion(Phi):
    d, p, _ = Phi.shape
    dd = p * d
    C = np.zeros((dd, dd))
    C[:d, :] = Phi.reshape(d, dd)
    if p > 1:
        C[d:, :-d] = np.eye(dd - d)
    return C


def var_solve(R, p, ridge=0.0, eps=1e-3):
    """Yule-Walker VAR(p) fit from the ACF R (uses R[0..p]).

    Yule-Walker:  R[j] = sum_i Phi_i R[j-i],  j = 1..p,  R[-k] = R[k]^T.
    If the fit is non-stationary (spectral radius >= 1) the coefficient sum is
    shrunk multiplicatively toward the origin until the spectral radius is
    1 - eps; such fits are flagged ok=False (unstable) but still usable.

    Returns dict with keys p, Phi (d,p,d), Se, A (= sum Phi_i), sr, ld (log|Se|),
    S (long-run covariance in whitened coords), ok (stationary & finite).
    """
    d = R.shape[1]
    if p == 0:
        Se = R[0].copy()
        return dict(p=0, Phi=np.zeros((d, 0, d)), Se=Se, A=np.zeros((d, d)),
                    sr=0.0, ld=np.linalg.slogdet(Se)[1], S=Se.copy(), ok=True)
    T = np.empty((p * d, p * d))
    for a in range(p):
        for b in range(p):
            k = b - a
            T[a * d:(a + 1) * d, b * d:(b + 1) * d] = R[k] if k >= 0 else R[-k].T
    Y = np.concatenate([R[j] for j in range(1, p + 1)], axis=1)       # (d, p*d)
    if ridge > 0:
        T = T + ridge * np.eye(p * d)
    try:
        B = np.linalg.solve(T, Y.T).T                                  # (d, p*d)
    except np.linalg.LinAlgError:
        return None
    Phi = B.reshape(d, p, d)
    Se = _sym(R[0] - B @ Y.T)
    try:
        sr = float(np.max(np.abs(np.linalg.eigvals(companion(Phi)))))
    except np.linalg.LinAlgError:
        return None
    ok = bool(np.isfinite(sr) and sr < 1.0 - 1e-9)
    if not np.isfinite(sr):
        return None
    if sr >= 1.0 - 1e-9:
        # shrink coefficients multiplicatively toward stationarity
        c = (1.0 - eps) / sr
        Phi = Phi * c
        sr = sr * c
    A = Phi.sum(axis=1)
    try:
        M1 = np.linalg.inv(np.eye(d) - A)
    except np.linalg.LinAlgError:
        return None
    S = _sym(M1 @ Se @ M1.T)
    ld = float(np.linalg.slogdet(Se)[1])
    if not (np.isfinite(S).all() and np.isfinite(ld)):
        return None
    return dict(p=p, Phi=Phi, Se=Se, A=A, sr=sr, ld=ld, S=S, ok=ok)


def var_fit(R, p):
    f = var_solve(R, p)
    if f is None or f['ok']:
        return f
    # retry with a small ridge (keeps the Toeplitz system well conditioned)
    ridge = 1e-6
    for _ in range(8):
        g = var_solve(R, p, ridge=ridge)
        if g is not None and g['ok']:
            return g
        ridge *= 10.0
    return f


def ar_acf(Phi, Se, n):
    """Implied ACF Gamma(0..n) of a VAR(p) fit (Gamma[k] = Cov(x_t, x_{t+k}))."""
    d = Se.shape[0]
    p = Phi.shape[1]
    dd = p * d
    G = np.zeros((n + 1, d, d))
    if p == 0:
        G[0] = Se
        return G
    C = companion(Phi)
    Q = np.zeros((dd, dd))
    Q[:d, :d] = Se
    X = np.linalg.solve(np.eye(dd * dd) - np.kron(C, C), Q.flatten()).reshape(dd, dd)
    G[0] = _sym(X[:d, :d])
    for k in range(1, n + 1):
        acc = np.zeros((d, d))
        for i in range(1, min(p, k) + 1):
            acc += Phi[:, i - 1, :] @ G[k - i]
        G[k] = acc
    return G


def ar_orders(R, M, pmax, crit='bic', kappa=1.0):
    """Fit VAR(p) for p = 0..pmax; return list of dicts with criterion values."""
    d = R.shape[1]
    out = []
    logM = np.log(M)
    for p in range(0, pmax + 1):
        f = var_fit(R, p)
        if f is None:
            break
        if crit == 'bic':
            pen = d * d * p * logM / M
        elif crit == 'aic':
            pen = 2.0 * d * d * p / M
        elif crit == 'hq':
            pen = 2.0 * d * d * p * np.log(logM) / M
        else:
            pen = float(crit) * d * d * p / M
        f['crit'] = f['ld'] + kappa * pen
        out.append(f)
    return out


# ----------------------------------------------------------------------------
# kernel (lag-window) estimators, on symmetrised whitened ACF A (A[0] = I)
# ----------------------------------------------------------------------------


def kernel_weights(b, kind):
    k = np.arange(1, b + 1, dtype=float)
    u = k / (b + 1.0)
    if kind == 'bartlett':
        return 1.0 - u
    if kind == 'tukey':          # Tukey-Hanning
        return 0.5 * (1 + np.cos(np.pi * u))
    if kind == 'parzen':
        return np.where(u <= 0.5, 1 - 6 * u ** 2 + 6 * u ** 3, 2 * (1 - u) ** 3)
    if kind == 'ft':             # flat top (trapezoid over [0, b])
        return np.where(u <= 0.5, 1.0, 2.0 * (1.0 - u))
    if kind == 'bt':             # trapezoid: 1 up to b/2, then linear down
        return np.where(u <= 0.5, 1.0, 2.0 * (1.0 - u))
    return np.ones_like(k)


def kernel_est(A, b, kind='bartlett'):
    """I + 2 sum_{k=1..b} w_k A[k]."""
    b = int(max(1, min(b, A.shape[0] - 1)))
    w = kernel_weights(b, kind)
    S = A[0] + 2.0 * np.einsum('k,kij->ij', w, A[1:b + 1])
    return _sym(S)


def geyer_ims(A):
    """Geyer initial monotone sequence estimator on symmetrised ACF A."""
    K = A.shape[0]
    n = K // 2
    if n < 1:
        return A[0].copy()
    Up = A[0:2 * n:2] + A[1:2 * n:2]
    good = 0
    for m in range(n):
        if np.linalg.eigvalsh(_sym(Up[m]))[0] <= 0.0:
            break
        good = m + 1
    good = max(good, 1)
    Up = Up[:good].copy()
    for m in range(1, good):
        Up[m] = _loewner_min(Up[m], Up[m - 1])
    S = -A[0] + 2.0 * Up.sum(axis=0)
    return _sym(S)


def acf_noise(A, M):
    """Approximate standard deviation of one entry of sym(R[k]) under the null
    of no correlation at lag k (whitened coordinates):  ~ 1/sqrt(M)."""
    return 1.0 / np.sqrt(M)


def auto_bandwidth(A, M, c=2.0, kind='ft'):
    """Choose a lag-window bandwidth from the decay of the whitened ACF.

    For each lag k the statistic t_k = ||sym(A[k])||_F / (noise * sqrt(n_entries))
    is compared with the threshold c.  Starting from a small bandwidth, the
    window is widened until the ACF beyond it is insignificant for a run of
    lags ("quiet region"), then the bandwidth is set to the beginning of the
    quiet region.  Returns b >= 2.
    """
    K = A.shape[0]
    d = A.shape[1]
    n_ent = d * (d + 1) / 2.0
    noise = acf_noise(A, M) * np.sqrt(n_ent)
    nr = np.sqrt(np.einsum('kij,kij->k', A, A)) / noise           # normalised norms
    # threshold on the normalised norm: c  (E||N(0,1)_{n_ent}|| ~ sqrt(n_ent) -> 1)
    small = nr < c
    Kmax = min(K - 1, max(10, int(M ** 0.5)))
    # find the first k0 such that small[k0..k0+L-1] all true (L grows with k0)
    k0 = 1
    while k0 < Kmax:
        L = max(3, k0 // 2)
        if k0 + L > K - 1:
            break
        if small[k0:k0 + L].all():
            break
        k0 += 1
    b = max(2, k0 - 1)
    return b


def kernel_auto(A, M, c=2.0, kind='ft', bmin=None, bmax=None):
    b = auto_bandwidth(A, M, c=c)
    if bmin is not None:
        b = max(b, bmin)
    if bmax is not None:
        b = min(b, bmax)
    return kernel_est(A, b, kind), b


# ----------------------------------------------------------------------------
# top-level helpers
# ----------------------------------------------------------------------------


def prepare(x, kmax=None):
    """Center, ACF, whiten.  Returns (R, L, M, d) with R[0] = I."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    M, d = x.shape
    xc = x - x.mean(0)
    if kmax is None:
        kmax = int(min(M - 1, max(600, M // 4)))
    G = autocov(xc, kmax)
    L = _chol_sqrt(_sym(G[0]))
    R = whiten(G, L)
    return R, L, M, d


def unwhiten(S, L):
    return _psd(L @ _sym(S) @ L.T)
