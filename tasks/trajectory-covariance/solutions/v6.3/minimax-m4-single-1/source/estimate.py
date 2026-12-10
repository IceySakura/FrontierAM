"""Long-run covariance estimator for a single MCMC trajectory.

Method (all steps are affine equivariant, so the estimate transforms correctly
under the fixed invertible linear mixing applied to the inputs):

 1. centre the trajectory and whiten it with the Cholesky factor of the sample
    covariance, so that the sample covariance of y is the identity;
 2. sample autocovariances G[k] (k = 0..K) are obtained with one FFT;
 3. a flat-top (Politis-Romano) lag window estimate
        H(B) = G[0] + sum_{k>=1} w(k/B) (G[k] + G[k]^T)
    is formed, the bandwidth B being chosen by minimising an estimate of the
    mean squared error  ||bias(B)||_F^2 + tr Var(H(B))  in coordinates whitened
    by a pilot estimate.  The bias uses soft-thresholded autocovariances and the
    variance is evaluated exactly in the frequency domain,
        tr Var = 1/(pi M) int_0^pi W_B(lam)^2 [ (tr s)^2 + ||s||_F^2 ] dlam ;
 4. a least-squares VAR(p) model (order by BIC) is fitted to the same
    autocovariances; when its residuals are essentially white the implied
    parametric long-run covariance is averaged with the flat-top estimate
    (it is much more accurate when the dynamics really are linear);
 5. the result is mapped back to the original coordinates, symmetrised and
    projected on the positive semi-definite cone.
"""
import sys
import numpy as np


# --------------------------------------------------------------- basic tools
def acov(y, K):
    """Sample autocovariances G[k] = (1/M) sum_t y[t] y[t+k]^T, k = 0..K."""
    M, d = y.shape
    K = int(min(K, M - 1))
    n = 1 << int(np.ceil(np.log2(M + K + 1)))
    F = np.fft.rfft(y, n=n, axis=0)
    C = np.conj(F[:, :, None]) * F[:, None, :]
    r = np.fft.irfft(C, n=n, axis=0)[:K + 1]
    return r / M


def flattop_w(k, B):
    x = np.abs(k) / float(B)
    return np.where(x <= 0.5, 1.0, np.where(x <= 1.0, 2.0 * (1.0 - x), 0.0))


def kern_est(G, B):
    K = G.shape[0] - 1
    k = np.arange(1, min(K, int(np.ceil(B))) + 1)
    if k.size == 0:
        return 0.5 * (G[0] + G[0].T)
    w = flattop_w(k, B)
    acc = np.tensordot(w, G[1:k[-1] + 1], axes=(0, 0))
    S = G[0] + acc + acc.T
    return 0.5 * (S + S.T)


def psd_clip(H, floor=0.0):
    H = 0.5 * (H + H.T)
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, floor)
    return (V * w) @ V.T


def sqm(H):
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    w = np.maximum(w, 1e-8 * max(1.0, float(w.max())))
    return (V / np.sqrt(w)) @ V.T


def pw_lambda(G, M):
    """Politis-White style threshold: first lag after which correlations vanish."""
    K = G.shape[0] - 1
    s = np.sqrt(np.maximum(np.diag(G[0]), 1e-300))
    R = G / s[:, None] / s[None, :]
    sn = np.sqrt(np.log10(M) / M)
    Kn = max(5, int(np.ceil(np.sqrt(np.log10(M)))))
    lim = 2.0 * sn
    Kk = min(K, 400)
    for m in range(0, Kk - Kn):
        if np.all(np.abs(R[m + 1:m + Kn + 1]) < lim):
            return m
    return Kk - Kn


def band_grid(Kmax):
    b, out = 1.0, []
    while b <= Kmax:
        out.append(b)
        b *= 1.15
    return np.array(out)


def thresh_acov(G, M):
    """Soft threshold the sample autocovariances at their noise level."""
    K = G.shape[0] - 1
    nrm2 = np.sum(G * G, axis=(1, 2))
    if K > 8:
        hi = max(4, (K * 3) // 4)
        c0 = 0.5 * M * float(np.mean(nrm2[hi:K + 1]))
    else:
        c0 = float(nrm2[0])
    c0 = max(c0, float(nrm2[0]))
    tau2 = np.log(M) / M * c0
    f = np.maximum(0.0, 1.0 - tau2 / np.maximum(nrm2, 1e-300))
    f[0] = 1.0
    return G * f[:, None, None]


def spec_grid(Gd, lam):
    H = Gd.shape[0] - 1
    C = np.cos(lam[:, None] * np.arange(1, H + 1)[None, :])
    S = Gd[0][None, :, :] + 2.0 * (C @ Gd[1:].reshape(H, -1)).reshape(-1, Gd.shape[1], Gd.shape[2])
    return 0.5 * (S + np.swapaxes(S, 1, 2))


def var_trace(Gd, M, Bs, Kfull, nu=128, U=60.0):
    """tr Var(H(B)) for every bandwidth in Bs."""
    H = Gd.shape[0] - 1
    out = np.empty(len(Bs))
    u = np.arange(nu + 1) * (U / nu)
    for i, B in enumerate(Bs):
        Kb = int(min(Kfull, np.ceil(B)))
        kk = np.arange(1, Kb + 1)
        w = flattop_w(kk, B)
        lam = u / B
        lam = lam[lam < np.pi]
        if lam.size and lam[-1] < np.pi:
            lam = np.concatenate([lam, np.linspace(lam[-1], np.pi, 65)[1:]])
        W = 1.0 + 2.0 * (np.cos(lam[:, None] * kk[None, :]) @ w)
        s = spec_grid(Gd, lam)
        g = np.trace(s, axis1=1, axis2=2) ** 2 + np.sum(s * s, axis=(1, 2))
        out[i] = (1.0 / (np.pi * M)) * np.trapz(W * W * g, lam)
    return out


def mse_bandwidth(Gden, M):
    """Bandwidth minimising ||bias||_F^2 + tr Var in the given coordinates."""
    K = Gden.shape[0] - 1
    Bs = band_grid(K)
    nrm = np.sqrt(np.sum(Gden * Gden, axis=(1, 2)))
    sig = np.nonzero(nrm > 1e-8 * nrm[0])[0]
    H = int(min(K, max(int(sig[-1]) if sig.size else 0, 1)))
    vt = var_trace(Gden[:H + 1], M, Bs, K)
    k = np.arange(1, K + 1)
    acc = Gden[1:].sum(axis=0)
    best, bestB = np.inf, 1.0
    for i, B in enumerate(Bs):
        w = flattop_w(k, B)
        delta = acc - np.tensordot(w, Gden[1:], axes=(0, 0))
        tot = float(np.sum((delta + delta.T) ** 2)) + vt[i]
        if tot < best:
            best, bestB = tot, B
    return bestB


# ------------------------------------------------------------------ VAR part
def var_fit(G, p):
    d = G.shape[1]
    if p == 0:
        return np.zeros((0, d, d)), G[0].copy()
    idx = np.arange(p)
    Mb = G[np.abs(idx[None, :] - idx[:, None])].copy()
    for i in range(p):
        for j in range(p):
            if j > i:
                Mb[i, j] = G[j - i].T
    Mmat = Mb.transpose(0, 2, 1, 3).reshape(p * d, p * d)
    RHS = G[1:p + 1].reshape(p * d, d)
    try:
        A = np.linalg.solve(Mmat, RHS)
    except np.linalg.LinAlgError:
        A = np.linalg.lstsq(Mmat, RHS, rcond=None)[0]
    Om = G[0] - A.T @ RHS
    Om = 0.5 * (Om + Om.T)
    return A.reshape(p, d, d).transpose(0, 2, 1).copy(), Om


def var_order(G, M, pmax):
    d = G.shape[1]
    A0, Om0 = var_fit(G, 0)
    s, ld = np.linalg.slogdet(Om0 + 1e-300)
    best = (0, M * ld, (A0, Om0))
    for p in range(1, pmax + 1):
        A, Om = var_fit(G, p)
        s, ld = np.linalg.slogdet(Om + 1e-300)
        if s <= 0 or not np.isfinite(ld):
            break
        crit = M * ld + p * d * d * np.log(M)
        if crit < best[1]:
            best = (p, crit, (A, Om))
    return best[0], best[2]


def var_resid(y, A):
    M = y.shape[0]
    p = A.shape[0]
    if p == 0:
        return y.copy()
    u = y[p:].copy()
    for i in range(p):
        u -= y[p - 1 - i:M - 1 - i] @ A[i].T
    return u


# ------------------------------------------------------------------ main
def estimate(x):
    x = np.asarray(x, dtype=np.float64)
    M, d = x.shape
    y = x - x.mean(axis=0)
    C = (y.T @ y) / M
    C = 0.5 * (C + C.T)
    try:
        Lc = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        sc = float(np.max(np.diag(C))) or 1.0
        Lc = np.linalg.cholesky(C + 1e-10 * sc * np.eye(d))
    Li = np.linalg.inv(Lc)
    y = y @ Li.T
    K = int(max(1, min(M // 4, 2000, M - 1)))
    G = acov(y, K)

    # --- flat-top with MSE optimal bandwidth -------------------------------
    Gd = thresh_acov(G, M)
    pilot = psd_clip(kern_est(G, max(2.0 * pw_lambda(G, M), 1.0)))
    W = sqm(pilot)
    B = mse_bandwidth(W @ Gd @ W.T, M)
    H = kern_est(G, B)

    # --- parametric VAR component ------------------------------------------
    pmax = int(min(15, max(1, M // (5 * d))))
    p, (A, Om) = var_order(G, M, pmax)
    if p > 0:
        u = var_resid(y, A)
        Gu = acov(u, int(min(K, 120)))
        lam_u = pw_lambda(Gu, len(u))
        if lam_u <= 3:
            Hu = kern_est(Gu, max(2.0 * lam_u, 1.0))
            ImA = np.eye(d) - A.sum(axis=0)
            Hv = np.linalg.solve(ImA, np.linalg.solve(ImA, Hu).T).T
            Hv = 0.5 * (Hv + Hv.T)
            if np.all(np.isfinite(Hv)):
                H = 0.5 * H + 0.5 * Hv

    H = Lc @ H @ Lc.T
    H = 0.5 * (H + H.T)
    nrm = float(np.sqrt(np.sum(H * H)))
    if not np.isfinite(nrm) or nrm <= 0.0:
        return np.zeros((d, d))
    H = psd_clip(H / nrm) * nrm
    return 0.5 * (H + H.T)


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    x = np.load(inp, allow_pickle=False)
    H = estimate(x)
    H = np.ascontiguousarray(np.asarray(H, dtype='<f8'))
    np.save(outp, H)


if __name__ == '__main__':
    main()
