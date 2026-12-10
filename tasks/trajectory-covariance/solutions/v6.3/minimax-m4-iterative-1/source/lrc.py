#!/usr/bin/env python3
"""Long-run covariance estimation from a single MCMC trajectory.

Pipeline (every step is affine equivariant, so the result is invariant under
the fixed invertible linear transform and shift that may have been applied to
the input coordinates):

  1. centre the trajectory and whiten it with the symmetric square root of the
     lag-0 sample covariance; everything else happens in these coordinates;
  2. sample autocovariances up to a maximum lag by FFT (biased estimator, so
     the autocovariance sequence is positive definite);
  3. a multivariate Yule-Walker (Levinson-Whittle) recursion gives the fitted
     VAR(p) model for every order p = 0..pmax together with the implied
     long-run covariance  S_p = (I - sum A_i)^{-1} Omega_p (I - sum A_i)^{-T}
     and a calibrated estimate V_p of its squared whitened error
         V_p = (1/M) [ d(d+1) + 2(d+1) tr(U_p S_p) ],
     U_p = sum of all blocks of the inverse of the p x p block autocovariance
     matrix (computed by a recursion inside the Levinson-Whittle loop);
  4. the order minimises the estimated mean squared whitened error
         C(p) = V_p + max(0, ||S_p^{-1/2}(S_{p'} - S_p)S_p^{-1/2}||_F^2
                              - (V_{p'} - V_p)),   p' = p + b0,
     i.e. the variance plus the part of the difference to a longer model that
     cannot be explained by sampling noise;
  5. a Bartlett lag-window estimator with the Andrews (1991) plug-in bandwidth
     (VAR(1) pilot) is mixed in with a small weight as a model-free safeguard;
  6. the estimate is shrunk towards zero by the factor d / (d + C(p)) that is
     optimal for the whitened Frobenius loss (floored at 0.8), mapped back to
     the input coordinates, symmetrised and projected onto the PSD cone.

Usage:  python3 lrc.py INPUT.npy OUTPUT.npy
"""
import sys
import numpy as np


# ----------------------------------------------------------------- utilities
def autocov(x, L):
    """Biased sample autocovariances R(k) = (1/M) sum_t xc_{t+k} xc_t^T, k=0..L."""
    M, d = x.shape
    L = int(min(L, M - 1))
    xc = x - x.mean(0)
    n = 1 << int(np.ceil(np.log2(M + L + 1)))
    F = np.fft.rfft(xc, n=n, axis=0)
    R = np.empty((L + 1, d, d))
    neg = (n - np.arange(L + 1)) % n
    for i in range(d):
        for j in range(i, d):
            c = np.fft.irfft(np.conj(F[:, i]) * F[:, j], n=n)
            # c[k] = sum_t x_t[i] x_{t+k}[j]  =>  R(k)_ij = c[-k],  R(k)_ji = c[k]
            R[:, i, j] = c[neg]
            if i != j:
                R[:, j, i] = c[:L + 1]
    R /= M
    R[0] = (R[0] + R[0].T) / 2
    return R


def yw_path(R, pmax, M):
    """Multivariate Levinson-Whittle recursion: VAR(p) fits for p = 0..pmax.

    Returns S[p] (implied long-run covariance), V[p] (estimated squared
    whitened error) and the largest order for which the recursion stayed well
    defined."""
    d = R.shape[1]
    pmax = int(min(pmax, R.shape[0] - 1))
    Phi = np.zeros((pmax, d, d))
    Om = R[0].copy()
    S_path = np.empty((pmax + 1, d, d))
    V_path = np.empty(pmax + 1)
    ld = np.empty(pmax + 1)
    S_path[0] = Om
    V_path[0] = d * (d + 1) / M
    ld[0] = np.linalg.slogdet(Om)[1]
    I = np.eye(d)
    U = np.zeros((d, d))
    n_ok = pmax
    for m in range(1, pmax + 1):
        if m == 1:
            Delta = R[1].copy()
        else:
            Delta = R[m] - np.einsum('lik,lkj->ij', Phi[:m - 1], R[m - 1:0:-1])
        try:
            K = np.linalg.solve(Om, Delta.T).T
        except np.linalg.LinAlgError:
            n_ok = m - 1
            break
        if not np.isfinite(K).all():
            n_ok = m - 1
            break
        Om_new = Om - K @ Delta.T
        Om_new = (Om_new + Om_new.T) / 2
        if not np.isfinite(Om_new).all() or np.linalg.eigvalsh(Om_new)[0] <= 1e-12 * np.trace(Om) / d:
            n_ok = m - 1
            break
        # U^{(m)} = U^{(m-1)} + (I - A_{m-1}(1)^T) Omega_{m-1}^{-1} (I - A_{m-1}(1)^T)^T
        Wm = I - Phi[:m - 1].sum(0).T
        U = U + Wm @ np.linalg.solve(Om, Wm.T)
        if m > 1:
            Phi[:m - 1] -= K @ Phi[m - 2::-1].transpose(0, 2, 1)
        Phi[m - 1] = K
        Om = Om_new
        try:
            G = np.linalg.inv(I - Phi[:m].sum(0))
        except np.linalg.LinAlgError:
            n_ok = m - 1
            break
        S_path[m] = G @ Om @ G.T
        ld[m] = np.linalg.slogdet(Om)[1]
        V_path[m] = (d * (d + 1) + 2 * (d + 1) * float(np.trace(U @ S_path[m]))) / M
    return S_path[:n_ok + 1], V_path[:n_ok + 1], ld[:n_ok + 1], n_ok


def bartlett(R, b):
    """Bartlett lag-window estimator from autocovariances R."""
    b = int(max(0, min(b, R.shape[0] - 1)))
    H = R[0].copy()
    if b >= 2:
        k = np.arange(1, b + 1)
        H = H + np.einsum('k,kij->ij', 1.0 - k / b, R[1:b + 1] + R[1:b + 1].transpose(0, 2, 1))
    return H


def andrews_bw(R, M, bmax):
    """Andrews (1991) plug-in bandwidth, VAR(1) pilot in R(0)-whitened coordinates."""
    d = R.shape[1]
    try:
        L0 = np.linalg.cholesky(R[0] + 1e-12 * np.eye(d))
        W = np.linalg.inv(L0)
        R1w = W @ R[1] @ W.T
        rho = np.clip(np.linalg.eigvalsh((R1w + R1w.T) / 2), -0.97, 0.97)
        alpha = float(np.sum(2 * np.abs(rho) / (1 - rho) ** 2))
        b = 1.1447 * (alpha * M) ** (1.0 / 3.0)
    except np.linalg.LinAlgError:
        b = M ** (1.0 / 3.0)
    if not np.isfinite(b):
        b = M ** (1.0 / 3.0)
    return int(np.clip(round(b), 2, max(2, bmax)))


def psd(H):
    H = (H + H.T) / 2
    if not np.isfinite(H).all():
        raise ValueError('non-finite estimate')
    w, V = np.linalg.eigh(H)
    if w[0] < 0:
        H = (V * np.maximum(w, 0.0)) @ V.T
    return (H + H.T) / 2


# ------------------------------------------------------------------ estimator
def estimate(x, b0=15, cthr=1.3, w_kern=0.0, cfloor=0.8, guard=8.0, delta=3, gam=2.0, anti=0.85):
    x = np.asarray(x, dtype=np.float64)
    M, d = x.shape
    xc = x - x.mean(0)
    R0 = (xc.T @ xc) / M
    w, V = np.linalg.eigh(R0)
    w = np.maximum(w, 1e-12 * max(w.max(), 1e-300))
    Wh = V @ np.diag(w ** -0.5) @ V.T
    Wi = V @ np.diag(w ** 0.5) @ V.T
    z = xc @ Wh

    pmax = int(min(M // (10 * d), 200))
    L = int(max(pmax + 2, min(M // 4, 4000), 2))
    R = autocov(z, L)

    S, Vp, ld, n = yw_path(R, pmax, M)
    C = Vp.copy()
    for p in range(0, n + 1):
        pp = min(p + b0, n)
        if pp == p:
            continue
        Sp = S[p]
        ew, Ev = np.linalg.eigh(Sp)
        ew = np.maximum(ew, 1e-10 * max(ew.max(), 1e-300))
        Wp = Ev @ np.diag(ew ** -0.5) @ Ev.T
        D = Wp @ (S[pp] - Sp) @ Wp
        # when S_p is small relative to the lag-0 covariance (antithetic or
        # oscillatory chains) the S_p-whitened noise of D is heavy tailed, so the
        # threshold is raised in proportion to the deficit
        ce = cthr * (1.0 + gam * max(0.0, 1.0 - float(np.trace(Sp)) / d))
        C[p] = Vp[p] + max(0.0, float(np.sum(D * D)) - ce * (Vp[pp] - Vp[p]))
    bw = andrews_bw(R, M, int(min(M // 4, 4000, M - 1)))
    Hk = bartlett(R, bw)
    if guard > 0:
        # safety net: never trust a fit whose implied long-run covariance is far
        # larger than the model-free kernel estimate (numerically degenerate fit)
        nk = max(float(np.linalg.norm(Hk)),
                 float(np.linalg.norm(S[min(1, n)])), float(np.linalg.norm(S[min(2, n)])))
        for q in range(0, n + 1):
            if not np.isfinite(C[q]) or float(np.linalg.norm(S[q])) > guard * nk:
                C[q] = np.inf
    # the order may not exceed the BIC order (capped by the effective sample size) by
    # more than delta: this limits the damage when the S-whitened bias test is fooled
    if delta is not None:
        tau = max(1.0, float(np.trace(Hk)) / d)
        pcap = int(max(1, M / (tau * d * d)))
        kk = np.arange(n + 1)
        bic = ld + np.log(M) * kk * d * d / M
        lim = min(n, pcap)
        pbic = int(np.argmin(np.where(np.isfinite(C[:lim + 1]), bic[:lim + 1], np.inf)))
        # for antithetic chains (long-run covariance below the lag-0 covariance)
        # the BIC order is used as is: every extra lag is very expensive there
        dl = 0 if float(np.trace(S[min(1, n)])) / d < anti else delta
        lim2 = min(n, pbic + dl)
        C = np.where(np.isfinite(C[:lim2 + 1]), C[:lim2 + 1], np.inf)
    p = int(np.argmin(C))
    if not np.isfinite(C[p]):          # every candidate was rejected by the guard
        p, C[p] = 0, Vp[0]
    H = S[p]

    if w_kern > 0:
        H = (1.0 - w_kern) * H + w_kern * Hk

    # shrinkage factor from the calibrated variance part only (the bias term of C is
    # a thresholded noisy quantity and would over-shrink when the chain is nearly white)
    c = d / (d + Vp[p])
    if cfloor > 0:
        c = max(c, cfloor)
    H = c * H
    return psd(Wi @ H @ Wi.T)


def main():
    if len(sys.argv) != 3:
        sys.stderr.write('usage: lrc.py INPUT.npy OUTPUT.npy\n')
        sys.exit(2)
    x = np.load(sys.argv[1], allow_pickle=False)
    if x.ndim != 2:
        sys.stderr.write('input must be a 2-D array\n')
        sys.exit(2)
    try:
        H = estimate(x)
    except Exception as exc:                                    # never fail hard
        sys.stderr.write('fallback after error: %r\n' % (exc,))
        M, d = x.shape
        try:
            xc = x - x.mean(0)
            b = max(2, int(round(M ** 0.5)))
            nb = max(1, M // b)
            bm = xc[:nb * b].reshape(nb, b, d).mean(1)
            H = psd(b * (bm.T @ bm) / nb)
        except Exception:
            H = np.zeros((d, d))
    H = np.ascontiguousarray(H, dtype='<f8')
    np.save(sys.argv[2], H)


if __name__ == '__main__':
    main()
