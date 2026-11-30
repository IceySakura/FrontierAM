#!/usr/bin/env python3
"""Long-run covariance estimation from one MCMC trajectory.

The estimator combines three ideas:

*  a finite-state detector (exact repeats, or k-means clusters) that fits a
   Markov chain and computes its long-run covariance exactly;
*  a VAR(p) fit with BIC order selection, which is close to exact for linear
   dynamics and is a good Wold approximation for ARMA-like chains;
*  a symmetrized autocovariance estimator whose tail is extrapolated with a
   single exponential, plus Geyer's initial-sequence estimator and a
   lag-window spectral estimator as robust fallbacks.
"""

import sys

import numpy as np

from numpy.linalg import solve, eigvals


# --------------------------------------------------------------------------
# basic utilities

def autocov(X, maxlag, unbiased=False):
    M, d = X.shape
    Xc = X - X.mean(axis=0)
    G = np.empty((maxlag + 1, d, d))
    for k in range(maxlag + 1):
        if unbiased:
            G[k] = Xc[: M - k].T @ Xc[k:] / (M - k)
        else:
            G[k] = Xc[: M - k].T @ Xc[k:] / M
    return G


def symmetrize(H):
    return 0.5 * (H + H.T)


def psd(H, eps=0.0):
    H = symmetrize(np.asarray(H, dtype=float))
    if not np.all(np.isfinite(H)):
        return None
    w, V = np.linalg.eigh(H)
    if w.min() < 0.0:
        H = (V * np.maximum(w, 0.0)) @ V.T
        H = symmetrize(H)
    if eps > 0.0:
        H = H + eps * np.eye(H.shape[0])
    return H


def regularize_cov(C, scale):
    C = symmetrize(C)
    w, V = np.linalg.eigh(C)
    floor = max(1e-10, 1e-8 * scale)
    if w.min() < floor:
        C = (V * np.maximum(w, floor)) @ V.T
        C = symmetrize(C)
    return C


def markov_stationary(P):
    K = P.shape[0]
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    b = np.r_[np.zeros(K), 1.0]
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.maximum(pi, 1e-12)
    return pi / pi.sum()


def markov_long_run(P, f):
    """Long-run covariance of f(S_t) for a finite Markov chain."""
    K = P.shape[0]
    pi = markov_stationary(P)
    mu = pi @ f
    F = f - mu
    # Group inverse of I - P + 1 pi^T, minus 1 pi^T.
    Z = np.eye(K) - P + np.outer(np.ones(K), pi)
    try:
        Zinv = np.linalg.inv(Z)
    except np.linalg.LinAlgError:
        Zinv = np.linalg.pinv(Z)
    Asharp = Zinv - np.outer(np.ones(K), pi)
    # H = sum_{i,j} f_i f_j^T [pi_i A#_{ij} + pi_j (A#_{ji} - delta_ij)]
    W = pi[:, None] * Asharp + pi[None, :] * (Asharp.T - np.eye(K))
    H = F.T @ W @ F
    return symmetrize(H)


# --------------------------------------------------------------------------
# Markov chain estimators

def fit_markov_labels(X, labels, K, alpha=0.5):
    M = len(labels)
    counts = np.zeros((K, K))
    np.add.at(counts, (labels[:-1], labels[1:]), 1.0)
    P = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * K)
    # Guard against empty / degenerate states.
    bad = ~np.isfinite(P).all(axis=1) | (P.sum(axis=1) <= 0)
    if np.any(bad):
        P[bad] = 1.0 / K
    f = np.empty((K, X.shape[1]))
    for k in range(K):
        sel = labels == k
        if np.any(sel):
            f[k] = X[sel].mean(axis=0)
        else:
            f[k] = X.mean(axis=0)
    return P, f


def markov_property_ok(X, labels, K):
    """Compare first- and second-order Markov models on the labels."""
    M = len(labels)
    if M < 50 or K < 2:
        return True
    # first order
    c1 = np.zeros((K, K))
    np.add.at(c1, (labels[:-1], labels[1:]), 1.0)
    P1 = (c1 + 0.25) / (c1.sum(axis=1, keepdims=True) + 0.25 * K)
    ll1 = np.sum(c1 * np.log(P1 + 1e-300))
    # second order, with a small back-off to the first-order model
    c2 = np.zeros((K, K, K))
    np.add.at(c2, (labels[:-2], labels[1:-1], labels[2:]), 1.0)
    P2 = (c2 + 0.1) / (c2.sum(axis=2, keepdims=True) + 0.1 * K)
    ll2 = np.sum(c2 * np.log(P2 + 1e-300))
    k1 = K * (K - 1)
    k2 = K * K * (K - 1)
    bic1 = -2.0 * ll1 + k1 * np.log(M)
    bic2 = -2.0 * ll2 + k2 * np.log(M)
    # A large second-order improvement means the labels are not Markov.
    return bic1 <= bic2 + 10.0


def unique_markov(X, max_states=250):
    Xr = np.round(X, 10)
    U, inv = np.unique(Xr, axis=0, return_inverse=True)
    K = len(U)
    if K < 2 or K > max_states or K > len(X) // 4:
        return None
    if not markov_property_ok(X, inv, K):
        return None
    P, f = fit_markov_labels(X, inv, K, alpha=0.25)
    return markov_long_run(P, f), K


def kmeans(X, K, rng, n_init=3, max_iter=40):
    """Lloyd k-means with k-means++ starts. Returns labels, centers, inertia."""
    M, d = X.shape
    if K >= M:
        labels = np.arange(M)
        return labels, X.copy(), 0.0
    best = None
    X2 = np.sum(X * X, axis=1)
    for _ in range(n_init):
        # k-means++ initialization
        centers = np.empty((K, d))
        centers[0] = X[rng.integers(M)]
        closest = np.sum((X - centers[0]) ** 2, axis=1)
        for k in range(1, K):
            total = closest.sum()
            if total <= 0:
                idx = rng.integers(M)
            else:
                probs = closest / total
                idx = rng.choice(M, p=probs)
            centers[k] = X[idx]
            closest = np.minimum(closest, np.sum((X - centers[k]) ** 2, axis=1))
        labels = np.zeros(M, dtype=np.int64)
        for _ in range(max_iter):
            D = X2[:, None] - 2.0 * (X @ centers.T) + np.sum(centers * centers, axis=1)[None, :]
            np.maximum(D, 0.0, out=D)
            new_labels = np.argmin(D, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(K):
                sel = labels == k
                if np.any(sel):
                    centers[k] = X[sel].mean(axis=0)
                else:
                    centers[k] = X[rng.integers(M)]
        # final assignment / inertia
        D = X2[:, None] - 2.0 * (X @ centers.T) + np.sum(centers * centers, axis=1)[None, :]
        np.maximum(D, 0.0, out=D)
        labels = np.argmin(D, axis=1)
        inertia = float(D[np.arange(M), labels].sum())
        if best is None or inertia < best[2]:
            best = (labels, centers, inertia)
    return best


def assign_labels(X, centers):
    X2 = np.sum(X * X, axis=1)
    D = X2[:, None] - 2.0 * (X @ centers.T) + np.sum(centers * centers, axis=1)[None, :]
    np.maximum(D, 0.0, out=D)
    return np.argmin(D, axis=1)


def cluster_markov(X, rng, max_states=30, min_ratio=0.62, elbow_drop=0.012):
    M, d = X.shape
    if M < 200:
        return None
    # Work on a moderate subsample for the model-order search.
    if M > 4000:
        idx = rng.choice(M, 4000, replace=False)
        Xs = X[idx]
    else:
        Xs = X
    W1 = float(np.sum((Xs - Xs.mean(axis=0)) ** 2))
    if W1 <= 0:
        return None
    # Cheap pre-check: continuous chains have a low between-cluster variance
    # ratio even for a handful of clusters.
    if len(Xs) > 2000:
        pre = Xs[rng.choice(len(Xs), 2000, replace=False)]
    else:
        pre = Xs
    Wp1 = float(np.sum((pre - pre.mean(axis=0)) ** 2))
    pre_labels, _, pre_W = kmeans(pre, 6, rng, n_init=1, max_iter=12)
    if Wp1 > 0 and 1.0 - pre_W / Wp1 < 0.55:
        return None
    maxk = min(max_states, max(2, min(15, len(Xs) // 30)))
    Ws = []
    labs = []
    for K in range(1, maxk + 1):
        if K == 1:
            labels = np.zeros(len(Xs), dtype=np.int64)
            W = W1
        else:
            labels, centers, W = kmeans(Xs, K, rng, n_init=1, max_iter=15)
        Ws.append(W)
        labs.append(labels)
    Ws = np.array(Ws)
    # BIC for a hard-assignment Gaussian mixture with a shared isotropic
    # covariance.  The selected model must improve substantially on a single
    # Gaussian; this rejects arbitrary partitions of continuous chains.
    bics = []
    for K in range(1, maxk + 1):
        W = Ws[K - 1]
        n = np.bincount(labs[K - 1], minlength=K).astype(float)
        sig2 = max(W, 1e-300) / (len(Xs) * d)
        ll = np.sum(n[n > 0] * np.log(n[n > 0] / len(Xs)))
        ll -= 0.5 * len(Xs) * d * (np.log(2.0 * np.pi * sig2) + 1.0)
        npar = K * d + 1 + (K - 1) + K * (K - 1)
        bics.append(-2.0 * ll + npar * np.log(len(Xs)))
    bics = np.array(bics)
    # Select the number of states by BIC.  A true finite-state signal gives a
    # large relative BIC gain; arbitrary partitions of continuous chains do
    # not.
    K = int(np.argmin(bics)) + 1
    if K < 2:
        return None
    if K >= maxk - 1:
        # The BIC is still improving at the largest allowed K: the true state
        # space is probably larger and the clusters are merged.  A biased
        # Markov fit would be worse than the general estimator.
        return None
    ratio = 1.0 - Ws[K - 1] / W1
    if ratio < min_ratio:
        return None
    bic_gain = bics[0] - bics[K - 1]
    if bic_gain < max(3000.0, 0.07 * abs(bics[0])):
        return None
    # Refit with the chosen K.  For large samples the centers are found on a
    # moderate subsample and then all points are assigned once.
    if M > 20000:
        idx = rng.choice(M, 20000, replace=False)
        _, centers, _ = kmeans(X[idx], K, rng, n_init=2, max_iter=40)
        labels = assign_labels(X, centers)
    else:
        labels, centers, inertia = kmeans(X, K, rng, n_init=2, max_iter=40)
    if not markov_property_ok(X, labels, K):
        return None
    P, f = fit_markov_labels(X, labels, K, alpha=0.5)
    return markov_long_run(P, f), K


# --------------------------------------------------------------------------
# general estimators

def var_fit(G, p):
    d = G.shape[1]
    if p == 0:
        C = symmetrize(G[0])
        return C.copy(), C
    T = np.empty((p * d, p * d))
    for i in range(p):
        for j in range(p):
            k = i - j
            T[i * d:(i + 1) * d, j * d:(j + 1) * d] = G[k] if k >= 0 else G[-k].T
    rhs = np.empty((p * d, d))
    for i in range(p):
        rhs[i * d:(i + 1) * d] = G[i + 1]
    try:
        coef = solve(T, rhs)
    except np.linalg.LinAlgError:
        return None, None
    A = [coef[i * d:(i + 1) * d].T for i in range(p)]
    C = G[0].copy()
    for i in range(p):
        C -= A[i] @ G[i + 1].T
    C = symmetrize(C)
    Acomp = np.zeros((p * d, p * d))
    Acomp[:d] = np.hstack(A)
    if p > 1:
        Acomp[d:, :-d] = np.eye((p - 1) * d)
    try:
        if np.max(np.abs(eigvals(Acomp))) >= 0.99999:
            return None, None
    except np.linalg.LinAlgError:
        return None, None
    Gmat = np.eye(d) - sum(A)
    try:
        H = solve(Gmat, C) @ solve(Gmat, np.eye(d)).T
    except np.linalg.LinAlgError:
        return None, None
    return symmetrize(H), C


def var_bic(G, pmax, M):
    d = G.shape[1]
    best = None
    for p in range(pmax + 1):
        H, C = var_fit(G, p)
        if H is None:
            continue
        sign, logdet = np.linalg.slogdet(C)
        if sign <= 0:
            continue
        ll = -0.5 * (M - p) * (d * np.log(2.0 * np.pi) + logdet + d)
        k = p * d * d + d * (d + 1) / 2.0
        bic = -2.0 * ll + k * np.log(M)
        if best is None or bic < best[0]:
            best = (bic, p, H)
    return best


def tail_fit(G, K=10, ngrid=800):
    """Fit G(k) ~ lambda^(k-1) C for k=1..K and extrapolate the tail."""
    if K >= len(G):
        K = len(G) - 1
    if K < 1:
        return symmetrize(G[0])
    lams = np.linspace(0.005, 0.9995, ngrid)
    kk = np.arange(1, K + 1)
    best = None
    for lam in lams:
        w = lam ** (kk - 1)
        den = float(np.sum(w * w))
        C = np.einsum("k,kij->ij", w, G[1:K + 1]) / den
        res = float(np.sum((G[1:K + 1] - w[:, None, None] * C[None]) ** 2))
        if best is None or res < best[0]:
            best = (res, lam, C)
    _, lam, C = best
    C = symmetrize(C)
    H = G[0] + 2.0 * C / (1.0 - lam)
    return symmetrize(H)


def tail_fit_details(G, K=10, ngrid=800):
    """Return (H, lambda, relative residual, truncated sum)."""
    if K >= len(G):
        K = len(G) - 1
    if K < 1:
        return symmetrize(G[0]), 0.0, 0.0, symmetrize(G[0])
    # Only the symmetrized autocovariances enter the long-run covariance.
    Gs = np.empty_like(G)
    Gs[0] = symmetrize(G[0])
    for k in range(1, K + 1):
        Gs[k] = symmetrize(G[k])
    lams = np.linspace(0.005, 0.9995, ngrid)
    kk = np.arange(1, K + 1)
    best = None
    for lam in lams:
        w = lam ** (kk - 1)
        den = float(np.sum(w * w))
        C = np.einsum("k,kij->ij", w, Gs[1:K + 1]) / den
        res = float(np.sum((Gs[1:K + 1] - w[:, None, None] * C[None]) ** 2))
        if best is None or res < best[0]:
            best = (res, lam, C)
    res, lam, C = best
    C = symmetrize(C)
    H = G[0] + 2.0 * C / (1.0 - lam)
    Htr = G[0].copy()
    for k in range(1, K + 1):
        Htr += 2.0 * Gs[k]
    denom = float(np.sum(Gs[1:K + 1] ** 2))
    relres = np.sqrt(res / denom) if denom > 0 else 0.0
    return symmetrize(H), lam, relres, symmetrize(Htr)


def capped_tail(G, K=10, cap=2.5):
    """Exponential tail fit with a guard against runaway extrapolation."""
    H, lam, relres, Htr = tail_fit_details(G, K)
    extra = H - Htr
    ne = float(np.linalg.norm(extra))
    nt = float(np.linalg.norm(Htr))
    if ne > cap * nt and ne > 0:
        extra *= cap * nt / ne
    if lam > 0.985:
        extra *= max(0.0, (0.997 - lam) / 0.012)
    H = Htr + extra
    ratio = 1.0 + ne / nt if nt > 0 else 1.0
    return symmetrize(H), lam, relres, ratio


def spectral_h(G, L, window="parzen"):
    H = G[0].copy()
    for k in range(1, min(L, len(G) - 1) + 1):
        x = k / (L + 1.0)
        if window == "parzen":
            w = 1.0 - 6.0 * x * x + 6.0 * x ** 3 if x <= 0.5 else 2.0 * (1.0 - x) ** 3
        elif window == "bartlett":
            w = 1.0 - x
        else:
            w = 0.5 * (1.0 + np.cos(np.pi * x))
        H += w * (G[k] + G[k].T)
    return symmetrize(H)


def initseq_h(G):
    """Geyer initial positive sequence estimator."""
    d = G.shape[1]
    maxpair = (len(G) - 1) // 2
    H = G[0].copy()
    for m in range(maxpair):
        P = symmetrize(G[2 * m] + G[2 * m + 1])
        try:
            np.linalg.cholesky(P + 1e-10 * np.eye(d))
        except np.linalg.LinAlgError:
            break
        H += 2.0 * P
    return symmetrize(H)


# --------------------------------------------------------------------------
# main estimator

def estimate(X, seed=1):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("input must be a 2-D array")
    M, d = X.shape
    if M < 5 or d < 1:
        return np.eye(d)
    Xc = X - X.mean(axis=0)
    scale = float(np.trace(Xc.T @ Xc) / M)
    if not np.isfinite(scale) or scale <= 0:
        return np.eye(d)

    rng = np.random.default_rng(seed)

    # Quantities shared by the finite-state and general paths.
    pmax = int(min(12, max(2, M // (20 * d))))
    maxlag = max(pmax + 1, 20, min(200, M - 1))
    maxlag = min(maxlag, M - 1)
    G = autocov(X, maxlag)

    K_tail = min(10, maxlag)
    H_tail, lam, relres, tail_ratio = capped_tail(G, K=K_tail)
    H_tail = psd(H_tail)
    if H_tail is None:
        H_tail = psd(G[0])

    L_spec = int(min(200.0, max(20.0, 6.0 / (1.0 - min(lam, 0.995)))))
    L_spec = max(1, min(L_spec, maxlag))
    H_spec = psd(spectral_h(G, L_spec, window="tukey"))
    if H_spec is None:
        H_spec = psd(G[0])

    # 1. Exact finite support.
    res = unique_markov(X)
    if res is not None:
        Hm, K = res
        w = min(1.0, max(0.0, (M / K - 200.0) / 300.0))
        return psd(w * Hm + (1.0 - w) * H_spec)

    # 2. Clustered finite support (noisy finite-state chain).
    res = cluster_markov(X, rng)
    if res is not None:
        Hm, K = res
        w = min(1.0, max(0.0, (M / K - 200.0) / 300.0))
        return psd(w * Hm + (1.0 - w) * H_spec)

    # 3. General continuous-chain estimators.
    b = var_bic(G, pmax, M)
    if b is None:
        H_var = symmetrize(G[0])
        p_sel = 0
    else:
        _, p_sel, H_var = b
    H_var = psd(H_var)
    if H_var is None:
        H_var = psd(G[0])

    # Whitened disagreement between the model-based and nonparametric
    # estimates.  A large value means the finite-order model is unreliable
    # (typically a near-unit-root process).
    try:
        Hs_reg = H_spec + 1e-9 * np.eye(d)
        Lc = np.linalg.cholesky(Hs_reg)
        Wd = np.linalg.solve(Lc, H_var - H_spec)
        Wd = np.linalg.solve(Lc, Wd.T).T
        wd = float(np.linalg.norm(Wd))
    except np.linalg.LinAlgError:
        wd = 0.0

    if p_sel == 0:
        # iid or very short memory: the sample covariance is essentially the
        # efficient estimator here.
        H = symmetrize(G[0])
    elif relres < 0.06 and tail_ratio < 3.0 and lam < 0.97:
        # The symmetrized autocovariance is well described by a single
        # exponential.
        H = H_tail
    elif lam < 0.2:
        # Almost no tail extrapolation: the truncated sum is already right.
        H = H_tail
    else:
        # Continuous blend: when the model-based and lag-window estimates
        # disagree, trust the more stable nonparametric one.
        w = min(1.0, max(0.0, (wd - 0.3) / 1.7))
        H = (1.0 - w) * H_var + w * H_spec
    H = psd(H)
    if H is None:
        H = psd(G[0])
    if H is None:
        H = np.eye(d)
    return H


def main():
    if len(sys.argv) != 3:
        print("usage: estimator.py INPUT OUTPUT", file=sys.stderr)
        return 2
    try:
        X = np.load(sys.argv[1], allow_pickle=False)
        H = estimate(X)
        H = np.ascontiguousarray(H, dtype="<f8")
        np.save(sys.argv[2], H, allow_pickle=False)
        return 0
    except Exception:
        # Last-resort fallback: never fail to produce a valid matrix.
        try:
            X = np.load(sys.argv[1], allow_pickle=False)
            d = X.shape[1]
            H = np.cov(X.T, bias=True) if X.shape[0] > 1 else np.eye(d)
            H = np.ascontiguousarray(psd(H), dtype="<f8")
            np.save(sys.argv[2], H, allow_pickle=False)
            return 0
        except Exception:
            return 1


if __name__ == "__main__":
    sys.exit(main())
