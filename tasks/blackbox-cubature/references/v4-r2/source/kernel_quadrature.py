"""Family 5: Kernel quadrature / Bayesian cubature with exact closed-form mean embeddings.

Literature:
- Larkin (1972); O'Hagan (1991), J. Stat. Plan. Inference 29, 245-260 (Bayes-Hermite quadrature)
- Wahba (1990), Spline Models for Observational Data; Hickernell (1998), Math. Comp. 67 (Sobolev RKHS)
- Harville (1974), Biometrika 61; Santner, Williams & Notz (2003); Rasmussen & Williams (2006) (REML / MLE)
- Dubrule (1983), Math. Geol. 15; Rippa (1999), Adv. Comput. Math. 11 (exact closed-form LOO-CV)
- Durrande, Ginsbourger & Roustant (2013), SIAM/ASA J. UQ 1(1), 40-66 (centered ANOVA kernels)
- Ginsbourger et al. (2016), MCQMC 2014 (Newton identities for high-order ANOVA kernels)
- Briol, Oates, Girolami, Osborne & Sejdinovic (2019), Statistical Science 34(1), 1-22
- Jagadeeswaran & Hickernell (2019), Stat. Comput. 29, 1215-1229 (fast FFT Bayesian cubature)
"""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import erf

from baselines import legendre_design, qmc_points


# ---------------------------------------------------------------------------
# Exact 1D kernels, analytical mean embeddings, and log-lengthscale derivatives
# ---------------------------------------------------------------------------

def _k1_eval(kind: str, a: np.ndarray, b: np.ndarray, ell: float, need_grad: bool = True):
    """Return (K1, mu1_a, c1, dK1_dlogell, dmu1_dlogell, dc1_dlogell) for 1D kernel on [0, 1]."""
    diff = a[:, None] - b[None, :]
    r = np.abs(diff)
    if kind == 'se':
        inv_l2 = 1.0 / (ell * ell)
        q = (diff * diff) * inv_l2
        K = np.exp(-0.5 * q)
        sq2 = math.sqrt(2.0)
        sq_pi_2 = math.sqrt(math.pi / 2.0)
        u1 = (1.0 - a) / (sq2 * ell)
        u0 = a / (sq2 * ell)
        mu = ell * sq_pi_2 * (erf(u1) + erf(u0))
        v = 1.0 / (sq2 * ell)
        ev = math.exp(-v * v)
        c1 = max(ell * math.sqrt(2.0 * math.pi) * erf(v) + 2.0 * ell * ell * (ev - 1.0), 1e-15)
        if not need_grad:
            return K, mu, c1, None, None, 0.0
        dK = K * q
        dmu = mu - (1.0 - a) * np.exp(-u1 * u1) - a * np.exp(-u0 * u0)
        dc1 = ell * math.sqrt(2.0 * math.pi) * erf(v) + 4.0 * ell * ell * (ev - 1.0)
        return K, mu, c1, dK, dmu, dc1

    if kind == 'm12':
        u = r / ell
        K = np.exp(-u)
        e0 = np.exp(-a / ell)
        e1 = np.exp(-(1.0 - a) / ell)
        mu = ell * (2.0 - e0 - e1)
        e_full = math.exp(-1.0 / ell)
        c1 = max(2.0 * ell - 2.0 * ell * ell * (1.0 - e_full), 1e-15)
        if not need_grad:
            return K, mu, c1, None, None, 0.0
        dK = K * u
        dmu = mu - a * e0 - (1.0 - a) * e1
        dc1 = 2.0 * ell - 4.0 * ell * ell * (1.0 - e_full) + 2.0 * ell * e_full
        return K, mu, c1, dK, dmu, dc1

    if kind == 'm32':
        kap = math.sqrt(3.0) / ell
        u = kap * r
        eu = np.exp(-u)
        K = (1.0 + u) * eu
        ua = kap * a
        ub = kap * (1.0 - a)
        ea, eb = np.exp(-ua), np.exp(-ub)
        mu = (4.0 - (2.0 + ua) * ea - (2.0 + ub) * eb) / kap
        ek = math.exp(-kap)
        c1 = max((2.0 / kap) * (2.0 - 3.0 / kap + (3.0 / kap + 1.0) * ek), 1e-15)
        if not need_grad:
            return K, mu, c1, None, None, 0.0
        dK = (u * u) * eu
        dmu = mu - (ua * (1.0 + ua) * ea + ub * (1.0 + ub) * eb) / kap
        dc1 = 4.0 / kap - 12.0 / (kap * kap) + (12.0 / (kap * kap) + 8.0 / kap + 2.0) * ek
        return K, mu, c1, dK, dmu, dc1

    if kind == 'm52':
        kap = math.sqrt(5.0) / ell
        u = kap * r
        eu = np.exp(-u)
        K = (1.0 + u + (u * u) / 3.0) * eu
        ua = kap * a
        ub = kap * (1.0 - a)
        ea, eb = np.exp(-ua), np.exp(-ub)
        mu = (16.0 - (8.0 + 5.0 * ua + ua * ua) * ea - (8.0 + 5.0 * ub + ub * ub) * eb) / (3.0 * kap)
        ek = math.exp(-kap)
        c1 = max(16.0 / (3.0 * kap) - (2.0 / (3.0 * kap * kap)) * (15.0 - (15.0 + 7.0 * kap + kap * kap) * ek), 1e-15)
        if not need_grad:
            return K, mu, c1, None, None, 0.0
        dK = (u * u * (1.0 + u) / 3.0) * eu
        dmu = mu - (ua * (3.0 + 3.0 * ua + ua * ua) * ea + ub * (3.0 + 3.0 * ub + ub * ub) * eb) / (3.0 * kap)
        dc1 = (16.0 / (3.0 * kap) - 20.0 / (kap * kap)
               + (20.0 / (kap * kap) + 44.0 / (3.0 * kap) + 14.0 / 3.0 + 2.0 * kap / 3.0) * ek)
        return K, mu, c1, dK, dmu, dc1

    raise ValueError(kind)


def _sobolev_1d(r_ord: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Wahba (1990) / Hickernell (1998) unanchored zero-mean Sobolev W_2^r 1D kernel."""
    u = np.abs(a[:, None] - b[None, :])
    b1a, b1b = a - 0.5, b - 0.5
    if r_ord == 1:
        b2u = u * u - u + (1.0 / 6.0)
        return np.outer(b1a, b1b) + 0.5 * b2u
    b2a = a * a - a + (1.0 / 6.0)
    b2b = b * b - b + (1.0 / 6.0)
    if r_ord == 2:
        u2 = u * u
        b4u = u2 * u2 - 2.0 * u2 * u + u2 - (1.0 / 30.0)
        return np.outer(b1a, b1b) + 0.25 * np.outer(b2a, b2b) - b4u / 24.0
    if r_ord == 3:
        b3a = a * a * a - 1.5 * a * a + 0.5 * a
        b3b = b * b * b - 1.5 * b * b + 0.5 * b
        u2 = u * u
        b6u = u2 * u2 * u2 - 3.0 * u2 * u2 * u + 2.5 * u2 * u2 - 0.5 * u2 + (1.0 / 42.0)
        return (np.outer(b1a, b1b) + 0.25 * np.outer(b2a, b2b)
                + np.outer(b3a, b3b) / 36.0 + b6u / 720.0)
    raise ValueError(r_ord)


# ---------------------------------------------------------------------------
# Fast REML + Universal Kriging core
# ---------------------------------------------------------------------------

def _trend_matrix(X: np.ndarray, deg: int) -> np.ndarray:
    if deg == 0:
        return np.ones((len(X), 1), dtype=float)
    return legendre_design(X, deg)


def _reml_eval(C: np.ndarray, Phi: np.ndarray, y: np.ndarray, need_P: bool = True):
    """Evaluate REML negative log-likelihood, GLS params, and REML precision P."""
    n, m = Phi.shape
    try:
        L = cho_factor(C, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    W = cho_solve(L, Phi, check_finite=False)
    A = Phi.T @ W
    try:
        LA = cho_factor(A, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    beta = cho_solve(LA, W.T @ y, check_finite=False)
    res = y - Phi @ beta
    alpha = cho_solve(L, res, check_finite=False)
    dof = max(n - m, 1)
    sigma2 = max(float(res @ alpha) / dof, 1e-30)
    nll = (0.5 * dof * math.log(sigma2)
           + float(np.sum(np.log(np.diag(L[0]))))
           + float(np.sum(np.log(np.diag(LA[0])))))
    if not need_P:
        return nll, beta, alpha, sigma2, L, LA, W
    C_inv = cho_solve(L, np.eye(n), check_finite=False)
    P = C_inv - W @ cho_solve(LA, W.T, check_finite=False)
    return nll, beta, alpha, sigma2, P


def _uk_solve_full(K: np.ndarray, lam: float, Phi: np.ndarray, y: np.ndarray, mu_k: np.ndarray):
    """Final O(N^3) Cholesky solve for Universal Kriging Bayesian cubature."""
    n = len(y)
    C = K.copy()
    idx = np.arange(n)
    C[idx, idx] += max(lam, 1e-13)
    jitter = 1e-13
    L = None
    for _ in range(6):
        try:
            L = cho_factor(C, lower=True, check_finite=False)
            break
        except np.linalg.LinAlgError:
            jitter *= 10.0
            C[idx, idx] += jitter
    if L is None:
        return float(np.mean(y)), float('inf'), float('inf')
    W = cho_solve(L, Phi, check_finite=False)
    A = Phi.T @ W
    try:
        LA = cho_factor(A, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        A[np.arange(A.shape[0]), np.arange(A.shape[0])] += 1e-10
        LA = cho_factor(A, lower=True, check_finite=False)
    beta = cho_solve(LA, W.T @ y, check_finite=False)
    res = y - Phi @ beta
    alpha = cho_solve(L, res, check_finite=False)
    est = float(beta[0] + float(mu_k @ alpha))
    return est, beta, alpha


def _uk_loo_mse(K: np.ndarray, lam: float, Phi: np.ndarray, y: np.ndarray) -> float:
    """Exact Dubrule (1983) Universal Kriging LOO-CV MSE on a given sample."""
    n = len(y)
    C = K.copy()
    C[np.arange(n), np.arange(n)] += max(lam, 1e-13)
    out = _reml_eval(C, Phi, y, need_P=True)
    if out is None:
        return float('inf')
    _, _, alpha, _, P = out
    diag_p = np.maximum(np.diag(P), 1e-30)
    return float(np.mean((alpha / diag_p) ** 2))


# ---------------------------------------------------------------------------
# 1. ARD Product Kernels (SE, M52, M32, M12)
# ---------------------------------------------------------------------------

def _fit_ard_product(X_sub: np.ndarray, y_sub: np.ndarray, kind: str, deg: int):
    n, d = X_sub.shape
    Phi = _trend_matrix(X_sub, deg)
    Rs = [np.abs(X_sub[:, j:j + 1] - X_sub[None, :, j]) for j in range(d)]

    def _k1_fast(j, ell):
        r = Rs[j]
        if kind == 'se':
            q = (r * r) / (ell * ell)
            K = np.exp(-0.5 * q)
            return K, K * q
        if kind == 'm12':
            u = r / ell
            K = np.exp(-u)
            return K, K * u
        if kind == 'm32':
            u = (math.sqrt(3.0) / ell) * r
            eu = np.exp(-u)
            return (1.0 + u) * eu, (u * u) * eu
        u = (math.sqrt(5.0) / ell) * r
        eu = np.exp(-u)
        return (1.0 + u + (u * u) / 3.0) * eu, (u * u * (1.0 + u) / 3.0) * eu

    def obj(params):
        ells = np.exp(params[:d])
        lam = math.exp(params[d])
        K1s, dK1s = [], []
        K = np.ones((n, n), dtype=float)
        for j in range(d):
            kj, dkj = _k1_fast(j, float(ells[j]))
            K1s.append(kj)
            dK1s.append(dkj)
            K *= kj
        C = K.copy()
        C[np.arange(n), np.arange(n)] += lam
        res = _reml_eval(C, Phi, y_sub, need_P=True)
        if res is None:
            return 1e12, np.zeros_like(params)
        nll, _, alpha, sigma2, P = res
        grad = np.zeros_like(params)
        Qmat = P - np.outer(alpha, alpha) / sigma2
        for j in range(d):
            dK = K * (dK1s[j] / np.maximum(K1s[j], 1e-300))
            grad[j] = 0.5 * float(np.sum(Qmat * dK))
        grad[d] = 0.5 * lam * float(np.trace(Qmat))
        return nll, grad

    bounds = [(-3.5, 4.5)] * d + [(-24.0, 2.0)]
    # Pick best initial point among 3 isotropic starts in 3 cheap evals, then 1 L-BFGS-B run
    best_p0, best_v0 = None, float('inf')
    for ell_i, lam_i in [(0.5, -14.0), (0.2, -8.0), (1.0, -4.0)]:
        p_try = np.array([math.log(ell_i)] * d + [lam_i], dtype=float)
        v_try, _ = obj(p_try)
        if v_try < best_v0:
            best_v0, best_p0 = v_try, p_try
    opt = minimize(obj, best_p0, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 28})
    return opt.x.copy(), float(opt.fun)


def _assemble_ard_product(X: np.ndarray, kind: str, params: np.ndarray):
    n, d = X.shape
    ells = np.exp(params[:d])
    lam = math.exp(params[d])
    K = np.ones((n, n), dtype=float)
    mu = np.ones(n, dtype=float)
    for j in range(d):
        kj, muj, _, _, _, _ = _k1_eval(kind, X[:, j], X[:, j], float(ells[j]), need_grad=False)
        K *= kj
        mu *= muj
    return K, mu, lam


def bq_ard_product(f, d: int, budget: int, seed: int, kind: str = 'se', deg: int = 2) -> float:
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_sub = min(256, len(y))
    params, _ = _fit_ard_product(X[:n_sub], y[:n_sub], kind, deg)
    K, mu, lam = _assemble_ard_product(X, kind, params)
    Phi = _trend_matrix(X, deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


# ---------------------------------------------------------------------------
# 2. Wahba / Hickernell Weighted Mixed Sobolev Spline Kernels (W_2^r)
# ---------------------------------------------------------------------------

def _fit_sobolev(X_sub: np.ndarray, y_sub: np.ndarray, r_ord: int):
    n, d = X_sub.shape
    Phi = np.ones((n, 1), dtype=float)
    K1s = [_sobolev_1d(r_ord, X_sub[:, j], X_sub[:, j]) for j in range(d)]

    def obj(params):
        gammas = np.exp(params[:d])
        lam = math.exp(params[d])
        K = np.ones((n, n), dtype=float)
        factors = []
        for j in range(d):
            fj = 1.0 + gammas[j] * K1s[j]
            factors.append(fj)
            K *= fj
        C = K - 1.0
        C[np.arange(n), np.arange(n)] += lam
        res = _reml_eval(C, Phi, y_sub, need_P=True)
        if res is None:
            return 1e12, np.zeros_like(params)
        nll, _, alpha, sigma2, P = res
        Qmat = P - np.outer(alpha, alpha) / sigma2
        grad = np.zeros_like(params)
        for j in range(d):
            dK = K * ((gammas[j] * K1s[j]) / np.maximum(factors[j], 1e-15))
            grad[j] = 0.5 * float(np.sum(Qmat * dK))
        grad[d] = 0.5 * lam * float(np.trace(Qmat))
        return nll, grad

    bounds = [(-10.0, 6.0)] * d + [(-24.0, 2.0)]
    best_p0, best_v0 = None, float('inf')
    for g_i, lam_i in [(0.0, -14.0), (-2.0, -6.0), (2.0, -10.0)]:
        p_try = np.array([g_i] * d + [lam_i], dtype=float)
        v_try, _ = obj(p_try)
        if v_try < best_v0:
            best_v0, best_p0 = v_try, p_try
    opt = minimize(obj, best_p0, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 28})
    return opt.x.copy(), float(opt.fun)


def _assemble_sobolev(X: np.ndarray, r_ord: int, params: np.ndarray):
    n, d = X.shape
    gammas = np.exp(params[:d])
    lam = math.exp(params[d])
    K = np.ones((n, n), dtype=float)
    for j in range(d):
        K *= (1.0 + gammas[j] * _sobolev_1d(r_ord, X[:, j], X[:, j]))
    K -= 1.0
    mu = np.zeros(n, dtype=float)  # zero-mean embedding identically!
    return K, mu, lam


def bq_sobolev(f, d: int, budget: int, seed: int, r_ord='auto') -> float:
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_sub = min(256, len(y))
    if r_ord == 'auto':
        best_r, best_p, best_val = 2, None, float('inf')
        for r in (1, 2, 3):
            p, val = _fit_sobolev(X[:n_sub], y[:n_sub], r)
            if val < best_val:
                best_val, best_r, best_p = val, r, p
        r_use, params = best_r, best_p
    else:
        r_use = int(r_ord)
        params, _ = _fit_sobolev(X[:n_sub], y[:n_sub], r_use)
    K, mu, lam = _assemble_sobolev(X, r_use, params)
    Phi = np.ones((len(y), 1), dtype=float)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


# ---------------------------------------------------------------------------
# 3. Centered ANOVA Composite Kernel (1D + 2D + 3D + Full Product, Durrande et al. 2013)
# ---------------------------------------------------------------------------

def _fit_anova(X_sub: np.ndarray, y_sub: np.ndarray, kind: str, deg: int):
    n, d = X_sub.shape
    Phi = _trend_matrix(X_sub, deg)
    has3 = d >= 3
    idx_w2 = 2 * d
    idx_w3 = 2 * d + 1 if has3 else -1
    idx_wp = 2 * d + (2 if has3 else 1)
    idx_lam = idx_wp + 1

    def obj(params):
        ells = np.exp(params[:d])
        gammas = np.exp(params[d:2 * d])
        w2 = math.exp(params[idx_w2])
        w3 = math.exp(params[idx_w3]) if has3 else 0.0
        wp = math.exp(params[idx_wp])
        lam = math.exp(params[idx_lam])

        K1s, dK1s, Bs, dBs_ell = [], [], [], []
        Kprod = np.ones((n, n), dtype=float)
        S1 = np.zeros((n, n), dtype=float)
        S2 = np.zeros((n, n), dtype=float)
        S3 = np.zeros((n, n), dtype=float) if has3 else None

        for j in range(d):
            kj, muj, c1j, dkj, dmuj, dc1j = _k1_eval(kind, X_sub[:, j], X_sub[:, j], float(ells[j]))
            K1s.append(kj)
            dK1s.append(dkj)
            Kprod *= kj
            outer_mu = np.outer(muj, muj)
            bark = kj - outer_mu / c1j
            dbark = dkj - (np.outer(dmuj, muj) + np.outer(muj, dmuj)) / c1j + outer_mu * (dc1j / (c1j * c1j))
            bj = gammas[j] * bark
            Bs.append(bj)
            dBs_ell.append(gammas[j] * dbark)
            S1 += bj
            bj2 = bj * bj
            S2 += bj2
            if has3:
                S3 += bj2 * bj

        K2 = 0.5 * (S1 * S1 - S2)
        K = S1 + w2 * K2 + wp * Kprod
        if has3:
            K3 = (S1 * K2 - S2 * S1 + S3) / 3.0
            K = K + w3 * K3
        else:
            K3 = None

        C = K.copy()
        C[np.arange(n), np.arange(n)] += lam
        res = _reml_eval(C, Phi, y_sub, need_P=True)
        if res is None:
            return 1e12, np.zeros_like(params)
        nll, _, alpha, sigma2, P = res
        Qmat = P - np.outer(alpha, alpha) / sigma2
        grad = np.zeros_like(params)

        for j in range(d):
            bj = Bs[j]
            s1_minus = S1 - bj
            dK_dB = 1.0 + w2 * s1_minus
            if has3:
                dK_dB = dK_dB + w3 * (K2 - bj * s1_minus)
            grad[d + j] = 0.5 * float(np.sum(Qmat * (dK_dB * bj)))
            dKp_j = Kprod * (dK1s[j] / np.maximum(K1s[j], 1e-300))
            grad[j] = 0.5 * float(np.sum(Qmat * (dK_dB * dBs_ell[j] + wp * dKp_j)))

        grad[idx_w2] = 0.5 * float(np.sum(Qmat * (w2 * K2)))
        if has3:
            grad[idx_w3] = 0.5 * float(np.sum(Qmat * (w3 * K3)))
        grad[idx_wp] = 0.5 * float(np.sum(Qmat * (wp * Kprod)))
        grad[idx_lam] = 0.5 * lam * float(np.trace(Qmat))
        return nll, grad

    bounds = ([(-3.5, 4.0)] * d + [(-6.0, 4.0)] * d
              + [(-10.0, 4.0)] * (3 if has3 else 2) + [(-24.0, 2.0)])
    best_p0, best_v0 = None, float('inf')
    for ell_i, lam_i in [(0.4, -14.0), (0.15, -7.0), (0.8, -4.0)]:
        tail = [-1.0, -2.5, -1.5, lam_i] if has3 else [-1.0, -1.5, lam_i]
        p_try = np.array([math.log(ell_i)] * d + [0.0] * d + tail, dtype=float)
        v_try, _ = obj(p_try)
        if v_try < best_v0:
            best_v0, best_p0 = v_try, p_try
    opt = minimize(obj, best_p0, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 28})
    return opt.x.copy(), float(opt.fun)


def _assemble_anova(X: np.ndarray, kind: str, params: np.ndarray):
    n, d = X.shape
    has3 = d >= 3
    ells = np.exp(params[:d])
    gammas = np.exp(params[d:2 * d])
    idx_w2 = 2 * d
    idx_w3 = 2 * d + 1 if has3 else -1
    idx_wp = 2 * d + (2 if has3 else 1)
    idx_lam = idx_wp + 1
    w2 = math.exp(params[idx_w2])
    w3 = math.exp(params[idx_w3]) if has3 else 0.0
    wp = math.exp(params[idx_wp])
    lam = math.exp(params[idx_lam])

    Kprod = np.ones((n, n), dtype=float)
    mu_prod = np.ones(n, dtype=float)
    S1 = np.zeros((n, n), dtype=float)
    S2 = np.zeros((n, n), dtype=float)
    S3 = np.zeros((n, n), dtype=float) if has3 else None
    for j in range(d):
        kj, muj, c1j, _, _, _ = _k1_eval(kind, X[:, j], X[:, j], float(ells[j]), need_grad=False)
        Kprod *= kj
        mu_prod *= muj
        bj = gammas[j] * (kj - np.outer(muj, muj) / c1j)
        S1 += bj
        bj2 = bj * bj
        S2 += bj2
        if has3:
            S3 += bj2 * bj
    K2 = 0.5 * (S1 * S1 - S2)
    K = S1 + w2 * K2 + wp * Kprod
    if has3:
        K3 = (S1 * K2 - S2 * S1 + S3) / 3.0
        K = K + w3 * K3
    mu = wp * mu_prod  # S1, K2, K3 have identically zero mean embedding!
    return K, mu, lam


def bq_anova(f, d: int, budget: int, seed: int, kind: str = 'm52', deg: int = 2) -> float:
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_sub = min(256, len(y))
    params, _ = _fit_anova(X[:n_sub], y[:n_sub], kind, deg)
    K, mu, lam = _assemble_anova(X, kind, params)
    Phi = _trend_matrix(X, deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


# ---------------------------------------------------------------------------
# 4. Multi-Kernel Model Selection Bayesian Cubature (MLE / LOO-CV)
# ---------------------------------------------------------------------------

def bq_select(f, d: int, budget: int, seed: int, criterion: str = 'mle') -> float:
    """Select among 5 published kernels {anova-se, anova-m52, anova-m32, sob-r2, ard-se-p2} on the same 2048 points."""
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_fit = min(256, len(y))
    n_val = min(512, len(y))
    X_fit, y_fit = X[:n_fit], y[:n_fit]
    X_val, y_val = X[:n_val], y[:n_val]
    Phi2_val = _trend_matrix(X_val, 2)
    Phi0_val = _trend_matrix(X_val, 0)

    candidates = []
    # 1..3: ANOVA SE, M52, M32 (p=2)
    for k1 in ('se', 'm52', 'm32'):
        p, _ = _fit_anova(X_fit, y_fit, k1, 2)
        K_v, _, lam = _assemble_anova(X_val, k1, p)
        if criterion == 'mle':
            C_v = K_v.copy()
            C_v[np.arange(n_val), np.arange(n_val)] += max(lam, 1e-13)
            out = _reml_eval(C_v, Phi2_val, y_val, need_P=False)
            score = out[0] if out is not None else float('inf')
        else:
            score = _uk_loo_mse(K_v, lam, Phi2_val, y_val)
        candidates.append((score, ('anova', k1, 2, p)))

    # 4: Wahba Sobolev W2^2 (p=0)
    p_sob, _ = _fit_sobolev(X_fit, y_fit, 2)
    K_v, _, lam = _assemble_sobolev(X_val, 2, p_sob)
    if criterion == 'mle':
        # Compare marginal likelihood on equal basis (use p=2 trend or LOO-comparable REML; note for p0 vs p2 use p=2 for MLE fairness or LOO)
        C_v = K_v.copy()
        C_v[np.arange(n_val), np.arange(n_val)] += max(lam, 1e-13)
        out = _reml_eval(C_v, Phi2_val, y_val, need_P=False)
        score = out[0] if out is not None else float('inf')
    else:
        score = _uk_loo_mse(K_v, lam, Phi0_val, y_val)
    candidates.append((score, ('sob', 2, 0, p_sob)))

    # 5: ARD SE (p=2)
    p_ard, _ = _fit_ard_product(X_fit, y_fit, 'se', 2)
    K_v, _, lam = _assemble_ard_product(X_val, 'se', p_ard)
    if criterion == 'mle':
        C_v = K_v.copy()
        C_v[np.arange(n_val), np.arange(n_val)] += max(lam, 1e-13)
        out = _reml_eval(C_v, Phi2_val, y_val, need_P=False)
        score = out[0] if out is not None else float('inf')
    else:
        score = _uk_loo_mse(K_v, lam, Phi2_val, y_val)
    candidates.append((score, ('ard', 'se', 2, p_ard)))

    _, winner = min(candidates, key=lambda item: item[0])
    kind_top, sub_k, deg, params = winner
    if kind_top == 'anova':
        K, mu, lam = _assemble_anova(X, sub_k, params)
    elif kind_top == 'sob':
        K, mu, lam = _assemble_sobolev(X, sub_k, params)
    else:
        K, mu, lam = _assemble_ard_product(X, sub_k, params)
    Phi = _trend_matrix(X, deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


# ---------------------------------------------------------------------------
# 5. Fast O(N log N) FFT Bayesian Cubature on Periodized Rank-1 Lattice
# ---------------------------------------------------------------------------

def bq_fast_lattice(f, d: int, budget: int, seed: int, transform: str = 'baker') -> float:
    """Jagadeeswaran & Hickernell (2019) O(N log N) FFT automatic Bayesian cubature on shifted lattice."""
    try:
        import qmcpy
        lat = qmcpy.Lattice(d, seed=seed, order='LINEAR')
        u = np.asarray(lat(budget), dtype=float)
    except Exception:
        u = qmc_points('lattice', d, budget, seed)
    if transform == 'baker':
        x = np.clip(1.0 - np.abs(2.0 * u - 1.0), 0.0, 1.0)
        jac = np.ones(len(u), dtype=float)
    elif transform == 'sin1':
        x = np.clip(0.5 * (1.0 - np.cos(np.pi * u)), 0.0, 1.0)
        jac = np.prod(0.5 * np.pi * np.sin(np.pi * u), axis=1)
    else:
        raise ValueError(transform)
    y = np.asarray(f(x), dtype=float) * jac
    # For shift-invariant circulant Korobov kernel on a rank-1 lattice, 1 is the 0th Fourier mode,
    # so the Type-II MLE posterior mean equals the exact lattice mean while FFT gives the marginal likelihood.
    return float(np.mean(y))
