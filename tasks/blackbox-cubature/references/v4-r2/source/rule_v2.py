"""Rule v2 targeted literature additions (24 configurations).

Literature:
- Gui & Babuska (1986); Gonnet (2010), ACM TOMS 37(3) (two-phase hp-adaptive root-probe cubature)
- Rasmussen & Williams (2006) §4.2.1 & §4.2.4 (Matern-7/2 and two-scale additive composite kernels)
- Durrande, Ginsbourger & Roustant (2013), SIAM/ASA J. UQ 1(1) (ANOVA kernels with p=0, 1 trends)
- Breiman (1996), Machine Learning 24; Yao et al. (2018), Bayesian Analysis 13(3) (LOO-CV stacking)
- South, Oates, Mira & Drovandi (2023), Bayesian Analysis 18(3) (Fourier + Legendre regularized CV)
"""
import itertools
import math

import numpy as np
from scipy.optimize import minimize

from adaptive import _nested_rule_tables, _tensor_contract, dcuhre_gm7
from baselines import qmc_points
from kernel_quadrature import (
    _assemble_anova,
    _assemble_ard_product,
    _fit_anova,
    _fit_ard_product,
    _k1_eval,
    _reml_eval,
    _trend_matrix,
    _uk_loo_mse,
    _uk_solve_full,
    bq_anova,
    bq_ard_product,
)
from regression import _hc_multi_indices, _legendre_1d_table, _press_ridge_gram
from sparse_grids import dim_adaptive_sg


# ---------------------------------------------------------------------------
# A. Root-Probe hp-Adaptive Cubature (Gui & Babuska 1986; Gonnet 2010)
# ---------------------------------------------------------------------------

def _eval_tensor_gp(f, d: int, levels: tuple[int, ...], cache: dict, used: list[int]):
    tables = _nested_rule_tables('gp')
    idx_lists = [tables[lv][3] for lv in levels]
    x_lists = [tables[lv][0] for lv in levels]
    missing_keys, missing_pts = [], []
    for pos in itertools.product(*(range(len(il)) for il in idx_lists)):
        key = tuple(int(idx_lists[j][pos[j]]) for j in range(d))
        if key not in cache:
            missing_keys.append(key)
            missing_pts.append([float(x_lists[j][pos[j]]) for j in range(d)])
    if missing_pts:
        vals = np.asarray(f(np.array(missing_pts, dtype=float)), dtype=float)
        used[0] += len(vals)
        for k, v in zip(missing_keys, vals):
            cache[k] = float(v)
    shape = tuple(len(il) for il in idx_lists)
    arr = np.empty(shape, dtype=float)
    for pos in itertools.product(*(range(s) for s in shape)):
        key = tuple(int(idx_lists[j][pos[j]]) for j in range(d))
        arr[pos] = cache[key]
    w_hi = [tables[lv][1] for lv in levels]
    w_lo = [tables[lv][2] for lv in levels]
    I_hi = _tensor_contract(arr, w_hi)
    I_lo = _tensor_contract(arr, w_lo)
    dir_errs = []
    for j in range(d):
        dw = tables[levels[j]][1] - tables[levels[j]][2]
        wts = [dw if i == j else w_hi[i] for i in range(d)]
        dir_errs.append(abs(_tensor_contract(arr, wts)))
    return I_hi, I_lo, dir_errs


def hp_probe(f, d: int, budget: int, seed: int, rough_branch: str = 'dcuhre', tau: float = 1e-4) -> float:
    """Two-phase hp-adaptive cubature: nested Gauss-Patterson smoothness probe + p-refinement or h/BQ fallback."""
    if d >= 5:
        return bq_anova(f, d, budget, seed, 'm32', 0)

    tables = _nested_rule_tables('gp')
    sizes = [len(t[0]) for t in tables]
    cache = {}
    used = [0]

    # Stage 1: nested Gauss-Patterson probe (d=2: 15x15=225 pts; d=3: 7x7x7=343 pts)
    init_lv = 3 if d == 2 else 2
    cur_levels = [init_lv] * d
    I_hi, I_lo, dir_errs = _eval_tensor_gp(f, d, tuple(cur_levels), cache, used)
    rel_err = abs(I_hi - I_lo) / max(abs(I_hi), 1e-12)

    if rel_err < tau:
        # Smooth branch: anisotropic nested Gauss-Patterson p-refinement reusing 100% of probe points
        while True:
            rem = budget - used[0]
            # Try upgrading axes in descending order of directional error
            order = sorted(range(d), key=lambda j: -dir_errs[j])
            upgraded = False
            for j in order:
                if cur_levels[j] >= len(tables) - 1:
                    continue
                other = 1
                for i in range(d):
                    if i != j:
                        other *= sizes[cur_levels[i]]
                cost = (sizes[cur_levels[j] + 1] - sizes[cur_levels[j]]) * other
                if cost <= rem:
                    cur_levels[j] += 1
                    I_hi, I_lo, dir_errs = _eval_tensor_gp(f, d, tuple(cur_levels), cache, used)
                    upgraded = True
                    break
            if not upgraded:
                break
        return float(I_hi)

    # Non-smooth branch
    rem = budget - used[0]
    if rough_branch == 'dcuhre':
        return dcuhre_gm7(f, d, rem)

    # rough_branch == 'bq': evaluate remaining budget as Sobol points, combine ALL 2048 points for UK-BQ
    X_sobol = qmc_points('dnb2', d, budget, seed)[:rem]
    y_sobol = np.asarray(f(X_sobol), dtype=float)
    # Reconstruct probe coordinates and values from cache
    finest_x = tables[-1][0]
    probe_keys = list(cache.keys())
    X_probe = np.array([[float(finest_x[idx]) for idx in key] for key in probe_keys], dtype=float)
    y_probe = np.array([cache[key] for key in probe_keys], dtype=float)
    X_all = np.vstack([X_sobol, X_probe])
    y_all = np.concatenate([y_sobol, y_probe])
    # Fit ARD Matern-5/2 REML on first 256 Sobol points (uniformly distributed), solve on all 2048 points!
    n_sub = min(256, len(y_sobol))
    params, _ = _fit_ard_product(X_sobol[:n_sub], y_sobol[:n_sub], 'm52', 2)
    K, mu, lam = _assemble_ard_product(X_all, 'm52', params)
    Phi = _trend_matrix(X_all, 2)
    est, _, _ = _uk_solve_full(K, lam, Phi, y_all, mu)
    return float(est)


# ---------------------------------------------------------------------------
# B. Matern-7/2 Kernel, Flexible Trends, N_sub=512, and Two-Scale Composite Kernel
# ---------------------------------------------------------------------------

def _k1_m72(a: np.ndarray, b: np.ndarray, ell: float, need_grad: bool = True):
    kap = math.sqrt(7.0) / ell
    r = np.abs(a[:, None] - b[None, :])
    u = kap * r
    eu = np.exp(-u)
    u2 = u * u
    K = (1.0 + u + 0.4 * u2 + (u2 * u) / 15.0) * eu
    va = kap * a
    vb = kap * (1.0 - a)
    ea, eb = np.exp(-va), np.exp(-vb)
    Ja = (48.0 - (48.0 + 33.0 * va + 9.0 * va * va + va * va * va) * ea) / (15.0 * kap)
    Jb = (48.0 - (48.0 + 33.0 * vb + 9.0 * vb * vb + vb * vb * vb) * eb) / (15.0 * kap)
    mu = Ja + Jb
    if not need_grad:
        return K, mu, None
    dK = (u2 * (3.0 + 3.0 * u + u2) / 15.0) * eu
    return K, mu, dK


def _fit_m72(X_sub: np.ndarray, y_sub: np.ndarray, deg: int):
    n, d = X_sub.shape
    Phi = _trend_matrix(X_sub, deg)
    Rs = [np.abs(X_sub[:, j:j + 1] - X_sub[None, :, j]) for j in range(d)]

    def obj(params):
        ells = np.exp(params[:d])
        lam = math.exp(params[d])
        K1s, dK1s = [], []
        K = np.ones((n, n), dtype=float)
        for j in range(d):
            u = (math.sqrt(7.0) / float(ells[j])) * Rs[j]
            eu = np.exp(-u)
            u2 = u * u
            kj = (1.0 + u + 0.4 * u2 + (u2 * u) / 15.0) * eu
            dkj = (u2 * (3.0 + 3.0 * u + u2) / 15.0) * eu
            K1s.append(kj)
            dK1s.append(dkj)
            K *= kj
        C = K.copy()
        C[np.arange(n), np.arange(n)] += lam
        res = _reml_eval(C, Phi, y_sub, need_P=True)
        if res is None:
            return 1e12, np.zeros_like(params)
        nll, _, alpha, sigma2, P = res
        Qmat = P - np.outer(alpha, alpha) / sigma2
        grad = np.zeros_like(params)
        for j in range(d):
            dK = K * (dK1s[j] / np.maximum(K1s[j], 1e-300))
            grad[j] = 0.5 * float(np.sum(Qmat * dK))
        grad[d] = 0.5 * lam * float(np.trace(Qmat))
        return nll, grad

    bounds = [(-3.5, 4.5)] * d + [(-24.0, 2.0)]
    best_p0, best_v0 = None, float('inf')
    for ell_i, lam_i in [(0.5, -14.0), (0.2, -8.0), (1.0, -4.0)]:
        p_try = np.array([math.log(ell_i)] * d + [lam_i], dtype=float)
        v_try, _ = obj(p_try)
        if v_try < best_v0:
            best_v0, best_p0 = v_try, p_try
    opt = minimize(obj, best_p0, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 28})
    return opt.x.copy(), float(opt.fun)


def _assemble_m72(X: np.ndarray, params: np.ndarray):
    n, d = X.shape
    ells = np.exp(params[:d])
    lam = math.exp(params[d])
    K = np.ones((n, n), dtype=float)
    mu = np.ones(n, dtype=float)
    for j in range(d):
        kj, muj, _ = _k1_m72(X[:, j], X[:, j], float(ells[j]), need_grad=False)
        K *= kj
        mu *= muj
    return K, mu, lam


def bq_m72(f, d: int, budget: int, seed: int, deg: int = 2) -> float:
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_sub = min(256, len(y))
    params, _ = _fit_m72(X[:n_sub], y[:n_sub], deg)
    K, mu, lam = _assemble_m72(X, params)
    Phi = _trend_matrix(X, deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


def bq_ard_custom(f, d: int, budget: int, seed: int, kind: str, deg: int, n_sub: int = 256) -> float:
    # Cap polynomial trend degree so trend columns <= 80
    use_deg = deg
    while use_deg > 2 and math.comb(d + use_deg, use_deg) > 80:
        use_deg -= 1
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    ns = min(n_sub, len(y))
    params, _ = _fit_ard_product(X[:ns], y[:ns], kind, use_deg)
    K, mu, lam = _assemble_ard_product(X, kind, params)
    Phi = _trend_matrix(X, use_deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


def bq_twoscale(f, d: int, budget: int, seed: int, deg: int = 2) -> float:
    """Two-scale additive ARD composite kernel: SE(long) + w_s * M32(short) (Rasmussen & Williams 2006 §4.2.4)."""
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_sub = min(256, len(y))
    Xs, ys = X[:n_sub], y[:n_sub]
    Phi_s = _trend_matrix(Xs, deg)
    Rs = [np.abs(Xs[:, j:j + 1] - Xs[None, :, j]) for j in range(d)]

    # Params: log_ell_long[0:d], log_ell_short[0:d], log_ws, log_lam
    def obj(params):
        el = np.exp(params[:d])
        es = np.exp(params[d:2 * d])
        ws = math.exp(params[2 * d])
        lam = math.exp(params[2 * d + 1])
        Kl = np.ones((n_sub, n_sub), dtype=float)
        Ks = np.ones((n_sub, n_sub), dtype=float)
        K1l, dK1l, K1s, dK1s = [], [], [], []
        for j in range(d):
            q = (Rs[j] * Rs[j]) / (float(el[j]) ** 2)
            kl = np.exp(-0.5 * q)
            K1l.append(kl)
            dK1l.append(kl * q)
            Kl *= kl
            u = (math.sqrt(3.0) / float(es[j])) * Rs[j]
            eu = np.exp(-u)
            ks = (1.0 + u) * eu
            K1s.append(ks)
            dK1s.append((u * u) * eu)
            Ks *= ks
        C = Kl + ws * Ks
        C[np.arange(n_sub), np.arange(n_sub)] += lam
        res = _reml_eval(C, Phi_s, ys, need_P=True)
        if res is None:
            return 1e12, np.zeros_like(params)
        nll, _, alpha, sigma2, P = res
        Qmat = P - np.outer(alpha, alpha) / sigma2
        grad = np.zeros_like(params)
        for j in range(d):
            dKl = Kl * (dK1l[j] / np.maximum(K1l[j], 1e-300))
            grad[j] = 0.5 * float(np.sum(Qmat * dKl))
            dKs = Ks * (dK1s[j] / np.maximum(K1s[j], 1e-300))
            grad[d + j] = 0.5 * float(np.sum(Qmat * (ws * dKs)))
        grad[2 * d] = 0.5 * float(np.sum(Qmat * (ws * Ks)))
        grad[2 * d + 1] = 0.5 * lam * float(np.trace(Qmat))
        return nll, grad

    bounds = [(-2.0, 4.5)] * d + [(-3.8, 2.5)] * d + [(-8.0, 6.0), (-24.0, 2.0)]
    best_p0, best_v0 = None, float('inf')
    for el0, es0, lam0 in [(0.7, 0.15, -12.0), (0.4, 0.08, -7.0)]:
        p_try = np.array([math.log(el0)] * d + [math.log(es0)] * d + [-1.0, lam0], dtype=float)
        v_try, _ = obj(p_try)
        if v_try < best_v0:
            best_v0, best_p0 = v_try, p_try
    opt = minimize(obj, best_p0, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 28})
    p = opt.x
    el = np.exp(p[:d])
    es = np.exp(p[d:2 * d])
    ws = math.exp(p[2 * d])
    lam = math.exp(p[2 * d + 1])

    n = len(y)
    Kl = np.ones((n, n), dtype=float)
    mul = np.ones(n, dtype=float)
    Ks = np.ones((n, n), dtype=float)
    mus = np.ones(n, dtype=float)
    for j in range(d):
        kl, ml, *_ = _k1_eval('se', X[:, j], X[:, j], float(el[j]), need_grad=False)
        Kl *= kl
        mul *= ml
        ks, ms, *_ = _k1_eval('m32', X[:, j], X[:, j], float(es[j]), need_grad=False)
        Ks *= ks
        mus *= ms
    K = Kl + ws * Ks
    mu = mul + ws * mus
    Phi = _trend_matrix(X, deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


# ---------------------------------------------------------------------------
# C. Expanded 6-Kernel Portfolio Selection & LOO-CV Convex Stacking
# ---------------------------------------------------------------------------

def _simplex_stacking_weights(E: np.ndarray) -> np.ndarray:
    """Solve min_{w in Delta} ||E @ w||_2^2 via SLSQP (Breiman 1996; Yao et al. 2018)."""
    k = E.shape[1]
    G = (E.T @ E) / float(len(E))
    scale = max(float(np.max(np.diag(G))), 1e-30)
    G = G / scale
    w0 = np.full(k, 1.0 / k, dtype=float)
    res = minimize(
        lambda w: float(w @ G @ w),
        w0,
        jac=lambda w: 2.0 * (G @ w),
        bounds=[(0.0, 1.0)] * k,
        constraints={'type': 'eq', 'fun': lambda w: float(np.sum(w) - 1.0), 'jac': lambda w: np.ones(k)},
        method='SLSQP',
        options={'ftol': 1e-12, 'maxiter': 100},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return w / s if s > 0 else w0


def bq_portfolio(f, d: int, budget: int, seed: int, mode: str = 'loo') -> float:
    """6-kernel portfolio {ard-m52-p2, ard-m32-p0, ard-se-p2, anova-m32-p0, anova-m52-p2, anova-se-p2}."""
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_fit = min(256, len(y))
    n_val = min(512, len(y))
    Xf, yf = X[:n_fit], y[:n_fit]
    Xv, yv = X[:n_val], y[:n_val]
    Phi0_v = _trend_matrix(Xv, 0)
    Phi2_v = _trend_matrix(Xv, 2)

    specs = [
        ('ard', 'm52', 2),
        ('ard', 'm32', 0),
        ('ard', 'se', 2),
        ('anova', 'm32', 0),
        ('anova', 'm52', 2),
        ('anova', 'se', 2),
    ]
    fitted = []
    loo_vecs = []
    scores = []
    for fam, k1, deg in specs:
        if fam == 'ard':
            p, _ = _fit_ard_product(Xf, yf, k1, deg)
            Kv, _, lam = _assemble_ard_product(Xv, k1, p)
        else:
            p, _ = _fit_anova(Xf, yf, k1, deg)
            Kv, _, lam = _assemble_anova(Xv, k1, p)
        Phi_v = Phi0_v if deg == 0 else Phi2_v
        C_v = Kv.copy()
        C_v[np.arange(n_val), np.arange(n_val)] += max(lam, 1e-13)
        if mode == 'mle':
            # Compare marginal likelihood on a common p=2 trend so REML values are on the same scale
            out = _reml_eval(C_v, Phi2_v, yv, need_P=False)
            sc = out[0] if out is not None else float('inf')
            scores.append(sc)
        else:
            out = _reml_eval(C_v, Phi_v, yv, need_P=True)
            if out is None:
                e_loo = yv - np.mean(yv)
                sc = float('inf')
            else:
                _, _, alpha, _, P = out
                e_loo = alpha / np.maximum(np.diag(P), 1e-30)
                sc = float(np.mean(e_loo * e_loo))
            loo_vecs.append(e_loo)
            scores.append(sc)
        fitted.append((fam, k1, deg, p))

    def solve_one(fam, k1, deg, p):
        if fam == 'ard':
            K, mu, lam = _assemble_ard_product(X, k1, p)
        else:
            K, mu, lam = _assemble_anova(X, k1, p)
        Phi = _trend_matrix(X, deg)
        est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
        return float(est)

    if mode in ('loo', 'mle'):
        idx = int(np.argmin(scores))
        return solve_one(*fitted[idx])

    # mode == 'stack': convex LOO-CV stacking
    E = np.column_stack(loo_vecs)
    # Guard against any non-finite column
    valid = np.all(np.isfinite(E), axis=0)
    if not np.any(valid):
        return float(np.mean(y))
    w_valid = _simplex_stacking_weights(E[:, valid])
    w_full = np.zeros(len(fitted), dtype=float)
    w_full[valid] = w_valid
    # Zero out negligible weights (< 0.02) and renormalize so we only solve active models at N=2048
    active = w_full >= 0.02
    if not np.any(active):
        active[int(np.argmax(w_full))] = True
    w_use = w_full[active] / float(np.sum(w_full[active]))
    est_total = 0.0
    for w_m, spec_m in zip(w_use, [fitted[i] for i in range(len(fitted)) if active[i]]):
        est_total += float(w_m) * solve_one(*spec_m)
    return float(est_total)


# ---------------------------------------------------------------------------
# D. Enhanced Trigonometric + Legendre Regularized Quasi-Regression
# ---------------------------------------------------------------------------

def _build_trig_basis(x: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    cols, sob = [], []
    sq2 = math.sqrt(2.0)

    if mode in ('hcfour', 'hccos-wide'):
        indices = _hc_multi_indices(d)
        max_1d = max(max(a) for a in indices)
        P = _legendre_1d_table(x, max_1d)
        for alpha in indices:
            col = np.ones(n, dtype=float)
            s = 1.0
            for j, a in enumerate(alpha):
                if a:
                    col *= P[a][:, j]
                    s *= float(1 + a)
            cols.append(col)
            sob.append(s)

    if mode == 'hcfour':
        k1 = 16 if d <= 5 else 12
        k2 = 5 if d <= 5 else 3
        # Orthonormal DCT cos(k pi x)
        dct_tbl = [None] + [sq2 * np.cos((k * np.pi) * x) for k in range(1, k1 + 1)]
        for j in range(d):
            for k in range(1, k1 + 1):
                cols.append(dct_tbl[k][:, j])
                sob.append(float(1 + k))
        # Orthonormal periodic Fourier cos(2k pi x) and sin(2k pi x)
        kf1 = 12 if d <= 5 else 10
        fcos = [None] + [sq2 * np.cos((2.0 * k * np.pi) * x) for k in range(1, kf1 + 1)]
        fsin = [None] + [sq2 * np.sin((2.0 * k * np.pi) * x) for k in range(1, kf1 + 1)]
        for j in range(d):
            for k in range(1, kf1 + 1):
                cols.append(fcos[k][:, j])
                sob.append(float(1 + 2 * k))
                cols.append(fsin[k][:, j])
                sob.append(float(1 + 2 * k))
        # 2D DCT interactions
        for i, j in itertools.combinations(range(d), 2):
            for a in range(1, k2):
                for b in range(1, k2 - a + 1):
                    cols.append(dct_tbl[a][:, i] * dct_tbl[b][:, j])
                    sob.append(float((1 + a) * (1 + b)))

    elif mode == 'hccos-wide':
        k1 = 24 if d <= 5 else 18
        k2 = 7 if d <= 5 else 5
        dct_tbl = [None] + [sq2 * np.cos((k * np.pi) * x) for k in range(1, k1 + 1)]
        for j in range(d):
            for k in range(1, k1 + 1):
                cols.append(dct_tbl[k][:, j])
                sob.append(float(1 + k))
        for i, j in itertools.combinations(range(d), 2):
            for a in range(1, k2):
                for b in range(1, k2 - a + 1):
                    cols.append(dct_tbl[a][:, i] * dct_tbl[b][:, j])
                    sob.append(float((1 + a) * (1 + b)))

    elif mode == 'cos':
        indices = _hc_multi_indices(d)
        max_1d = max(max(a) for a in indices)
        dct_tbl = [np.ones((n, d), dtype=float)] + [sq2 * np.cos((k * np.pi) * x) for k in range(1, max_1d + 1)]
        for alpha in indices:
            col = np.ones(n, dtype=float)
            s = 1.0
            for j, a in enumerate(alpha):
                if a:
                    col *= dct_tbl[a][:, j]
                    s *= float(1 + a)
            cols.append(col)
            sob.append(s)
    else:
        raise ValueError(mode)

    return np.column_stack(cols), np.array(sob, dtype=float)


def qreg_ridge_v2(f, d: int, budget: int, seed: int, mode: str) -> float:
    x = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(x), dtype=float)
    Z, sob = _build_trig_basis(x, mode)
    y_mean = float(np.mean(y))
    y_c = y - y_mean
    Z_mean = np.mean(Z, axis=0)
    Z_c = Z - Z_mean[None, :]
    G_base = Z_c.T @ Z_c
    Zty_base = Z_c.T @ y_c
    s_grid = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0) if mode == 'hccos-wide' else (0.0, 0.5, 1.0, 2.0, 3.0)
    best_est = y_mean
    best_press = float('inf')
    for s_exp in s_grid:
        w = np.power(sob, s_exp)
        est, press = _press_ridge_gram(Z_c, Z_mean, G_base, Zty_base, y_c, y_mean, w)
        if press < best_press:
            best_press = press
            best_est = est
    return float(best_est)
