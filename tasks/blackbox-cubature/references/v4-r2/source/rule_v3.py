"""Rule v3 final targeted refinements (12 configurations).

Literature:
- Gui & Babuska (1986); Gonnet (2010), ACM TOMS 37(3) (two-level 31x31 Gauss-Patterson smoothness probe)
- Berntsen, Espelid & Genz (1991), ACM TOMS 17(4) (DCUHRE rough-branch refinement)
- O'Hagan (1991); Rasmussen & Williams (2006); Durrande et al. (2013); Briol et al. (2019)
"""
import math

import numpy as np

from adaptive import _nested_rule_tables, dcuhre_gm7
from baselines import qmc_points
from kernel_quadrature import (
    _assemble_anova,
    _assemble_ard_product,
    _fit_anova,
    _fit_ard_product,
    _reml_eval,
    _trend_matrix,
    _uk_solve_full,
    bq_anova,
)
from rule_v2 import _assemble_m72, _eval_tensor_gp, _fit_m72, hp_probe


def hp_gp31(f, d: int, budget: int, seed: int, rough_branch: str = 'dcuhre', tau: float = 1e-4) -> float:
    """Two-level nested Gauss-Patterson smoothness probe (31x31 vs 15x15 at d=2) + p-refinement or h/BQ fallback."""
    if d >= 5:
        return bq_anova(f, d, budget, seed, 'm32', 2)

    if d == 3:
        return hp_probe(f, d, budget, seed, 'bq', min(10.0 * tau, 5e-2))

    # d == 2: nested 15x15 (lv=3, 225 pts) -> 31x31 (lv=4, 961 pts total, degree 47)
    tables = _nested_rule_tables('gp')
    sizes = [len(t[0]) for t in tables]
    cache = {}
    used = [0]
    I_31, I_15, dir_errs = _eval_tensor_gp(f, 2, (4, 4), cache, used)
    rel_err = abs(I_31 - I_15) / max(abs(I_31), 1e-12)

    if rel_err < tau:
        # Smooth / resolved oscillatory branch: upgrade axis with larger directional error to 63 (total 1953 <= 2048)
        axis = 0 if dir_errs[0] >= dir_errs[1] else 1
        lv = [4, 4]
        cost = (sizes[5] - sizes[4]) * sizes[4]
        if used[0] + cost <= budget:
            lv[axis] = 5
            I_hi, _, _ = _eval_tensor_gp(f, 2, tuple(lv), cache, used)
            return float(I_hi)
        return float(I_31)

    rem = budget - used[0]
    if rough_branch == 'dcuhre':
        return dcuhre_gm7(f, 2, rem)

    # rough_branch == 'bq': evaluate remaining 1087 Sobol points, combine all 2048 points for ARD Matern-7/2 UK-BQ
    X_sobol = qmc_points('dnb2', 2, budget, seed)[:rem]
    y_sobol = np.asarray(f(X_sobol), dtype=float)
    finest_x = tables[-1][0]
    probe_keys = list(cache.keys())
    X_probe = np.array([[float(finest_x[idx]) for idx in key] for key in probe_keys], dtype=float)
    y_probe = np.array([cache[key] for key in probe_keys], dtype=float)
    X_all = np.vstack([X_sobol, X_probe])
    y_all = np.concatenate([y_sobol, y_probe])
    n_sub = min(256, len(y_sobol))
    params, _ = _fit_m72(X_sobol[:n_sub], y_sobol[:n_sub], 2)
    K, mu, lam = _assemble_m72(X_all, params)
    Phi = _trend_matrix(X_all, 2)
    est, _, _ = _uk_solve_full(K, lam, Phi, y_all, mu)
    return float(est)


def bq_m72_custom(f, d: int, budget: int, seed: int, deg: int = 3) -> float:
    use_deg = deg
    while use_deg > 2 and math.comb(d + use_deg, use_deg) > 80:
        use_deg -= 1
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    n_sub = min(256, len(y))
    params, _ = _fit_m72(X[:n_sub], y[:n_sub], use_deg)
    K, mu, lam = _assemble_m72(X, params)
    Phi = _trend_matrix(X, use_deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


def bq_anova_custom(f, d: int, budget: int, seed: int, kind: str = 'm32', deg: int = 2, n_sub: int = 256) -> float:
    use_deg = deg
    while use_deg > 2 and math.comb(d + use_deg, use_deg) > 80:
        use_deg -= 1
    X = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(X), dtype=float)
    ns = min(n_sub, len(y))
    params, _ = _fit_anova(X[:ns], y[:ns], kind, use_deg)
    K, mu, lam = _assemble_anova(X, kind, params)
    Phi = _trend_matrix(X, use_deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)


def bq_portfolio_v2(f, d: int, budget: int, seed: int, mode: str = 'mle') -> float:
    """Upgraded 6-kernel portfolio {ard-m52-p2, ard-m72-p2, ard-m32-p0, anova-m32-p2, anova-m52-p2, anova-se-p2}."""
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
        ('m72', 'm72', 2),
        ('ard', 'm32', 0),
        ('anova', 'm32', 2),
        ('anova', 'm52', 2),
        ('anova', 'se', 2),
    ]
    fitted = []
    scores = []
    for fam, k1, deg in specs:
        if fam == 'ard':
            p, _ = _fit_ard_product(Xf, yf, k1, deg)
            Kv, _, lam = _assemble_ard_product(Xv, k1, p)
        elif fam == 'm72':
            p, _ = _fit_m72(Xf, yf, deg)
            Kv, _, lam = _assemble_m72(Xv, p)
        else:
            p, _ = _fit_anova(Xf, yf, k1, deg)
            Kv, _, lam = _assemble_anova(Xv, k1, p)
        Phi_v = Phi0_v if deg == 0 else Phi2_v
        C_v = Kv.copy()
        C_v[np.arange(n_val), np.arange(n_val)] += max(lam, 1e-13)
        if mode == 'mle':
            out = _reml_eval(C_v, Phi2_v, yv, need_P=False)
            sc = out[0] if out is not None else float('inf')
        else:
            out = _reml_eval(C_v, Phi_v, yv, need_P=True)
            if out is None:
                sc = float('inf')
            else:
                _, _, alpha, _, P = out
                e_loo = alpha / np.maximum(np.diag(P), 1e-30)
                sc = float(np.mean(e_loo * e_loo))
        scores.append(sc)
        fitted.append((fam, k1, deg, p))

    idx = int(np.argmin(scores))
    fam, k1, deg, p = fitted[idx]
    if fam == 'ard':
        K, mu, lam = _assemble_ard_product(X, k1, p)
    elif fam == 'm72':
        K, mu, lam = _assemble_m72(X, p)
    else:
        K, mu, lam = _assemble_anova(X, k1, p)
    Phi = _trend_matrix(X, deg)
    est, _, _ = _uk_solve_full(K, lam, Phi, y, mu)
    return float(est)
