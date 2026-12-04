"""Family 6: Two-stage Control Variate + Neyman-Stratified QMC.

Literature:
- Neyman (1934), J. Roy. Stat. Soc. 97(4), 558-625 (optimal stratified allocation)
- Press & Farrar (1990), Comput. Phys. 4(2), 190-195 (MISER recursive stratified sampling)
- Owen & Zhou (2000), JASA 95, 135-143 (safe and effective importance / control variates)
- Glasserman (2004), Monte Carlo Methods in Financial Engineering §4.3 (stratification + control variates)
"""
import math

import numpy as np

from baselines import qmc_points
from kernel_quadrature import (
    _assemble_anova,
    _fit_anova,
    _k1_eval,
    _reml_eval,
    _trend_matrix,
    _uk_solve_full,
)
from regression import _omp_fit, build_basis


def _miser_partition(X: np.ndarray, res: np.ndarray, n_strata: int = 16, min_pts: int = 16):
    """Build variance-minimizing recursive binary partition (MISER-style) of [0, 1]^d."""
    d = X.shape[1]
    boxes = [(np.zeros(d, dtype=float), np.ones(d, dtype=float), np.arange(len(X), dtype=int))]

    while len(boxes) < n_strata:
        best_gain = 0.0
        best_choice = None
        for b_idx, (lo, hi, idx) in enumerate(boxes):
            if len(idx) < 2 * min_pts:
                continue
            vol = float(np.prod(hi - lo))
            cur_cost = vol * float(np.std(res[idx]))
            for j in range(d):
                mid = 0.5 * (lo[j] + hi[j])
                left_mask = X[idx, j] < mid
                n_l = int(np.sum(left_mask))
                n_r = len(idx) - n_l
                if n_l < min_pts or n_r < min_pts:
                    continue
                s_l = float(np.std(res[idx[left_mask]]))
                s_r = float(np.std(res[idx[~left_mask]]))
                new_cost = 0.5 * vol * (s_l + s_r)
                gain = cur_cost - new_cost
                if gain > best_gain:
                    best_gain = gain
                    best_choice = (b_idx, j, mid, idx[left_mask], idx[~left_mask])
        if best_choice is None:
            break
        b_idx, j, mid, idx_l, idx_r = best_choice
        lo, hi, _ = boxes.pop(b_idx)
        hi_l = hi.copy()
        hi_l[j] = mid
        lo_r = lo.copy()
        lo_r[j] = mid
        boxes.append((lo, hi_l, idx_l))
        boxes.append((lo_r, hi, idx_r))

    total_std = float(np.std(res))
    strat_cost = sum(float(np.prod(hi - lo)) * float(np.std(res[idx])) for lo, hi, idx in boxes)
    neyman_ratio = total_std / max(strat_cost, 1e-30)
    return boxes, neyman_ratio


def _predict_anova_uk(X_new: np.ndarray, X_tr: np.ndarray, kind: str, params: np.ndarray,
                      deg: int, beta: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Evaluate Universal Kriging ANOVA GP posterior mean at new points X_new."""
    d = X_tr.shape[1]
    has3 = d >= 3
    ells = np.exp(params[:d])
    gammas = np.exp(params[d:2 * d])
    idx_w2 = 2 * d
    idx_w3 = 2 * d + 1 if has3 else -1
    idx_wp = 2 * d + (2 if has3 else 1)
    w2 = math.exp(params[idx_w2])
    w3 = math.exp(params[idx_w3]) if has3 else 0.0
    wp = math.exp(params[idx_wp])

    Kprod = np.ones((len(X_new), len(X_tr)), dtype=float)
    S1 = np.zeros_like(Kprod)
    S2 = np.zeros_like(Kprod)
    S3 = np.zeros_like(Kprod) if has3 else None
    for j in range(d):
        kj, mu_new, c1j, _, _, _ = _k1_eval(kind, X_new[:, j], X_tr[:, j], float(ells[j]))
        _, mu_tr, _, _, _, _ = _k1_eval(kind, X_tr[:, j], X_tr[:, j], float(ells[j]))
        Kprod *= kj
        bj = gammas[j] * (kj - np.outer(mu_new, mu_tr) / c1j)
        S1 += bj
        bj2 = bj * bj
        S2 += bj2
        if has3:
            S3 += bj2 * bj
    K2 = 0.5 * (S1 * S1 - S2)
    K_cross = S1 + w2 * K2 + wp * Kprod
    if has3:
        K3 = (S1 * K2 - S2 * S1 + S3) / 3.0
        K_cross = K_cross + w3 * K3
    Phi_new = _trend_matrix(X_new, deg)
    return Phi_new @ beta + K_cross @ alpha


def cv_strat(f, d: int, budget: int, seed: int, surrogate: str = 'omp') -> float:
    """Two-stage Control Variate + Neyman-Stratified QMC (Glasserman 2004 §4.3; Press & Farrar 1990)."""
    n1 = budget // 2
    n2 = budget - n1
    X_full = qmc_points('dnb2', d, budget, seed)
    X1 = X_full[:n1]
    y1 = np.asarray(f(X1), dtype=float)

    if surrogate == 'omp':
        Z1, _ = build_basis(X1, 'hc')
        I1, supp, coef = _omp_fit(Z1, y1, max_k=200)
        if supp:
            A1 = np.column_stack([np.ones(n1, dtype=float), Z1[:, supp]])
            # Exact OLS LOO residuals r_i / (1 - h_i)
            Q, _ = np.linalg.qr(A1, mode='reduced')
            h = np.minimum(np.sum(Q * Q, axis=1), 0.95)
            res_loo = (y1 - A1 @ coef) / (1.0 - h)
        else:
            res_loo = y1 - np.mean(y1)
        boxes, gain = _miser_partition(X1, res_loo, n_strata=16, min_pts=16)
        if gain <= 1.25 or float(np.std(res_loo)) < 1e-11 * max(float(np.std(y1)), 1e-12):
            # Residual is uniform or negligible: extend Sobol net to full 2048 and refit globally
            y2 = np.asarray(f(X_full[n1:]), dtype=float)
            y_all = np.concatenate([y1, y2])
            Z_all, _ = build_basis(X_full, 'hc')
            est, _, _ = _omp_fit(Z_all, y_all, max_k=300)
            return float(est)
        # Allocate Stage 2 by Neyman allocation proportional to V_c * sigma_c
        raw_wts = np.array([float(np.prod(hi - lo)) * max(float(np.std(res_loo[idx])), 1e-15)
                            for lo, hi, idx in boxes], dtype=float)
        raw_wts /= np.sum(raw_wts)
        counts = np.maximum(8, np.floor(raw_wts * n2).astype(int))
        while int(np.sum(counts)) > n2:
            counts[int(np.argmax(counts))] -= 1
        while int(np.sum(counts)) < n2:
            counts[int(np.argmax(raw_wts - counts / n2))] += 1
        pts_list = []
        for c_idx, ((lo, hi, _), nc) in enumerate(zip(boxes, counts)):
            u_c = qmc_points('dnb2', d, int(nc), seed + 1009 * (c_idx + 1))
            pts_list.append(lo[None, :] + u_c * (hi - lo)[None, :])
        X2 = np.vstack(pts_list)
        y2 = np.asarray(f(X2), dtype=float)
        if supp:
            Z2, _ = build_basis(X2, 'hc')
            pred2 = coef[0] + Z2[:, supp] @ coef[1:]
        else:
            pred2 = np.full(len(y2), float(np.mean(y1)), dtype=float)
        r2 = y2 - pred2
        rem_int = 0.0
        pos = 0
        for (lo, hi, _), nc in zip(boxes, counts):
            vol = float(np.prod(hi - lo))
            rem_int += vol * float(np.mean(r2[pos:pos + int(nc)]))
            pos += int(nc)
        return float(I1 + rem_int)

    if surrogate == 'anova':
        n_sub = min(256, n1)
        params, _ = _fit_anova(X1[:n_sub], y1[:n_sub], 'm32', 2)
        K1, mu1, lam = _assemble_anova(X1, 'm32', params)
        Phi1 = _trend_matrix(X1, 2)
        # Exact Dubrule LOO residuals on X1[:512] (or X1 if fast)
        n_loo = min(512, n1)
        C_loo = K1[:n_loo, :n_loo].copy()
        C_loo[np.arange(n_loo), np.arange(n_loo)] += max(lam, 1e-13)
        out_loo = _reml_eval(C_loo, Phi1[:n_loo], y1[:n_loo], need_P=True)
        if out_loo is not None:
            _, _, alpha_l, _, P_l = out_loo
            res_loo = alpha_l / np.maximum(np.diag(P_l), 1e-30)
            boxes, gain = _miser_partition(X1[:n_loo], res_loo, n_strata=16, min_pts=12)
        else:
            res_loo, boxes, gain = y1 - np.mean(y1), [], 1.0
        if gain <= 1.25 or float(np.std(res_loo)) < 1e-11 * max(float(np.std(y1)), 1e-12):
            y2 = np.asarray(f(X_full[n1:]), dtype=float)
            y_all = np.concatenate([y1, y2])
            K_all, mu_all, lam_all = _assemble_anova(X_full, 'm32', params)
            Phi_all = _trend_matrix(X_full, 2)
            est, _, _ = _uk_solve_full(K_all, lam_all, Phi_all, y_all, mu_all)
            return float(est)
        I1, beta1, alpha1 = _uk_solve_full(K1, lam, Phi1, y1, mu1)
        raw_wts = np.array([float(np.prod(hi - lo)) * max(float(np.std(res_loo[idx])), 1e-15)
                            for lo, hi, idx in boxes], dtype=float)
        raw_wts /= np.sum(raw_wts)
        counts = np.maximum(8, np.floor(raw_wts * n2).astype(int))
        while int(np.sum(counts)) > n2:
            counts[int(np.argmax(counts))] -= 1
        while int(np.sum(counts)) < n2:
            counts[int(np.argmax(raw_wts - counts / n2))] += 1
        pts_list = []
        for c_idx, ((lo, hi, _), nc) in enumerate(zip(boxes, counts)):
            u_c = qmc_points('dnb2', d, int(nc), seed + 1009 * (c_idx + 1))
            pts_list.append(lo[None, :] + u_c * (hi - lo)[None, :])
        X2 = np.vstack(pts_list)
        y2 = np.asarray(f(X2), dtype=float)
        pred2 = _predict_anova_uk(X2, X1, 'm32', params, 2, beta1, alpha1)
        r2 = y2 - pred2
        rem_int = 0.0
        pos = 0
        for (lo, hi, _), nc in zip(boxes, counts):
            vol = float(np.prod(hi - lo))
            rem_int += vol * float(np.mean(r2[pos:pos + int(nc)]))
            pos += int(nc)
        return float(I1 + rem_int)

    raise ValueError(surrogate)
