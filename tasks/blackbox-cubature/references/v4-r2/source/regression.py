"""Family 4: Regularized and sparse quasi-regression control variates.

Literature:
- Owen (1992), Statistica Sinica 2, 439-452 (quasi-regression)
- Hickernell, Lemieux & Owen (2005), Statistical Science 20(1), 1-31 (QMC control variates)
- Blatman & Sudret (2011), J. Comput. Phys. 230(6), 2345-2367 (adaptive sparse PCE / modified LOO)
- Doostan & Owhadi (2011), J. Comput. Phys. 230(8), 3015-3034 (OMP for high-d Legendre expansions)
- Portier & Segers (2019), J. Appl. Probab. 56(4); Leluc, Portier & Segers (2021), Stat. Comput. 31, 50
- South, Oates, Mira & Drovandi (2023), Bayesian Analysis 18(3), 865-888 (regularized control variates)
"""
import itertools
import math

import numpy as np

from baselines import qmc_points
from qmc import higher_order_dnb2_points


def _legendre_1d_table(x: np.ndarray, max_deg: int) -> list[np.ndarray]:
    """Orthonormal 1D Legendre polynomials on [0, 1] up to max_deg: P[k] has shape (n, d)."""
    t = 2.0 * x - 1.0
    raw = [np.ones_like(t)]
    if max_deg >= 1:
        raw.append(t)
    for k in range(2, max_deg + 1):
        raw.append(((2 * k - 1) * t * raw[k - 1] - (k - 1) * raw[k - 2]) / k)
    return [raw[k] * math.sqrt(2 * k + 1) for k in range(max_deg + 1)]


def _iso_multi_indices(d: int, max_deg: int) -> list[tuple[int, ...]]:
    """All non-zero multi-indices with sum(alpha) <= max_deg."""
    out = []
    def rec(dim_left: int, deg_left: int, prefix: tuple[int, ...]):
        if dim_left == 1:
            for a in range(deg_left + 1):
                cand = prefix + (a,)
                if any(cand):
                    out.append(cand)
            return
        for a in range(deg_left + 1):
            rec(dim_left - 1, deg_left - a, prefix + (a,))
    rec(d, max_deg, ())
    return out


def _hc_multi_indices(d: int) -> list[tuple[int, ...]]:
    """Hyperbolic-cross / ANOVA-structured multi-indices tailored to d in {2, 3, 5, 8}."""
    idx_set = set()
    if d == 2:
        deg1, deg2, deg3, deg4 = 36, 26, 0, 0
    elif d == 3:
        deg1, deg2, deg3, deg4 = 24, 14, 10, 0
    elif d == 5:
        deg1, deg2, deg3, deg4 = 24, 10, 6, 5
    else:  # d == 8
        deg1, deg2, deg3, deg4 = 20, 6, 4, 4

    # Order 1
    for j in range(d):
        for a in range(1, deg1 + 1):
            t = [0] * d
            t[j] = a
            idx_set.add(tuple(t))
    # Order 2
    if deg2 >= 2:
        for i, j in itertools.combinations(range(d), 2):
            for a in range(1, deg2):
                for b in range(1, deg2 - a + 1):
                    t = [0] * d
                    t[i], t[j] = a, b
                    idx_set.add(tuple(t))
    # Order 3
    if deg3 >= 3 and d >= 3:
        for i, j, k in itertools.combinations(range(d), 3):
            for a in range(1, deg3 - 1):
                for b in range(1, deg3 - a):
                    for c in range(1, deg3 - a - b + 1):
                        t = [0] * d
                        t[i], t[j], t[k] = a, b, c
                        idx_set.add(tuple(t))
    # Order 4
    if deg4 >= 4 and d >= 4:
        for comb in itertools.combinations(range(d), 4):
            for a in range(1, deg4 - 2):
                for b in range(1, deg4 - a - 1):
                    for c in range(1, deg4 - a - b):
                        for e in range(1, deg4 - a - b - c + 1):
                            t = [0] * d
                            t[comb[0]], t[comb[1]], t[comb[2]], t[comb[3]] = a, b, c, e
                            idx_set.add(tuple(t))
    return sorted(idx_set, key=lambda a: (sum(a), sum(1 for v in a if v > 0), a))


def build_basis(x: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Build zero-mean orthonormal basis Z (n, M) and Sobolev complexity vector w (M,)."""
    n, d = x.shape
    if kind == 'iso':
        max_deg = {2: 32, 3: 13, 5: 6, 8: 4}.get(d, 4)
        indices = _iso_multi_indices(d, max_deg)
    elif kind in ('hc', 'hccos'):
        indices = _hc_multi_indices(d)
    else:
        raise ValueError(kind)

    max_1d = max(max(a) for a in indices)
    P = _legendre_1d_table(x, max_1d)
    cols = []
    sobolev = []
    for alpha in indices:
        col = np.ones(n, dtype=float)
        sob = 1.0
        for j, a in enumerate(alpha):
            if a:
                col *= P[a][:, j]
                sob *= float(1 + a)
        cols.append(col)
        sobolev.append(sob)

    if kind == 'hccos':
        k1_max = 20 if d <= 5 else 16
        k2_max = 6 if d <= 5 else 4
        sq2 = math.sqrt(2.0)
        cos_tbl = [None] + [sq2 * np.cos((k * np.pi) * x) for k in range(1, k1_max + 1)]
        for j in range(d):
            for k in range(1, k1_max + 1):
                cols.append(cos_tbl[k][:, j])
                sobolev.append(float(1 + k))
        for i, j in itertools.combinations(range(d), 2):
            for k1 in range(1, k2_max):
                for k2 in range(1, k2_max - k1 + 1):
                    cols.append(cos_tbl[k1][:, i] * cos_tbl[k2][:, j])
                    sobolev.append(float((1 + k1) * (1 + k2)))

    return np.column_stack(cols), np.array(sobolev, dtype=float)


def _press_ridge_gram(Z_c_raw: np.ndarray, Z_mean: np.ndarray, G_base: np.ndarray,
                      Zty_base: np.ndarray, y_c: np.ndarray, y_mean: float,
                      weights: np.ndarray) -> tuple[float, float]:
    """Exact Leave-One-Out (PRESS) optimal Sobolev-weighted ridge via Gram eigendecomposition."""
    from scipy.linalg import eigh
    n = len(y_c)
    inv_w = 1.0 / weights
    Gs = (G_base * inv_w[:, None]) * inv_w[None, :]
    eigs, V = eigh(Gs)
    tol = max(float(eigs[-1]), 1.0) * 1e-12
    keep = eigs > tol
    if not np.any(keep):
        press0 = float(np.mean((y_c / (1.0 - 1.0 / n)) ** 2))
        return y_mean, press0
    s2 = eigs[keep]
    s = np.sqrt(s2)
    Vk = V[:, keep]
    # U = (Z_c_raw * inv_w) @ (Vk / s)
    V_scaled = (Vk * inv_w[:, None]) / s[None, :]
    U = Z_c_raw @ V_scaled
    uty = Vk.T @ (Zty_base * inv_w) / s
    u2 = U * U

    lam_grid = np.concatenate([[0.0], np.geomspace(1e-14, 1e6, 41)])
    best_press = float(np.mean((y_c / (1.0 - 1.0 / n)) ** 2))
    best_lam = float('inf')

    for lam in lam_grid:
        filt = np.ones_like(s2) if lam == 0.0 else s2 / (s2 + lam)
        h = (1.0 / n) + (u2 @ filt)
        if float(np.max(h)) >= 0.995:
            continue
        res = y_c - U @ (filt * uty)
        press = float(np.mean((res / (1.0 - h)) ** 2))
        if press < best_press:
            best_press = press
            best_lam = float(lam)

    if not math.isfinite(best_lam):
        return y_mean, best_press
    if best_lam == 0.0:
        coef_w = Vk @ (uty / s)
    else:
        coef_w = Vk @ ((s / (s2 + best_lam)) * uty)
    coef = coef_w * inv_w
    est = y_mean - float(Z_mean @ coef)
    return est, best_press


def _get_pts(pts_kind: str, d: int, n: int, seed: int) -> np.ndarray:
    if pts_kind == 'dnb2':
        return qmc_points('dnb2', d, n, seed)
    if pts_kind == 'ho2':
        return higher_order_dnb2_points(d, n, seed, alpha=2)
    raise ValueError(pts_kind)


def qreg_press_iso(f, d: int, budget: int, seed: int) -> float:
    """Adaptive total-degree Legendre QReg selecting degree and ridge penalty by exact PRESS."""
    x = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(x), dtype=float)
    deg_ladder = {
        2: [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32],
        3: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        5: [1, 2, 3, 4, 5, 6],
        8: [1, 2, 3, 4],
    }.get(d, [1, 2, 3, 4])

    max_deg = deg_ladder[-1]
    all_idx = sorted(_iso_multi_indices(d, max_deg), key=lambda a: (sum(a), a))
    P = _legendre_1d_table(x, max_deg)
    degs = np.array([sum(a) for a in all_idx], dtype=int)
    cols = []
    for alpha in all_idx:
        col = np.ones(len(x), dtype=float)
        for j, a in enumerate(alpha):
            if a:
                col *= P[a][:, j]
        cols.append(col)
    Z_all = np.column_stack(cols)
    n = len(y)
    y_mean = float(np.mean(y))
    y_c = y - y_mean
    Z_mean_all = np.mean(Z_all, axis=0)
    Z_c_all = Z_all - Z_mean_all[None, :]
    G_all = Z_c_all.T @ Z_c_all
    Zty_all = Z_c_all.T @ y_c

    best_est = y_mean
    best_press = float(np.mean((y_c / (1.0 - 1.0 / n)) ** 2))
    for p in deg_ladder:
        mp = int(np.sum(degs <= p))
        if mp == 0 or mp >= n - 10:
            continue
        est, press = _press_ridge_gram(
            Z_c_all[:, :mp], Z_mean_all[:mp], G_all[:mp, :mp], Zty_all[:mp],
            y_c, y_mean, np.ones(mp, dtype=float))
        if press < best_press:
            best_press = press
            best_est = est
    return float(best_est)


def qreg_ridge(f, d: int, budget: int, seed: int, basis: str = 'hc', pts_kind: str = 'dnb2') -> float:
    """Sobolev-weighted Ridge quasi-regression selecting smoothness s and lambda via exact PRESS."""
    x = _get_pts(pts_kind, d, budget, seed)
    y = np.asarray(f(x), dtype=float)
    Z, sob = build_basis(x, basis)
    y_mean = float(np.mean(y))
    y_c = y - y_mean
    Z_mean = np.mean(Z, axis=0)
    Z_c = Z - Z_mean[None, :]
    G_base = Z_c.T @ Z_c
    Zty_base = Z_c.T @ y_c
    best_est = y_mean
    best_press = float('inf')
    for s_exp in (0.0, 0.5, 1.0, 2.0, 3.0):
        w = np.power(sob, s_exp)
        est, press = _press_ridge_gram(Z_c, Z_mean, G_base, Zty_base, y_c, y_mean, w)
        if press < best_press:
            best_press = press
            best_est = est
    return float(best_est)


def _omp_fit(Z: np.ndarray, y: np.ndarray, max_k: int = 300) -> tuple[float, list[int], np.ndarray]:
    """Sparse OMP with exact incremental modified LOO-CV (PRESS / Blatman-Sudret 2011)."""
    n, m = Z.shape
    max_k = min(max_k, m, n // 3)
    # Normalize columns of Z (centered against constant 1) for correlation selection
    Z_mean = np.mean(Z, axis=0)
    Z_c = Z - Z_mean[None, :]
    col_norms = np.linalg.norm(Z_c, axis=0)
    col_norms = np.where(col_norms > 1e-14, col_norms, 1.0)
    Z_unit = Z_c / col_norms[None, :]

    Q = np.zeros((n, max_k + 1), dtype=float)
    Q[:, 0] = 1.0 / math.sqrt(n)
    r = y - np.mean(y)
    h = np.full(n, 1.0 / n, dtype=float)

    best_press = float(np.mean((r / (1.0 - h)) ** 2))
    best_k = 0
    selected = []
    used_mask = np.zeros(m, dtype=bool)
    stale = 0

    for k in range(1, max_k + 1):
        corr = np.abs(Z_unit.T @ r)
        corr[used_mask] = -1.0
        j_best = int(np.argmax(corr))
        if corr[j_best] <= 1e-14:
            break
        used_mask[j_best] = True
        v = Z[:, j_best].copy()
        # Twice modified Gram-Schmidt against Q[:, :k]
        for _ in range(2):
            proj = Q[:, :k].T @ v
            v -= Q[:, :k] @ proj
        vn = float(np.linalg.norm(v))
        if vn < 1e-10:
            continue
        q = v / vn
        h_new = h + q * q
        if float(np.max(h_new)) >= 0.96:
            break
        Q[:, len(selected) + 1] = q
        selected.append(j_best)
        r = r - float(q @ r) * q
        h = h_new
        k_cur = len(selected)
        # Blatman & Sudret (2011) modified LOO-CV with small-sample T-factor guard
        press_raw = float(np.mean((r / (1.0 - h)) ** 2))
        t_factor = 1.0 + float(k_cur) / max(n - k_cur - 1, 1)
        press = press_raw * t_factor
        if press < best_press * (1.0 - 1e-9):
            best_press = press
            best_k = k_cur
            stale = 0
        else:
            stale += 1
            if stale >= 40:
                break

    if best_k == 0:
        return float(np.mean(y)), [], np.array([], dtype=float)
    supp = selected[:best_k]
    A = np.column_stack([np.ones(n, dtype=float), Z[:, supp]])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), supp, coef


def qreg_omp(f, d: int, budget: int, seed: int, basis: str = 'hc', pts_kind: str = 'dnb2') -> float:
    x = _get_pts(pts_kind, d, budget, seed)
    y = np.asarray(f(x), dtype=float)
    Z, _ = build_basis(x, basis)
    est, _, _ = _omp_fit(Z, y, max_k=300)
    return float(est)


def qreg_omp_cf(f, d: int, budget: int, seed: int, basis: str = 'hc', n_folds: int = 4) -> float:
    """Cross-fitted sparse OMP control variates (Leluc, Portier & Segers 2021)."""
    x = qmc_points('dnb2', d, budget, seed)
    y = np.asarray(f(x), dtype=float)
    Z, _ = build_basis(x, basis)
    folds = np.arange(len(y)) % n_folds
    ests = []
    for k in range(n_folds):
        tr = folds != k
        te = folds == k
        c0, supp, coef = _omp_fit(Z[tr], y[tr], max_k=240)
        if not supp:
            ests.append(float(np.mean(y[te])))
        else:
            pred = coef[0] + Z[te][:, supp] @ coef[1:]
            ests.append(float(c0 + np.mean(y[te] - pred)))
    return float(np.mean(ests))
