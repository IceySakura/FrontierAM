"""Pre-registered public-only sweep for sfm-query-complexity v1 r1 strong human reference.

Strictly follows SELECTION.md & results/BASELINE_POLICY.md:
  - Published human SFM algorithms only (Wolfe 1976 / Fujishige 1980 / Fujishige-Isotani 2011 /
    Jegelka-Lin-Bilmes 2011 / Bach 2013 MNP; Lemarechal 1978 / Kiwiel 1990 Proximal Bundle;
    Lacoste-Julien & Jaggi 2015 Pairwise/Away-Step FW; Lovasz AdaGrad & Mirror Descent;
    CLSW 2017 / ALS 2020 Stochastic Coordinate; FMV 2011 Local Search).
  - Evaluates ONLY on samples (12) + public (24) = 36 instances x 2 solver seeds (NEVER touches data/private!).
  - Pure NumPy + stdlib (zero SciPy dependency).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tasks/sfm-query-complexity/versions/v1/generation'))
from sfm_core import FAMILIES, SFMOracle, score_100, smoothed_log_error  # noqa: E402


# ---------------------------------------------------------------------------
# Strict query-metered oracle wrapper (supports fast batched evaluation)
# ---------------------------------------------------------------------------

class BudgetExceeded(Exception):
    pass


class MeteredOracle:
    def __init__(self, ora: SFMOracle, budget: int):
        self._ora = ora
        self.n = ora.n
        self.budget = int(budget)
        self.used = 0
        self.best_val = float('inf')
        self.best_mask = np.zeros(self.n, dtype=np.bool_)

    def remaining(self) -> int:
        return self.budget - self.used

    def eval_one(self, mask: np.ndarray) -> float:
        if self.used >= self.budget:
            raise BudgetExceeded(f'exceeded budget {self.budget}')
        m = np.asarray(mask, dtype=np.bool_)
        val = float(self._ora.eval_mask(m))
        self.used += 1
        if val < self.best_val:
            self.best_val = val
            self.best_mask = m.copy()
        return val

    def eval_batch(self, masks: np.ndarray) -> np.ndarray:
        M = np.asarray(masks, dtype=np.bool_)
        if M.ndim == 1:
            return np.array([self.eval_one(M)], dtype=np.float64)
        b = M.shape[0]
        if b == 0:
            return np.zeros(0, dtype=np.float64)
        if self.used + b > self.budget:
            raise BudgetExceeded(f'exceeded budget {self.used} + {b} > {self.budget}')
        vals = self._ora.eval_batch(M)
        self.used += b
        j = int(np.argmin(vals))
        if float(vals[j]) < self.best_val:
            self.best_val = float(vals[j])
            self.best_mask = M[j].copy()
        return vals


# ---------------------------------------------------------------------------
# Shared published building blocks
# ---------------------------------------------------------------------------

def _mask_key(mask: np.ndarray) -> bytes:
    return np.packbits(mask, bitorder='little').tobytes()


def _cached_eval_one(oracle: MeteredOracle, mask: np.ndarray, cache: dict[bytes, float]) -> float | None:
    k = _mask_key(mask)
    if k in cache:
        return cache[k]
    if oracle.remaining() <= 0:
        return None
    v = oracle.eval_one(mask)
    cache[k] = v
    return v


def _edmonds_greedy_cached(
    oracle: MeteredOracle,
    order: np.ndarray,
    f_empty: float,
    f_all: float,
    cache: dict[bytes, float],
) -> np.ndarray | None:
    """Exact Edmonds greedy extreme base in B(f) using 1 single batched call for all uncached prefixes."""
    n = oracle.n
    prefixes_to_eval = []
    prefix_positions = []
    prefix_keys = []
    prefix_vals = np.empty(n - 1, dtype=np.float64)

    mask = np.zeros(n, dtype=np.bool_)
    for pos in range(n - 1):
        mask[order[pos]] = True
        k = _mask_key(mask)
        if k in cache:
            prefix_vals[pos] = cache[k]
        else:
            prefixes_to_eval.append(mask.copy())
            prefix_positions.append(pos)
            prefix_keys.append(k)

    need = len(prefixes_to_eval)
    if need > oracle.remaining():
        # Evaluate as many as budget permits for best-set tracking, then signal incomplete base
        if oracle.remaining() > 0 and need > 0:
            take = oracle.remaining()
            vals = oracle.eval_batch(np.asarray(prefixes_to_eval[:take], dtype=np.bool_))
            for k, v in zip(prefix_keys[:take], vals):
                cache[k] = float(v)
        return None

    if need > 0:
        vals = oracle.eval_batch(np.asarray(prefixes_to_eval, dtype=np.bool_))
        for pos, k, v in zip(prefix_positions, prefix_keys, vals):
            fv = float(v)
            cache[k] = fv
            prefix_vals[pos] = fv

    b = np.empty(n, dtype=np.float64)
    prev = f_empty
    for pos in range(n - 1):
        cur = prefix_vals[pos]
        b[order[pos]] = cur - prev
        prev = cur
    b[order[n - 1]] = f_all - prev
    return b


def _wolfe_min_norm_affine(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = S.shape[1]
    if m == 1:
        return S[:, 0].copy(), np.array([1.0], dtype=np.float64)
    _, R = np.linalg.qr(S, mode='reduced')
    ones = np.ones(m, dtype=np.float64)
    diag = np.abs(np.diag(R))
    if diag.min() > 1e-12 * max(1.0, float(diag.max())):
        z = np.linalg.solve(R.T, ones)
        sol = np.linalg.solve(R, z)
    else:
        _, sv, Vt = np.linalg.svd(S, full_matrices=False)
        thresh = 1e-12 * max(1.0, float(sv[0]))
        inv_sv2 = np.where(sv > thresh, 1.0 / (sv * sv), 0.0)
        sol = Vt.T @ (inv_sv2 * (Vt @ ones))
    denom = float(ones @ sol)
    alpha = np.full(m, 1.0 / m) if abs(denom) < 1e-15 else (sol / denom)
    return S @ alpha, alpha


def _polish_1opt(oracle: MeteredOracle, rng: np.random.Generator, cache: dict[bytes, float]) -> None:
    """Cached multi-pass greedy 1-opt coordinate descent on remaining budget."""
    n = oracle.n
    cur = oracle.best_mask.copy()
    cur_val = oracle.best_val
    while oracle.remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() <= 0:
                break
            cand = cur.copy()
            cand[i] = not cand[i]
            v = _cached_eval_one(oracle, cand, cache)
            if v is None:
                break
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
                improved = True
        if not improved:
            break


def _als_warm_order(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    f_empty: float,
    f_all: float,
    cache: dict[bytes, float],
    q_budget: int,
    step_scale: float = 0.45,
    block_k: int = 6,
) -> np.ndarray:
    n = oracle.n
    stop_rem = max(0, oracle.remaining() - q_budget)
    x_c = np.clip(0.5 + 1e-3 * rng.standard_normal(n), 0.0, 1.0)
    x_avg = np.zeros(n, dtype=np.float64)
    w_sum = 0.0
    g2 = np.full(n, 1e-8, dtype=np.float64)
    n_st = 0
    B = max(1, min(block_k, n - 1))

    while oracle.remaining() > stop_rem + B + 1:
        order = np.argsort(-x_c, kind='mergesort')
        start = int(rng.integers(0, n - B + 1))
        mask = np.zeros(n, dtype=np.bool_)
        to_eval = []
        to_keys = []
        slots = []
        if start > 0:
            mask[order[:start]] = True
            k0 = _mask_key(mask)
            if k0 not in cache:
                to_eval.append(mask.copy()); to_keys.append(k0); slots.append(-1)
        for j in range(start, start + B):
            mask[order[j]] = True
            if j < n - 1:
                kj = _mask_key(mask)
                if kj not in cache:
                    to_eval.append(mask.copy()); to_keys.append(kj); slots.append(j)
        if len(to_eval) > oracle.remaining() - stop_rem:
            break
        if to_eval:
            vals = oracle.eval_batch(np.asarray(to_eval, dtype=np.bool_))
            for kj, fv in zip(to_keys, vals):
                cache[kj] = float(fv)
        mask = np.zeros(n, dtype=np.bool_)
        if start > 0:
            mask[order[:start]] = True
            prev = cache[_mask_key(mask)]
        else:
            prev = f_empty
        for j in range(start, start + B):
            idx = order[j]
            mask[idx] = True
            cur = f_all if (j == n - 1) else cache[_mask_key(mask)]
            gi = cur - prev
            prev = cur
            n_st += 1
            g2[idx] += gi * gi
            x_c[idx] = float(np.clip(x_c[idx] - step_scale * gi / math.sqrt(g2[idx]), 0.0, 1.0))
        x_avg += float(n_st) * x_c
        w_sum += float(n_st)

    if w_sum > 0.0:
        return np.argsort(-(x_avg / w_sum), kind='mergesort')
    return rng.permutation(n)


def _local1_warm_order(
    oracle: MeteredOracle,
    rng: np.random.Generator,
    f_empty: float,
    cache: dict[bytes, float],
    q_budget: int,
) -> np.ndarray:
    n = oracle.n
    stop_rem = max(0, oracle.remaining() - q_budget)
    probs = [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75] * 3
    probe_masks = [rng.random(n) < p for p in probs]
    n_p = min(len(probe_masks), max(0, oracle.remaining() - stop_rem))
    best_loc = np.zeros(n, dtype=np.bool_)
    best_val = f_empty
    if n_p > 0:
        P = np.asarray(probe_masks[:n_p], dtype=np.bool_)
        vals = oracle.eval_batch(P)
        for m, v in zip(P, vals):
            fv = float(v)
            cache[_mask_key(m)] = fv
            if fv < best_val:
                best_val = fv
                best_loc = m.copy()
    if best_val >= f_empty - 1e-12 and oracle.remaining() > stop_rem:
        m = rng.random(n) < 0.5
        v = _cached_eval_one(oracle, m, cache)
        if v is not None:
            best_loc, best_val = m, v

    while oracle.remaining() > stop_rem:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() <= stop_rem:
                break
            cand = best_loc.copy()
            cand[i] = not cand[i]
            v = _cached_eval_one(oracle, cand, cache)
            if v is None:
                break
            if v < best_val - 1e-12:
                best_loc, best_val = cand, v
                improved = True
        if not improved:
            break

    in_idx = np.flatnonzero(best_loc)
    out_idx = np.flatnonzero(~best_loc)
    rng.shuffle(in_idx)
    rng.shuffle(out_idx)
    return np.concatenate([in_idx, out_idx])


# ---------------------------------------------------------------------------
# Published Human Solvers (Weak + Families A..F)
# ---------------------------------------------------------------------------

def solve_weak_randlocal(oracle: MeteredOracle, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    oracle.eval_one(np.zeros(n, dtype=np.bool_))
    if oracle.remaining() > 0:
        oracle.eval_one(np.ones(n, dtype=np.bool_))
    n_rand = min(n, oracle.remaining())
    probs = (0.20, 0.35, 0.50, 0.65, 0.80)
    if n_rand > 0:
        P = np.asarray([rng.random(n) < probs[k % 5] for k in range(n_rand)], dtype=np.bool_)
        oracle.eval_batch(P)
    cur = oracle.best_mask.copy()
    cur_val = oracle.best_val
    while oracle.remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if oracle.remaining() <= 0:
                break
            cand = cur.copy()
            cand[i] = not cand[i]
            val = oracle.eval_one(cand)
            if val < cur_val - 1e-12:
                cur, cur_val = cand, val
                improved = True
        if not improved and oracle.remaining() > 0:
            cur = rng.random(n) < float(rng.uniform(0.25, 0.75))
            cur_val = oracle.eval_one(cur)
    return oracle.best_mask


def solve_family_a_mnp(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    cache: dict[bytes, float] = {}
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = oracle.eval_one(z); cache[_mask_key(z)] = f_empty
    f_all = oracle.eval_one(o); cache[_mask_key(o)] = f_all

    init_mode = cfg['init']
    warm_frac = float(cfg.get('warm_frac', 0.0))
    polish_reserve = int(round(float(cfg.get('polish_frac', 0.0)) * n))

    if init_mode == 'rand':
        init_order = rng.permutation(n)
    elif init_mode == 'local1':
        q_w = min(int(round(warm_frac * n)), max(0, oracle.remaining() - polish_reserve - n))
        init_order = _local1_warm_order(oracle, rng, f_empty, cache, q_w) if q_w > 0 else rng.permutation(n)
    elif init_mode == 'als_warm':
        q_w = min(int(round(warm_frac * n)), max(0, oracle.remaining() - polish_reserve - n))
        init_order = _als_warm_order(oracle, rng, f_empty, f_all, cache, q_w) if q_w > 0 else rng.permutation(n)
    else:
        raise ValueError(init_mode)

    b0 = _edmonds_greedy_cached(oracle, init_order, f_empty, f_all, cache)
    if b0 is not None:
        S = b0[:, None].copy()
        w = np.array([1.0], dtype=np.float64)
        x = b0.copy()
        while oracle.remaining() >= polish_reserve + max(1, n // 2):
            order = np.argsort(x, kind='mergesort')
            q = _edmonds_greedy_cached(oracle, order, f_empty, f_all, cache)
            if q is None:
                break
            if oracle.remaining() > polish_reserve:
                _cached_eval_one(oracle, x < 0.0, cache)
            xx, xq = float(x @ x), float(x @ q)
            if xx - xq <= 1e-13 * max(1.0, xx):
                break
            S = np.column_stack([S, q])
            w = np.append(w, 0.0)
            for _minor in range(max(25, 2 * S.shape[1])):
                y, alpha = _wolfe_min_norm_affine(S)
                if np.all(alpha > 1e-13):
                    x = y
                    w = alpha / np.sum(alpha)
                    break
                neg = alpha <= 1e-13
                denom = w[neg] - alpha[neg]
                valid = denom > 1e-15
                if not np.any(valid):
                    w = np.maximum(alpha, 0.0)
                    w /= max(1e-15, float(np.sum(w)))
                    x = S @ w
                    break
                theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
                w = w + theta * (alpha - w)
                keep = w > 1e-13
                if not np.any(keep):
                    keep[int(np.argmax(w))] = True
                S = S[:, keep]
                w = w[keep]
                w /= float(np.sum(w))
                x = S @ w
        if oracle.remaining() > 0:
            _cached_eval_one(oracle, x < 0.0, cache)

    _polish_1opt(oracle, rng, cache)
    return oracle.best_mask


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = int(ind[cond][-1])
    theta = float(cssv[cond][-1]) / rho
    return np.maximum(v - theta, 0.0)


def _solve_bundle_dual(B_mat: np.ndarray, xc: np.ndarray, mu: float, n_iters: int = 80) -> np.ndarray:
    """Pure-NumPy FISTA solver for min_{lam in Delta_k} - (y^T x_opt + 0.5*mu*||x_opt - xc||^2)."""
    k = B_mat.shape[1]
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    # Lipschitz constant of gradient B^T clip(xc - B lam / mu, 0, 1) is <= ||B||_2^2 / mu
    G = B_mat.T @ B_mat
    L = max(1e-8, float(np.linalg.norm(G, ord=2)) / mu)
    step = 1.0 / L
    lam = np.full(k, 1.0 / k, dtype=np.float64)
    y_acc = lam.copy()
    t = 1.0
    for _ in range(n_iters):
        y_vec = B_mat @ y_acc
        x_opt = np.clip(xc - y_vec / mu, 0.0, 1.0)
        grad = -(B_mat.T @ x_opt)
        lam_next = _project_simplex(y_acc - step * grad)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y_acc = lam_next + ((t - 1.0) / t_next) * (lam_next - lam)
        if float(np.linalg.norm(lam_next - lam)) < 1e-10:
            lam = lam_next
            break
        lam = lam_next
        t = t_next
    return lam


def solve_family_b_bundle(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    cache: dict[bytes, float] = {}
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = oracle.eval_one(z); cache[_mask_key(z)] = f_empty
    f_all = oracle.eval_one(o); cache[_mask_key(o)] = f_all

    polish_reserve = int(round(float(cfg.get('polish_frac', 0.0)) * n))
    mu_scale = float(cfg['mu_scale'])
    xc = np.full(n, 0.5, dtype=np.float64)
    b0 = _edmonds_greedy_cached(oracle, rng.permutation(n), f_empty, f_all, cache)
    if b0 is None:
        return oracle.best_mask
    B_list = [b0]
    mu = max(1e-3, mu_scale * float(np.linalg.norm(b0)) / math.sqrt(n))

    while oracle.remaining() >= polish_reserve + max(1, n // 2):
        B_mat = np.column_stack(B_list)
        lam = _solve_bundle_dual(B_mat, xc, mu)
        y_dual = B_mat @ lam
        x_next = np.clip(xc - y_dual / mu, 0.0, 1.0)
        order = np.argsort(-x_next, kind='mergesort')
        b_new = _edmonds_greedy_cached(oracle, order, f_empty, f_all, cache)
        if b_new is None:
            break
        B_list.append(b_new)
        if oracle.remaining() > polish_reserve:
            _cached_eval_one(oracle, y_dual < 0.0, cache)
        f_xc = float(np.max(B_mat.T @ xc))
        f_xn = float(np.dot(b_new, x_next))
        if f_xn < f_xc - 0.1 * abs(f_xc - float(np.dot(y_dual, x_next))):
            xc = x_next

    _polish_1opt(oracle, rng, cache)
    return oracle.best_mask


def solve_family_c_fw(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    cache: dict[bytes, float] = {}
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = oracle.eval_one(z); cache[_mask_key(z)] = f_empty
    f_all = oracle.eval_one(o); cache[_mask_key(o)] = f_all

    variant = cfg['variant']
    polish_reserve = int(round(float(cfg.get('polish_frac', 0.0)) * n))
    b0 = _edmonds_greedy_cached(oracle, rng.permutation(n), f_empty, f_all, cache)
    if b0 is None:
        return oracle.best_mask
    atoms = [b0]
    alphas = [1.0]
    y = b0.copy()

    while oracle.remaining() >= polish_reserve + max(1, n // 2):
        order = np.argsort(y, kind='mergesort')
        s_fw = _edmonds_greedy_cached(oracle, order, f_empty, f_all, cache)
        if s_fw is None:
            break
        if oracle.remaining() > polish_reserve:
            _cached_eval_one(oracle, y < 0.0, cache)

        dots = [float(np.dot(y, at)) for at in atoms]
        away_idx = int(np.argmax(dots))
        v_away = atoms[away_idx]
        gap_fw = float(np.dot(y, y - s_fw))
        gap_aw = float(np.dot(y, v_away - y))

        if variant == 'pairwise':
            d = s_fw - v_away
            d_n2 = float(np.dot(d, d))
            gap = float(np.dot(y, v_away - s_fw))
            if d_n2 < 1e-14 or gap <= 1e-12:
                break
            gamma = max(0.0, min(alphas[away_idx], gap / d_n2))
            y = y + gamma * d
            alphas[away_idx] -= gamma
            atoms.append(s_fw); alphas.append(gamma)
        else:
            # Away-step Frank-Wolfe
            if gap_fw >= gap_aw or len(atoms) == 1:
                d = s_fw - y
                d_n2 = float(np.dot(d, d))
                if d_n2 < 1e-14 or gap_fw <= 1e-12:
                    break
                gamma = max(0.0, min(1.0, gap_fw / d_n2))
                y = y + gamma * d
                alphas = [(1.0 - gamma) * al for al in alphas]
                atoms.append(s_fw); alphas.append(gamma)
            else:
                d = y - v_away
                d_n2 = float(np.dot(d, d))
                a_max = alphas[away_idx] / max(1e-15, 1.0 - alphas[away_idx])
                if d_n2 < 1e-14 or gap_aw <= 1e-12:
                    break
                gamma = max(0.0, min(a_max, gap_aw / d_n2))
                y = y + gamma * d
                alphas = [(1.0 + gamma) * al for al in alphas]
                alphas[away_idx] -= gamma

        na, nal = [], []
        for at, al in zip(atoms, alphas):
            if al > 1e-13:
                na.append(at); nal.append(al)
        tot = sum(nal)
        atoms = na
        alphas = [al / tot for al in nal]

    _polish_1opt(oracle, rng, cache)
    return oracle.best_mask


def solve_family_d_subgrad(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    cache: dict[bytes, float] = {}
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = oracle.eval_one(z); cache[_mask_key(z)] = f_empty
    f_all = oracle.eval_one(o); cache[_mask_key(o)] = f_all

    method = cfg['method']
    step = float(cfg['step'])
    x = np.clip(0.5 + 1e-4 * rng.standard_normal(n), 0.01, 0.99)
    x_avg = np.zeros(n, dtype=np.float64)
    g2 = np.full(n, 1e-8, dtype=np.float64)
    t = 0

    while oracle.remaining() >= n - 1:
        order = np.argsort(-x, kind='mergesort')
        g = _edmonds_greedy_cached(oracle, order, f_empty, f_all, cache)
        if g is None:
            break
        t += 1
        if method == 'adagrad':
            g2 += g * g
            x = np.clip(x - step * g / np.sqrt(g2), 0.0, 1.0)
        else:
            # Entropic mirror descent on [0, 1]^n (binary logistic / Fermi-Dirac mirror map)
            gn = max(1e-8, float(np.linalg.norm(g)) / math.sqrt(n))
            eta = step / (gn * math.sqrt(t))
            logit = np.log(np.clip(x, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - x, 1e-6, 1.0 - 1e-6)) - eta * g
            logit = np.clip(logit, -20.0, 20.0)
            x = 1.0 / (1.0 + np.exp(-logit))
        x_avg += x

    if t > 0 and oracle.remaining() > 0:
        order = np.argsort(-(x_avg / t), kind='mergesort')
        _edmonds_greedy_cached(oracle, order, f_empty, f_all, cache)
    _polish_1opt(oracle, rng, cache)
    return oracle.best_mask


def solve_family_e_als(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    cache: dict[bytes, float] = {}
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    f_empty = oracle.eval_one(z); cache[_mask_key(z)] = f_empty
    f_all = oracle.eval_one(o); cache[_mask_key(o)] = f_all

    reserve = min(int(1.2 * n), max(n, oracle.budget // 5))
    q_coord = max(0, oracle.remaining() - reserve)
    avg_order = _als_warm_order(
        oracle, rng, f_empty, f_all, cache, q_coord,
        step_scale=float(cfg['step']), block_k=int(cfg['block_k']),
    )
    if oracle.remaining() > 0:
        _edmonds_greedy_cached(oracle, avg_order, f_empty, f_all, cache)
    _polish_1opt(oracle, rng, cache)
    return oracle.best_mask


def solve_family_f_local(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = oracle.n
    cache: dict[bytes, float] = {}
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    oracle.eval_one(z); cache[_mask_key(z)] = oracle.best_val
    if oracle.remaining() > 0:
        v1 = oracle.eval_one(o); cache[_mask_key(o)] = v1

    n_probes = min(int(cfg['n_probes']), oracle.remaining())
    probs = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
    if n_probes > 0:
        P = np.asarray([rng.random(n) < probs[k % len(probs)] for k in range(n_probes)], dtype=np.bool_)
        vals = oracle.eval_batch(P)
        for m, v in zip(P, vals):
            cache[_mask_key(m)] = float(v)

    while oracle.remaining() > 0:
        cur = oracle.best_mask.copy()
        cur_val = oracle.best_val
        improved = True
        while improved and oracle.remaining() > 0:
            improved = False
            for i in rng.permutation(n):
                if oracle.remaining() <= 0:
                    break
                cand = cur.copy()
                cand[i] = not cand[i]
                v = _cached_eval_one(oracle, cand, cache)
                if v is None:
                    break
                if v < cur_val - 1e-12:
                    cur, cur_val = cand, v
                    improved = True
        if oracle.remaining() > 0:
            cur = rng.random(n) < float(rng.uniform(0.25, 0.75))
            v = _cached_eval_one(oracle, cur, cache)
            if v is None:
                break
            # Local search from fresh restart
            cur_val = v
            while oracle.remaining() > 0:
                imp2 = False
                for i in rng.permutation(n):
                    if oracle.remaining() <= 0:
                        break
                    cand = cur.copy()
                    cand[i] = not cand[i]
                    v2 = _cached_eval_one(oracle, cand, cache)
                    if v2 is None:
                        break
                    if v2 < cur_val - 1e-12:
                        cur, cur_val = cand, v2
                        imp2 = True
                if not imp2:
                    break
    return oracle.best_mask


def run_solver_cfg(oracle: MeteredOracle, seed: int, cfg: dict) -> np.ndarray:
    f = cfg['family']
    if f == 'weak_randlocal':
        return solve_weak_randlocal(oracle, seed)
    if f == 'A_mnp':
        return solve_family_a_mnp(oracle, seed, cfg)
    if f == 'B_bundle':
        return solve_family_b_bundle(oracle, seed, cfg)
    if f == 'C_fw':
        return solve_family_c_fw(oracle, seed, cfg)
    if f == 'D_subgrad':
        return solve_family_d_subgrad(oracle, seed, cfg)
    if f == 'E_als':
        return solve_family_e_als(oracle, seed, cfg)
    if f == 'F_local':
        return solve_family_f_local(oracle, seed, cfg)
    raise ValueError(f)


# ---------------------------------------------------------------------------
# Parallel evaluation over the 36 public instances (samples 12 + public 24)
# ---------------------------------------------------------------------------

_INSTS: list[tuple[dict, SFMOracle]] = []
SWEEP_SEEDS = (101, 202)


def _init_worker(specs: list[dict]) -> None:
    global _INSTS
    _INSTS = [(sp, SFMOracle(sp)) for sp in specs]


def _eval_cfg(cfg: dict) -> dict:
    t0 = time.perf_counter()
    cell = defaultdict(list)
    pub = defaultdict(list)
    max_s = 0.0
    budget_mult = int(cfg.get('budget_mult', 1))

    for sp, ora in _INSTS:
        Q = int(sp['budget']) * budget_mult
        f_star = float(sp['f_star'])
        for sd in SWEEP_SEEDS:
            ts = time.perf_counter()
            m_ora = MeteredOracle(ora, Q)
            out_mask = run_solver_cfg(m_ora, sd + sp['n'] * 17, cfg)
            assert m_ora.used <= Q
            f_hat = float(ora.eval_mask(out_mask))
            dt = time.perf_counter() - ts
            if dt > max_s:
                max_s = dt
            err = smoothed_log_error(f_hat, f_star)
            cell[(sp['family'], sp['regime'])].append(err)
            if sp['split'] == 'public':
                pub[(sp['family'], sp['regime'])].append(err)

    fams = {}
    for fam in FAMILIES:
        rt = float(np.mean(cell[(fam, 'tight')]))
        rm = float(np.mean(cell[(fam, 'moderate')]))
        fams[fam] = {'tight': rt, 'moderate': rm, 'mean': 0.5 * (rt + rm)}
    e36 = float(np.mean([fams[fam]['mean'] for fam in FAMILIES]))
    epub = float(np.mean([0.5 * (np.mean(pub[(fam, 'tight')]) + np.mean(pub[(fam, 'moderate')])) for fam in FAMILIES]))
    e_tight = float(np.mean([fams[fam]['tight'] for fam in FAMILIES]))
    e_mod = float(np.mean([fams[fam]['moderate'] for fam in FAMILIES]))
    return {
        'cfg': cfg,
        'E_36': e36,
        'E_pub24': epub,
        'tight': e_tight,
        'moderate': e_mod,
        'families': fams,
        'max_case_s': round(max_s, 4),
        'wall_s': round(time.perf_counter() - t0, 2),
    }


def build_grid() -> list[dict]:
    grid: list[dict] = [{'family': 'weak_randlocal'}]
    # Family A: Fujishige-Wolfe MNP (21 configs)
    for pf in (0.0, 0.5, 1.0):
        grid.append({'family': 'A_mnp', 'init': 'rand', 'polish_frac': pf})
    for wf in (0.6, 1.0, 1.5):
        for pf in (0.0, 0.5, 1.0):
            grid.append({'family': 'A_mnp', 'init': 'local1', 'warm_frac': wf, 'polish_frac': pf})
    for wf in (1.0, 1.5, 2.0):
        for pf in (0.0, 0.5, 1.0):
            grid.append({'family': 'A_mnp', 'init': 'als_warm', 'warm_frac': wf, 'polish_frac': pf})
    # Family B: Proximal Bundle (8 configs)
    for mu in (0.25, 0.5, 1.0, 2.0):
        for pf in (0.0, 1.0):
            grid.append({'family': 'B_bundle', 'mu_scale': mu, 'polish_frac': pf})
    # Family C: Pairwise / Away-Step FW (4 configs)
    for var in ('pairwise', 'away'):
        for pf in (0.0, 1.0):
            grid.append({'family': 'C_fw', 'variant': var, 'polish_frac': pf})
    # Family D: Lovasz AdaGrad & Mirror Descent (6 configs)
    for st in (0.35, 0.55, 0.85):
        grid.append({'family': 'D_subgrad', 'method': 'adagrad', 'step': st})
    for st in (0.5, 1.0, 2.0):
        grid.append({'family': 'D_subgrad', 'method': 'mirror', 'step': st})
    # Family E: CLSW17 / ALS20 Stochastic Coordinate (9 configs)
    for bk in (4, 8, 12):
        for st in (0.35, 0.50, 0.70):
            grid.append({'family': 'E_als', 'block_k': bk, 'step': st})
    # Family F: FMV11 Multi-Start Local Search (2 configs)
    for np_ in (20, 40):
        grid.append({'family': 'F_local', 'n_probes': np_})
    return grid


def main() -> None:
    data_dir = ROOT / 'tasks/sfm-query-complexity/versions/v1/data'
    specs = (
        json.loads((data_dir / 'samples/instances.json').read_text())['instances']
        + json.loads((data_dir / 'public/instances.json').read_text())['instances']
    )
    assert len(specs) == 36, f'expected 36 public instances, got {len(specs)}'
    # Assert strictly ZERO private instances touched!
    assert all(sp['split'] in ('samples', 'public') for sp in specs)

    grid = build_grid()
    assert len(grid) == 51, len(grid)  # 1 weak + 50 strong candidates

    t0 = time.perf_counter()
    workers = int(os.environ.get('SWEEP_WORKERS', '4'))
    print(f'Sweeping {len(grid)} configs across 36 public instances x {len(SWEEP_SEEDS)} seeds ({workers} workers)...', flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(specs,)) as pool:
        results = list(pool.map(_eval_cfg, grid))

    weak = next(r for r in results if r['cfg']['family'] == 'weak_randlocal')
    cands = [r for r in results if r['cfg']['family'] != 'weak_randlocal']
    ranked = sorted(cands, key=lambda r: r['E_36'])

    # Pre-registered Budget-Indexed Portfolio (best tight Q<=8n + best moderate Q>8n)
    best_tight = min(cands, key=lambda r: r['tight'])
    best_mod = min(cands, key=lambda r: r['moderate'])
    portfolio_fams = {}
    for fam in FAMILIES:
        rt = best_tight['families'][fam]['tight']
        rm = best_mod['families'][fam]['moderate']
        portfolio_fams[fam] = {'tight': rt, 'moderate': rm, 'mean': 0.5 * (rt + rm)}
    portfolio_e36 = float(np.mean([portfolio_fams[fam]['mean'] for fam in FAMILIES]))
    portfolio_max_s = max(best_tight['max_case_s'], best_mod['max_case_s'])
    portfolio = {
        'cfg': {'family': 'BudgetIndexedPortfolio', 'tight_cfg': best_tight['cfg'], 'mod_cfg': best_mod['cfg']},
        'E_36': portfolio_e36,
        'tight': best_tight['tight'],
        'moderate': best_mod['moderate'],
        'families': portfolio_fams,
        'max_case_s': portfolio_max_s,
    }

    # Ideal headroom yardsticks (2x and 3x query budget using best moderate MNP)
    yard_cfgs = [
        {**best_mod['cfg'], 'budget_mult': 2},
        {**best_mod['cfg'], 'budget_mult': 3},
    ]
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker, initargs=(specs,)) as pool:
        yards = list(pool.map(_eval_cfg, yard_cfgs))

    U = weak['E_36']
    winner = portfolio if portfolio['E_36'] < ranked[0]['E_36'] else ranked[0]
    W = winner['E_36']

    print(f'\nSweep done in {time.perf_counter() - t0:.1f}s.')
    print(f"Weak-RandLocal (0 pt): E_36={U:.4f} (pub24={weak['E_pub24']:.4f}, tight={weak['tight']:.4f}, mod={weak['moderate']:.4f}, max={weak['max_case_s']}s)")

    print('\nTop 12 single fixed configs:')
    for i, r in enumerate(ranked[:12], 1):
        print(f"  {i:2d}. E_36={r['E_36']:.4f} (pub24={r['E_pub24']:.4f}, tight={r['tight']:.4f}, mod={r['moderate']:.4f}, max={r['max_case_s']}s) | {r['cfg']}")

    print('\nBest per published family:')
    for ftype in ('A_mnp', 'B_bundle', 'C_fw', 'D_subgrad', 'E_als', 'F_local'):
        b = next(r for r in ranked if r['cfg']['family'] == ftype)
        print(f"  {ftype:10s}: E_36={b['E_36']:.4f} (tight={b['tight']:.4f}, mod={b['moderate']:.4f}, max={b['max_case_s']}s) | {b['cfg']}")

    print(f"\nBest tight (Q<=8n):    tight={best_tight['tight']:.4f} | {best_tight['cfg']}")
    print(f"Best moderate (Q>8n):  mod  ={best_mod['moderate']:.4f} | {best_mod['cfg']}")
    print(f"Budget-Indexed Portfolio: E_36={portfolio['E_36']:.4f} (tight={portfolio['tight']:.4f}, mod={portfolio['moderate']:.4f}, max={portfolio['max_case_s']}s)")
    print(f"\nSELECTED STRONG REFERENCE (50 pt): E_36={W:.4f} | {winner['cfg']}")
    print('  Per-family E_36:', {f: round(winner['families'][f]['mean'], 4) for f in FAMILIES})

    for mult, yres in zip((2, 3), yards):
        sc = score_100(yres['E_36'], U, W)
        print(f"Ceiling-{mult}xBudget-MNP: E_36={yres['E_36']:.4f} (tight={yres['tight']:.4f}, mod={yres['moderate']:.4f}) -> {sc:.1f} / 100")

    out_path = Path(__file__).resolve().parent / 'sweep_results_public.json'
    out_path.write_text(json.dumps({
        'weak': weak,
        'winner': winner,
        'portfolio': portfolio,
        'ranked': ranked,
        'yardsticks': {'2x': yards[0], '3x': yards[1]},
    }, indent=1) + '\n')
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
