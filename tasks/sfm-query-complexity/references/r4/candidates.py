#!/usr/bin/env python3
"""Pre-registered candidate algorithms for sfm-query-complexity v4 (r4).

Implements the exact 36 configurations specified in SELECTION.md (18 CJK14 / Fujishige-Wolfe
configurations + 18 ALS20 configurations) plus the unchanged r1/weak anchor.

Completely self-contained (Python stdlib + NumPy only). Works identically with either an
in-process SFMOracle wrapper (for sweeping) or a stdin/stdout JSON-lines protocol session.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
from typing import Any, Callable

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np


# ---------------------------------------------------------------------------
# Bitmask utilities & strict budget-enforcing OracleSession
# ---------------------------------------------------------------------------

def pack_masks_b64(masks: np.ndarray) -> str:
    arr = np.asarray(masks, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr[None, :]
    packed = np.packbits(arr, axis=-1, bitorder='little')
    return base64.b64encode(np.ascontiguousarray(packed, dtype=np.uint8).tobytes()).decode('ascii')


def mask_key(mask: np.ndarray) -> bytes:
    return np.packbits(mask, bitorder='little').tobytes()


class OracleSession:
    """Strict budget-enforcing value-oracle session with exact bitmask caching."""

    def __init__(self, n: int, budget: int, raw_eval_fn: Callable[[np.ndarray], np.ndarray]):
        self.n = int(n)
        self.budget = int(budget)
        self._raw_eval_fn = raw_eval_fn
        self.used = 0
        self.best_val = float('inf')
        self.best_mask = np.zeros(self.n, dtype=np.bool_)
        self.cache: dict[bytes, float] = {}

    def remaining(self) -> int:
        return self.budget - self.used

    def eval_batch_raw(self, masks: np.ndarray) -> np.ndarray:
        M = np.asarray(masks, dtype=np.bool_)
        if M.ndim == 1:
            M = M[None, :]
        b = int(M.shape[0])
        if b == 0:
            return np.zeros(0, dtype=np.float64)
        if self.used + b > self.budget:
            raise RuntimeError(f'budget exceeded: {self.used} + {b} > {self.budget}')
        vals = np.asarray(self._raw_eval_fn(M), dtype=np.float64)
        if vals.shape != (b,):
            raise RuntimeError(f'oracle returned shape {vals.shape}, expected ({b},)')
        self.used += b
        j = int(np.argmin(vals))
        vj = float(vals[j])
        if vj < self.best_val:
            self.best_val = vj
            self.best_mask = M[j].copy()
        return vals

    def cached_eval_one(self, mask: np.ndarray, reserve: int = 0) -> float | None:
        k = mask_key(mask)
        if k in self.cache:
            return self.cache[k]
        if self.remaining() <= reserve:
            return None
        v = float(self.eval_batch_raw(mask[None, :])[0])
        self.cache[k] = v
        return v

    def cached_eval_batch(
        self,
        masks: np.ndarray,
        max_new: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        M = np.asarray(masks, dtype=np.bool_)
        if M.ndim == 1:
            M = M[None, :]
        B = int(M.shape[0])
        vals = np.full(B, np.nan, dtype=np.float64)
        done = np.zeros(B, dtype=np.bool_)
        if B == 0:
            return vals, done

        cap = self.remaining() if max_new is None else min(self.remaining(), max(0, int(max_new)))
        to_eval_masks: list[np.ndarray] = []
        to_eval_keys: list[bytes] = []
        pending_map: dict[bytes, list[int]] = {}

        for idx in range(B):
            m = M[idx]
            k = mask_key(m)
            if k in self.cache:
                vals[idx] = self.cache[k]
                done[idx] = True
            elif k in pending_map:
                pending_map[k].append(idx)
            elif len(to_eval_masks) < cap:
                pending_map[k] = [idx]
                to_eval_masks.append(m.copy())
                to_eval_keys.append(k)

        if to_eval_masks:
            res = self.eval_batch_raw(np.asarray(to_eval_masks, dtype=np.bool_))
            for k, v in zip(to_eval_keys, res):
                fv = float(v)
                self.cache[k] = fv
                for idx in pending_map[k]:
                    vals[idx] = fv
                    done[idx] = True

        return vals, done


def _init_endpoints(sess: OracleSession) -> tuple[float, float] | None:
    n = sess.n
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    if sess.budget < 2:
        if sess.budget == 1:
            sess.eval_batch_raw(z[None, :])
        return None
    v01 = sess.eval_batch_raw(np.vstack([z, o]))
    f_empty = float(v01[0])
    f_all = float(v01[1])
    sess.cache[mask_key(z)] = f_empty
    sess.cache[mask_key(o)] = f_all
    return f_empty, f_all


# ---------------------------------------------------------------------------
# Weak anchor (exact r1/weak)
# ---------------------------------------------------------------------------

def run_anchor_r1_weak(sess: OracleSession) -> None:
    n = sess.n
    budget = sess.budget
    rng = np.random.default_rng(101 + n * 17 + budget * 3)

    if budget >= 2:
        sess.eval_batch_raw(np.vstack([np.zeros(n, dtype=np.bool_), np.ones(n, dtype=np.bool_)]))
    elif budget == 1:
        sess.eval_batch_raw(np.zeros((1, n), dtype=np.bool_))

    n_rand = min(n, sess.remaining())
    probs = (0.20, 0.35, 0.50, 0.65, 0.80)
    if n_rand > 0:
        P = np.asarray([rng.random(n) < probs[k % 5] for k in range(n_rand)], dtype=np.bool_)
        sess.eval_batch_raw(P)

    cur = sess.best_mask.copy()
    cur_val = sess.best_val
    while sess.remaining() > 0:
        improved = False
        for idx in rng.permutation(n):
            if sess.remaining() <= 0:
                break
            cand = cur.copy()
            cand[int(idx)] = not cand[int(idx)]
            val = float(sess.eval_batch_raw(cand[None, :])[0])
            if val < cur_val - 1e-12:
                cur, cur_val = cand, val
                improved = True
        if not improved and sess.remaining() > 0:
            cur = rng.random(n) < float(rng.uniform(0.25, 0.75))
            cur_val = float(sess.eval_batch_raw(cur[None, :])[0])


# ---------------------------------------------------------------------------
# Candidate Paper A: CJK14 (Fujishige-Wolfe MNP + Fujishige level-set rounding)
# ---------------------------------------------------------------------------

def _wolfe_min_norm_affine(S: np.ndarray, rank_tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Rank-safe QR + Gram eigendecomposition minimum-norm point in aff(S)."""
    d, m = S.shape
    if m == 1:
        return S[:, 0].copy(), np.array([1.0], dtype=np.float64)
    ones = np.ones(m, dtype=np.float64)
    if m <= d:
        _, R = np.linalg.qr(S, mode='reduced')
        diag = np.abs(np.diag(R))
        if diag.min() > rank_tol * max(1.0, float(diag.max())):
            z = np.linalg.solve(R.T, ones)
            sol = np.linalg.solve(R, z)
            denom = float(ones @ sol)
            if abs(denom) > 1e-15:
                alpha = sol / denom
                return S @ alpha, alpha

    G = S.T @ S
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    max_ev = max(1.0, float(eigvals[-1])) if eigvals.size > 0 else 1.0
    thresh = rank_tol * max_ev

    null_mask = eigvals <= thresh
    if np.any(null_mask):
        V0 = eigvecs[:, null_mask]
        proj = V0 @ (V0.T @ ones)
        denom0 = float(ones @ proj)
        if abs(denom0) > 1e-12:
            alpha = proj / denom0
            return S @ alpha, alpha

    pos_mask = eigvals > thresh
    if not np.any(pos_mask):
        alpha = np.full(m, 1.0 / m, dtype=np.float64)
        return S @ alpha, alpha
    Vp = eigvecs[:, pos_mask]
    sol = Vp @ ((Vp.T @ ones) / eigvals[pos_mask])
    denom = float(ones @ sol)
    alpha = np.full(m, 1.0 / m, dtype=np.float64) if abs(denom) < 1e-15 else (sol / denom)
    return S @ alpha, alpha


def _wolfe_minor_loop(
    S: np.ndarray,
    w: np.ndarray,
    alpha_tol: float,
    rank_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wolfe minor-cycle active-set projection onto conv(S)."""
    x = S @ w
    for _ in range(max(40, 4 * S.shape[1])):
        y, alpha = _wolfe_min_norm_affine(S, rank_tol=rank_tol)
        if np.all(alpha > alpha_tol):
            w = alpha / float(np.sum(alpha))
            x = S @ w
            break
        neg = alpha <= alpha_tol
        denom = w[neg] - alpha[neg]
        valid = denom > 1e-15
        if not np.any(valid):
            w = np.maximum(alpha, 0.0)
            sw = float(np.sum(w))
            w = (w / sw) if sw > 1e-15 else np.full(S.shape[1], 1.0 / S.shape[1], dtype=np.float64)
            x = S @ w
            break
        theta = max(0.0, min(1.0, float(np.min(w[neg][valid] / denom[valid]))))
        w = w + theta * (alpha - w)
        keep = w > alpha_tol
        if not np.any(keep):
            keep[int(np.argmax(w))] = True
        S = S[:, keep]
        w = w[keep]
        w /= float(np.sum(w))
        x = S @ w
    return S, w, x


def _solve_wolfe_qp_full(
    B: np.ndarray,
    warm_w: np.ndarray | None,
    major_tol: float,
    alpha_tol: float,
    rank_tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-history Wolfe active-set QP: min_{w in Delta_K} 0.5 * ||B w||_2^2."""
    _n, K = B.shape
    if K == 1:
        return B[:, 0].copy(), np.array([1.0], dtype=np.float64)

    if warm_w is not None and len(warm_w) == K:
        keep = np.flatnonzero(warm_w > alpha_tol)
        if keep.size > 0:
            corral = [int(i) for i in keep]
            wc = warm_w[keep].astype(np.float64, copy=True)
            wc /= float(np.sum(wc))
        else:
            j0 = int(np.argmin(np.einsum('ij,ij->j', B, B)))
            corral = [j0]
            wc = np.array([1.0], dtype=np.float64)
    else:
        j0 = int(np.argmin(np.einsum('ij,ij->j', B, B)))
        corral = [j0]
        wc = np.array([1.0], dtype=np.float64)

    def _minor_idx(corral_loc: list[int], wc_loc: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
        x_loc = B[:, corral_loc] @ wc_loc
        for _ in range(max(40, 4 * len(corral_loc))):
            S = B[:, corral_loc]
            _y, alpha = _wolfe_min_norm_affine(S, rank_tol=rank_tol)
            if np.all(alpha > alpha_tol):
                wc_loc = alpha / float(np.sum(alpha))
                x_loc = S @ wc_loc
                break
            neg = alpha <= alpha_tol
            denom = wc_loc[neg] - alpha[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                wc_loc = np.maximum(alpha, 0.0)
                sw = float(np.sum(wc_loc))
                wc_loc = (wc_loc / sw) if sw > 1e-15 else np.full(len(corral_loc), 1.0 / len(corral_loc))
                x_loc = S @ wc_loc
                break
            theta = max(0.0, min(1.0, float(np.min(wc_loc[neg][valid] / denom[valid]))))
            wc_loc = wc_loc + theta * (alpha - wc_loc)
            keep_m = wc_loc > alpha_tol
            if not np.any(keep_m):
                keep_m[int(np.argmax(wc_loc))] = True
            corral_loc = [corral_loc[i] for i in range(len(corral_loc)) if keep_m[i]]
            wc_loc = wc_loc[keep_m]
            wc_loc /= float(np.sum(wc_loc))
            x_loc = B[:, corral_loc] @ wc_loc
        return corral_loc, wc_loc, x_loc

    x = B[:, corral] @ wc
    if len(corral) > 1:
        corral, wc, x = _minor_idx(corral, wc)

    for _ in range(max(120, 8 * K)):
        dots = B.T @ x
        j_best = int(np.argmin(dots))
        x_norm2 = float(x @ x)
        if x_norm2 - float(dots[j_best]) <= major_tol * max(1.0, x_norm2):
            break
        if j_best in corral:
            q = B[:, j_best]
            dvec = q - x
            d2 = float(dvec @ dvec)
            if d2 <= 1e-24:
                break
            step = max(0.0, min(1.0, float(-x @ dvec) / d2))
            if step <= 1e-14:
                break
            wc = (1.0 - step) * wc
            wc[corral.index(j_best)] += step
            wc /= float(np.sum(wc))
            x = B[:, corral] @ wc
            continue

        corral.append(j_best)
        wc = np.append(wc, 0.0)
        corral_new, wc_new, x_new = _minor_idx(corral, wc)
        if float(x_new @ x_new) > x_norm2 + 1e-10 * max(1.0, x_norm2):
            corral.pop()
            wc = wc[:-1]
            q = B[:, j_best]
            dvec = q - x
            d2 = float(dvec @ dvec)
            if d2 > 1e-24:
                step = max(0.0, min(1.0, float(-x @ dvec) / d2))
                if step > 1e-14:
                    corral.append(j_best)
                    wc = np.append((1.0 - step) * wc, step)
                    wc /= float(np.sum(wc))
                    x = B[:, corral] @ wc
            break
        corral, wc, x = corral_new, wc_new, x_new

    w_full = np.zeros(K, dtype=np.float64)
    w_full[corral] = wc
    w_full /= float(np.sum(w_full))
    return B @ w_full, w_full


def _edmonds_greedy_cached(
    sess: OracleSession,
    order: np.ndarray,
    f_empty: float,
    f_all: float,
    reserve: int = 0,
) -> np.ndarray | None:
    """Cached batched Edmonds greedy chain preserving `reserve` queries."""
    n = sess.n
    prefixes_to_eval: list[np.ndarray] = []
    prefix_positions: list[int] = []
    prefix_keys: list[bytes] = []
    prefix_vals = np.empty(n - 1, dtype=np.float64)

    mask = np.zeros(n, dtype=np.bool_)
    cache = sess.cache
    for pos in range(n - 1):
        mask[order[pos]] = True
        k = mask_key(mask)
        if k in cache:
            prefix_vals[pos] = cache[k]
        else:
            prefixes_to_eval.append(mask.copy())
            prefix_positions.append(pos)
            prefix_keys.append(k)

    need = len(prefixes_to_eval)
    if need > sess.remaining() - reserve:
        return None

    if need > 0:
        vals = sess.eval_batch_raw(np.asarray(prefixes_to_eval, dtype=np.bool_))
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


def _fujishige_level_set_rounding(
    sess: OracleSession,
    x: np.ndarray,
    ls_mode: str,
) -> None:
    """Fujishige (1980) / CJK14 Theorem 5 level-set rounding along sorted iterate x."""
    if sess.remaining() <= 0:
        return
    n = sess.n
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    k0 = int(np.sum(xs < 0.0))

    def _prefix_mask(k: int) -> np.ndarray:
        mk = np.zeros(n, dtype=np.bool_)
        mk[order[:k]] = True
        return mk

    # Always evaluate exact Fujishige threshold {i : x_i < 0}
    if 1 <= k0 <= n - 1:
        sess.cached_eval_one(_prefix_mask(k0))
    if sess.remaining() <= 0:
        return

    # CJK14 Theorem 5 gap candidates: smallest k with x[k] >= 0 and x[k] - x[k-1] >= eps / n
    gap_ks: list[int] = []
    if 1 <= k0 <= n - 1:
        diffs = np.diff(xs)  # diffs[k-1] = xs[k] - xs[k-1] for k in 1..n-1
        pos_region = diffs[k0 - 1:]  # corresponds to k = k0, k0+1, ..., n-1 (xs[k] >= 0)
        if pos_region.size > 0:
            max_g = float(np.max(pos_region))
            if max_g > 0.0:
                for frac in (0.01, 0.03, 0.1, 0.25, 0.5, 0.8):
                    thr = frac * max_g
                    hits = np.flatnonzero(pos_region >= thr)
                    if hits.size > 0:
                        kk = int(k0 + hits[0])
                        if 1 <= kk <= n - 1 and kk not in gap_ks:
                            gap_ks.append(kk)

    if ls_mode == 'th':
        # Evaluate {x < 0} and expand strictly outward around k0
        ks_order: list[int] = []
        for d in range(1, n):
            for kk in (k0 - d, k0 + d):
                if 1 <= kk <= n - 1:
                    ks_order.append(kk)
            if len(ks_order) >= sess.remaining() + 16:
                break
        if ks_order:
            sess.cached_eval_batch(
                np.asarray([_prefix_mask(k) for k in ks_order], dtype=np.bool_),
                max_new=sess.remaining(),
            )
        return

    if ls_mode == 'gap':
        ks_order = list(gap_ks)
        seen = set(ks_order)
        for d in range(1, n):
            for kk in (k0 - d, k0 + d):
                if 1 <= kk <= n - 1 and kk not in seen:
                    seen.add(kk)
                    ks_order.append(kk)
            if len(ks_order) >= sess.remaining() + 16:
                break
        if ks_order:
            sess.cached_eval_batch(
                np.asarray([_prefix_mask(k) for k in ks_order], dtype=np.bool_),
                max_new=sess.remaining(),
            )
        return

    if ls_mode == 'cf':
        # Coarse-to-fine level-set rounding strictly along prefixes of argsort(x)
        coarse_set: set[int] = set(gap_ks)
        for delta in (-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16):
            kk = k0 + delta
            if 1 <= kk <= n - 1:
                coarse_set.add(kk)
        for qk in np.round(np.linspace(0.08 * n, 0.92 * n, 18)).astype(int):
            kk = int(max(1, min(n - 1, int(qk))))
            coarse_set.add(kk)
        coarse_ks = sorted(coarse_set, key=lambda k: abs(k - k0))
        coarse_cap = max(1, min(sess.remaining(), max(24, sess.remaining() // 2)))
        c_vals, c_done = sess.cached_eval_batch(
            np.asarray([_prefix_mask(k) for k in coarse_ks], dtype=np.bool_),
            max_new=coarse_cap,
        )
        if sess.remaining() <= 0 or not np.any(c_done):
            return
        valid_pos = np.flatnonzero(c_done)
        best_k = coarse_ks[int(valid_pos[int(np.argmin(c_vals[valid_pos]))])]
        fine_ks: list[int] = []
        for d in range(1, n):
            for kk in (best_k - d, best_k + d):
                if 1 <= kk <= n - 1 and kk not in coarse_set:
                    fine_ks.append(kk)
            if len(fine_ks) >= sess.remaining() + 16:
                break
        if fine_ks:
            sess.cached_eval_batch(
                np.asarray([_prefix_mask(k) for k in fine_ks], dtype=np.bool_),
                max_new=sess.remaining(),
            )
        return

    raise ValueError(f'unknown ls_mode {ls_mode!r}')


def run_cjk14(
    sess: OracleSession,
    corral_mode: str,
    init_rule: str,
    tol_mode: str,
    ls_reserve: int,
    ls_mode: str,
) -> None:
    """QR-stabilized Fujishige-Wolfe MNP + Fujishige level-set rounding (CJK14)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep

    if tol_mode == 'tight':
        major_tol, alpha_tol, rank_tol = 1e-12, 1e-13, 1e-12
    elif tol_mode == 'loose':
        major_tol, alpha_tol, rank_tol = 1e-9, 1e-10, 1e-10
    else:
        raise ValueError(f'unknown tol_mode {tol_mode!r}')

    reserve = min(int(ls_reserve), max(0, sess.remaining() - n))

    init_orders: list[np.ndarray] = []
    if init_rule == 'rand':
        init_orders.append(rng.permutation(n))
    elif init_rule == 'rand2':
        init_orders.append(rng.permutation(n))
        init_orders.append(rng.permutation(n))
    elif init_rule == 'sing':
        eye = np.eye(n, dtype=np.bool_)
        vals, done = sess.cached_eval_batch(eye, max_new=max(0, sess.remaining() - reserve))
        if np.all(done):
            init_orders.append(np.argsort(vals, kind='mergesort'))
        else:
            init_orders.append(rng.permutation(n))
    elif init_rule == 'mid':
        eye = np.eye(n, dtype=np.bool_)
        all_m = np.vstack([eye, ~eye])
        vals, done = sess.cached_eval_batch(all_m, max_new=max(0, sess.remaining() - reserve))
        if np.all(done):
            u_add = vals[:n] - f_empty
            u_rem = f_all - vals[n:]
            init_orders.append(np.argsort(u_add + u_rem, kind='mergesort'))
        else:
            init_orders.append(rng.permutation(n))
    else:
        raise ValueError(f'unknown init_rule {init_rule!r}')

    bases: list[np.ndarray] = []
    for ord0 in init_orders:
        b = _edmonds_greedy_cached(sess, ord0, f_empty, f_all, reserve=reserve)
        if b is None:
            break
        bases.append(b)

    if not bases:
        return

    if corral_mode == 'std':
        if len(bases) == 1:
            S = bases[0][:, None].copy()
            w = np.array([1.0], dtype=np.float64)
            x = bases[0].copy()
        else:
            S = np.column_stack(bases)
            w = np.full(len(bases), 1.0 / len(bases), dtype=np.float64)
            S, w, x = _wolfe_minor_loop(S, w, alpha_tol=alpha_tol, rank_tol=rank_tol)
    elif corral_mode == 'fh':
        B = np.column_stack(bases)
        x, w_full = _solve_wolfe_qp_full(B, None, major_tol=major_tol, alpha_tol=alpha_tol, rank_tol=rank_tol)
    else:
        raise ValueError(f'unknown corral_mode {corral_mode!r}')

    max_iters = max(40, 4 * (sess.budget // max(1, n)))
    for _ in range(max_iters):
        if sess.remaining() <= reserve:
            break
        order = np.argsort(x, kind='mergesort')
        q = _edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=reserve)
        if q is None:
            break

        # Exact Fujishige Theorem 3 threshold check (usually already cached as prefix of order)
        if sess.remaining() > reserve:
            sess.cached_eval_one(x < 0.0, reserve=reserve)

        xx = float(x @ x)
        xq = float(x @ q)
        if xx - xq <= major_tol * max(1.0, xx):
            break

        if corral_mode == 'std':
            if float(np.min(np.max(np.abs(S - q[:, None]), axis=0))) <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
                break
            S = np.column_stack([S, q])
            w = np.append(w, 0.0)
            S, w, x = _wolfe_minor_loop(S, w, alpha_tol=alpha_tol, rank_tol=rank_tol)
        else:
            if float(np.min(np.max(np.abs(B - q[:, None]), axis=0))) <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
                break
            bases.append(q)
            B = np.column_stack(bases)
            x, w_full = _solve_wolfe_qp_full(
                B, np.append(w_full, 0.0), major_tol=major_tol, alpha_tol=alpha_tol, rank_tol=rank_tol
            )

    _fujishige_level_set_rounding(sess, x, ls_mode=ls_mode)


# ---------------------------------------------------------------------------
# Candidate Paper B: ALS20 (Axelrod-Liu-Sidford SODA 2020, arXiv:1909.00171)
# Algorithm 1 (SFM) + Lemma 3.4 (Process / Sample) + Lemma 2.2 (Lovasz rounding)
# ---------------------------------------------------------------------------

def _consistent_perm(x: np.ndarray, tie_rank: np.ndarray) -> np.ndarray:
    """Descending consistent permutation of x with fixed tie-breaking by tie_rank.

    Guarantees that if y = x + d with supp(d) = S, then all elements outside S preserve
    their exact relative order between P_x and P_y (Lemma 3.2 & Lemma 3.4 precondition).
    """
    return np.lexsort((tie_rank, -x))


def _prefix_mask_from_perm(perm: np.ndarray, k: int, n: int) -> np.ndarray:
    mk = np.zeros(n, dtype=np.bool_)
    if k > 0:
        mk[perm[:k]] = True
    return mk


class _ALSMonotoneBlock:
    """Lemma 3.4 data structure for g(v) - g(u) where v - u has constant sign on supp(v - u)."""

    def __init__(
        self,
        P_u: np.ndarray,
        P_v: np.ndarray,
        intervals: list[tuple[int, int, int, int, float, float, float]],
        total_l1: float,
    ) -> None:
        # Each interval tuple: (au, bu, av, bv, D_t, f_u_lo, f_v_lo)
        # where elements P_u[au:bu+1] == P_v[av:bv+1] (0-indexed inclusive bounds),
        # f_u_lo = f(P_u[:au]), f_v_lo = f(P_v[:av]), and D_t = sum_{j in I_t} (g(v)_j - g(u)_j).
        self.P_u = P_u
        self.P_v = P_v
        self.intervals = intervals
        self.total_l1 = total_l1
        self.probs = (
            np.array([abs(iv[4]) for iv in intervals], dtype=np.float64) / total_l1
            if total_l1 > 1e-15 and intervals
            else np.zeros(0, dtype=np.float64)
        )


def _als_process_monotone(
    sess: OracleSession,
    u: np.ndarray,
    v: np.ndarray,
    changed: np.ndarray,
    tie_rank: np.ndarray,
    reserve: int,
) -> _ALSMonotoneBlock | None:
    """Lemma 3.4 Process(u, v, f) for monotone difference v - u (all >= 0 or all <= 0)."""
    n = sess.n
    P_u = _consistent_perm(u, tie_rank)
    P_v = _consistent_perm(v, tie_rank)
    pos_u = np.empty(n, dtype=np.int32)
    pos_v = np.empty(n, dtype=np.int32)
    pos_u[P_u] = np.arange(n, dtype=np.int32)
    pos_v[P_v] = np.arange(n, dtype=np.int32)

    is_changed = np.zeros(n, dtype=np.bool_)
    is_changed[changed] = True

    raw_ivs: list[tuple[int, int, int, int]] = []
    # Singleton intervals for each changed coordinate in S
    for r in changed:
        ri = int(r)
        pu = int(pos_u[ri])
        pv = int(pos_v[ri])
        raw_ivs.append((pu, pu, pv, pv))

    # Maximal contiguous intervals of V \ S (exact same relative order in P_u and P_v)
    in_run = False
    au = bu = av = bv = 0
    for j in P_u:
        ji = int(j)
        if is_changed[ji]:
            if in_run:
                raw_ivs.append((au, bu, av, bv))
                in_run = False
            continue
        pu = int(pos_u[ji])
        pv = int(pos_v[ji])
        if not in_run:
            au = bu = pu
            av = bv = pv
            in_run = True
        elif pu == bu + 1 and pv == bv + 1:
            bu = pu
            bv = pv
        else:
            raw_ivs.append((au, bu, av, bv))
            au = bu = pu
            av = bv = pv
    if in_run:
        raw_ivs.append((au, bu, av, bv))

    # Collect all distinct prefix lengths needed on P_u and P_v
    u_ks: set[int] = set()
    v_ks: set[int] = set()
    for a1, b1, a2, b2 in raw_ivs:
        u_ks.add(a1)
        u_ks.add(b1 + 1)
        v_ks.add(a2)
        v_ks.add(b2 + 1)

    req_masks: list[np.ndarray] = []
    req_tags: list[tuple[int, int]] = []  # (0 for u / 1 for v, k)
    for k in sorted(u_ks):
        req_masks.append(_prefix_mask_from_perm(P_u, k, n))
        req_tags.append((0, k))
    for k in sorted(v_ks):
        req_masks.append(_prefix_mask_from_perm(P_v, k, n))
        req_tags.append((1, k))

    avail = sess.remaining() - reserve
    if avail < 0:
        return None
    vals, done = sess.cached_eval_batch(np.asarray(req_masks, dtype=np.bool_), max_new=avail)
    if not np.all(done):
        return None

    fu_map: dict[int, float] = {}
    fv_map: dict[int, float] = {}
    for (which, k), fv in zip(req_tags, vals):
        if which == 0:
            fu_map[k] = float(fv)
        else:
            fv_map[k] = float(fv)

    intervals: list[tuple[int, int, int, int, float, float, float]] = []
    total_l1 = 0.0
    for a1, b1, a2, b2 in raw_ivs:
        fu_lo = fu_map[a1]
        fu_hi = fu_map[b1 + 1]
        fv_lo = fv_map[a2]
        fv_hi = fv_map[b2 + 1]
        D_t = (fv_hi - fv_lo) - (fu_hi - fu_lo)
        if abs(D_t) > 1e-14:
            intervals.append((a1, b1, a2, b2, D_t, fu_lo, fv_lo))
            total_l1 += abs(D_t)

    return _ALSMonotoneBlock(P_u=P_u, P_v=P_v, intervals=intervals, total_l1=total_l1)


def _als_sample_monotone(
    sess: OracleSession,
    blk: _ALSMonotoneBlock,
    rng: np.random.Generator,
    reserve: int,
) -> tuple[int | None, float, bool]:
    """Lemma 3.4 Sample(u, v, f) via binary search. Returns (coord or None, val, ok)."""
    if blk.total_l1 <= 1e-15 or not blk.intervals:
        return None, 0.0, True

    n = sess.n
    idx_iv = int(rng.choice(len(blk.intervals), p=blk.probs))
    au, bu, av, bv, D_cur, fu_lo, fv_lo = blk.intervals[idx_iv]
    P_u, P_v = blk.P_u, blk.P_v

    while bu > au:
        mid_u = (au + bu) // 2
        mid_v = av + (mid_u - au)
        m_u = _prefix_mask_from_perm(P_u, mid_u + 1, n)
        m_v = _prefix_mask_from_perm(P_v, mid_v + 1, n)
        avail = sess.remaining() - reserve
        vals, done = sess.cached_eval_batch(np.vstack([m_u, m_v]), max_new=max(0, avail))
        if not np.all(done):
            return None, 0.0, False
        fu_mid = float(vals[0])
        fv_mid = float(vals[1])
        D_left = (fv_mid - fv_lo) - (fu_mid - fu_lo)
        D_right = D_cur - D_left

        # All entries in interval share the sign of D_cur (Lemma 3.2); guard tiny float noise
        sgn = 1.0 if D_cur >= 0.0 else -1.0
        w_l = max(0.0, sgn * D_left)
        w_r = max(0.0, sgn * D_right)
        w_sum = w_l + w_r
        if w_sum <= 1e-15:
            w_l = abs(D_left)
            w_r = abs(D_right)
            w_sum = w_l + w_r
        if w_sum <= 1e-15:
            return None, 0.0, True

        if rng.random() < (w_l / w_sum):
            bu = mid_u
            bv = mid_v
            D_cur = D_left
        else:
            au = mid_u + 1
            av = mid_v + 1
            D_cur = D_right
            fu_lo = fu_mid
            fv_lo = fv_mid

    coord = int(P_u[au])
    val = blk.total_l1 * (1.0 if D_cur >= 0.0 else -1.0)
    return coord, val, True


class _ALSSegmentDS:
    """Lemma 3.4 data structure for arbitrary k-sparse segment g(y) - g(x) via d = d+ + d-."""

    def __init__(self, pos_blk: _ALSMonotoneBlock | None, neg_blk: _ALSMonotoneBlock | None) -> None:
        self.pos_blk = pos_blk
        self.neg_blk = neg_blk


def _als_process_segment(
    sess: OracleSession,
    x: np.ndarray,
    y: np.ndarray,
    tie_rank: np.ndarray,
    reserve: int,
) -> _ALSSegmentDS | None:
    d = y - x
    pos_idx = np.flatnonzero(d > 1e-15)
    neg_idx = np.flatnonzero(d < -1e-15)
    if pos_idx.size == 0 and neg_idx.size == 0:
        return _ALSSegmentDS(None, None)

    pos_blk = None
    neg_blk = None
    if pos_idx.size > 0 and neg_idx.size > 0:
        x_mid = x.copy()
        x_mid[pos_idx] = y[pos_idx]
        pos_blk = _als_process_monotone(sess, x, x_mid, pos_idx, tie_rank, reserve=reserve)
        if pos_blk is None:
            return None
        neg_blk = _als_process_monotone(sess, x_mid, y, neg_idx, tie_rank, reserve=reserve)
        if neg_blk is None:
            return None
    elif pos_idx.size > 0:
        pos_blk = _als_process_monotone(sess, x, y, pos_idx, tie_rank, reserve=reserve)
        if pos_blk is None:
            return None
    else:
        neg_blk = _als_process_monotone(sess, x, y, neg_idx, tie_rank, reserve=reserve)
        if neg_blk is None:
            return None
    return _ALSSegmentDS(pos_blk, neg_blk)


def _als_sample_segment(
    sess: OracleSession,
    ds: _ALSSegmentDS,
    rng: np.random.Generator,
    samp_mode: str,
    reserve: int,
) -> tuple[int | None, float, bool]:
    pb, nb = ds.pos_blk, ds.neg_blk
    has_p = (pb is not None and pb.total_l1 > 1e-15)
    has_n = (nb is not None and nb.total_l1 > 1e-15)
    if not has_p and not has_n:
        return None, 0.0, True
    if has_p and not has_n:
        return _als_sample_monotone(sess, pb, rng, reserve=reserve)
    if has_n and not has_p:
        return _als_sample_monotone(sess, nb, rng, reserve=reserve)

    assert pb is not None and nb is not None
    if samp_mode == 'unif':
        if rng.random() < 0.5:
            c, v, ok = _als_sample_monotone(sess, pb, rng, reserve=reserve)
            return c, 2.0 * v, ok
        c, v, ok = _als_sample_monotone(sess, nb, rng, reserve=reserve)
        return c, 2.0 * v, ok

    # Importance weighting proportional to exact precomputed L1 mass (unbiased, lower variance)
    wp = pb.total_l1
    wn = nb.total_l1
    wt = wp + wn
    if rng.random() < (wp / wt):
        c, v, ok = _als_sample_monotone(sess, pb, rng, reserve=reserve)
        return c, v * (wt / wp), ok
    c, v, ok = _als_sample_monotone(sess, nb, rng, reserve=reserve)
    return c, v * (wt / wn), ok


def _als_lovasz_rounding(
    sess: OracleSession,
    x_bar: np.ndarray,
    tie_rank: np.ndarray,
    round_mode: str,
) -> None:
    """Lemma 2.2 rounding: evaluate prefixes of descending permutation consistent with x_bar."""
    if sess.remaining() <= 0:
        return
    n = sess.n
    perm = _consistent_perm(x_bar, tie_rank)
    if round_mode == 'full':
        # Evaluate all n - 1 non-trivial prefixes (guarantees f(S) <= f_hat(x_bar))
        masks = np.zeros((n - 1, n), dtype=np.bool_)
        cur = np.zeros(n, dtype=np.bool_)
        for k in range(n - 1):
            cur[perm[k]] = True
            masks[k] = cur
        sess.cached_eval_batch(masks, max_new=sess.remaining())
        return

    # Compact coarse-to-fine prefix sweep along perm
    k0 = int(np.sum(x_bar > 0.5))
    coarse_set: set[int] = set()
    for d in (-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16):
        if 1 <= k0 + d <= n - 1:
            coarse_set.add(k0 + d)
    for qk in np.round(np.linspace(0.05 * n, 0.95 * n, 24)).astype(int):
        coarse_set.add(int(max(1, min(n - 1, int(qk)))))
    coarse_ks = sorted(coarse_set, key=lambda k: abs(k - k0))
    c_masks = np.asarray([_prefix_mask_from_perm(perm, k, n) for k in coarse_ks], dtype=np.bool_)
    c_cap = max(1, min(sess.remaining(), max(24, sess.remaining() // 2)))
    c_vals, c_done = sess.cached_eval_batch(c_masks, max_new=c_cap)
    if sess.remaining() <= 0 or not np.any(c_done):
        return
    valid_pos = np.flatnonzero(c_done)
    best_k = coarse_ks[int(valid_pos[int(np.argmin(c_vals[valid_pos]))])]
    fine_ks: list[int] = []
    for d in range(1, n):
        for kk in (best_k - d, best_k + d):
            if 1 <= kk <= n - 1 and kk not in coarse_set:
                fine_ks.append(kk)
        if len(fine_ks) >= sess.remaining() + 16:
            break
    if fine_ks:
        f_masks = np.asarray([_prefix_mask_from_perm(perm, k, n) for k in fine_ks], dtype=np.bool_)
        sess.cached_eval_batch(f_masks, max_new=sess.remaining())


def run_als20(
    sess: OracleSession,
    x0_val: float,
    init_rule: str,
    samp_mode: str,
    avg_mode: str,
    round_mode: str,
    c_eta: float,
) -> None:
    """Axelrod-Liu-Sidford (SODA 2020, arXiv:1909.00171) Algorithm 1 + Lemma 3.4 + Lemma 2.2."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep

    round_reserve = (n - 1) if round_mode == 'full' else min(n - 1, 64)
    round_reserve = min(round_reserve, max(0, sess.remaining() // 2))

    # Initial permutation P_0 (defines fixed tie-breaking rank for all subsequent iterates)
    if init_rule == 'rand':
        P0 = rng.permutation(n)
    elif init_rule == 'sing':
        eye = np.eye(n, dtype=np.bool_)
        vals, done = sess.cached_eval_batch(eye, max_new=max(0, sess.remaining() - round_reserve))
        P0 = np.argsort(vals, kind='mergesort') if np.all(done) else rng.permutation(n)
    else:
        raise ValueError(f'unknown init_rule {init_rule!r}')

    tie_rank = np.empty(n, dtype=np.int32)
    tie_rank[P0] = np.arange(n, dtype=np.int32)

    # Line 2-3: x_0 and full initial subgradient g^0 = g(x_0)
    x0 = np.full(n, float(x0_val), dtype=np.float64)
    g0 = _edmonds_greedy_cached(sess, P0, f_empty, f_all, reserve=round_reserve)
    if g0 is None:
        _als_lovasz_rounding(sess, x0, tie_rank, round_mode=round_mode)
        return

    g0_l1 = float(np.sum(np.abs(g0)))
    if g0_l1 <= 1e-15:
        _als_lovasz_rounding(sess, x0, tie_rank, round_mode=round_mode)
        return
    g0_probs = np.abs(g0) / g0_l1
    g0_signs = np.where(g0 >= 0.0, 1.0, -1.0)

    # Scale-invariant Theorem 5 step size: eta = c_eta * sqrt(n) / (||g^0||_1 * sqrt(T_est))
    q_sgd = max(1, sess.remaining() - round_reserve)
    T_est = max(1, q_sgd // 24)
    eta = float(c_eta) * math.sqrt(float(n)) / (g0_l1 * math.sqrt(float(T_est)))

    xs: list[np.ndarray] = [x0]
    seg_ds: dict[tuple[int, int], _ALSSegmentDS] = {}

    i = 1
    while sess.remaining() > round_reserve:
        # Lines 5-6: binary decomposition of i - 1 into dyadic segments (k_{j+1}, k_j)
        cur_k = i - 1
        segs: list[tuple[int, int]] = []
        while cur_k > 0:
            lsb = cur_k & (-cur_k)
            prev_k = cur_k - lsb
            segs.append((prev_k, cur_k))
            cur_k = prev_k

        # Line 7: 1-sparse estimate d of g^0
        c0 = int(rng.choice(n, p=g0_probs))
        g_star: dict[int, float] = {c0: g0_l1 * float(g0_signs[c0])}

        # Line 8: add Sample(x_{k_{j+1}}, x_{k_j}, f) for each dyadic segment
        budget_ok = True
        for a_k, b_k in segs:
            ds = seg_ds[(a_k, b_k)]
            cj, vj, ok = _als_sample_segment(sess, ds, rng, samp_mode=samp_mode, reserve=round_reserve)
            if not ok:
                budget_ok = False
                break
            if cj is not None and abs(vj) > 1e-15:
                g_star[cj] = g_star.get(cj, 0.0) + vj
        if not budget_ok:
            break

        # Lines 9-10: subsample 1 nonzero coordinate to obtain 1-sparse unbiased g^i
        nz = [(c, v) for c, v in g_star.items() if abs(v) > 1e-15]
        x_prev = xs[-1]
        x_new = x_prev.copy()
        if nz:
            if samp_mode == 'unif':
                s_cnt = len(nz)
                pick_idx = int(rng.integers(0, s_cnt))
                coord_i, val_raw = nz[pick_idx]
                g_i_val = s_cnt * val_raw
            else:
                abs_v = np.array([abs(v) for _, v in nz], dtype=np.float64)
                l1_s = float(np.sum(abs_v))
                pick_idx = int(rng.choice(len(nz), p=abs_v / l1_s))
                coord_i, val_raw = nz[pick_idx]
                g_i_val = l1_s * (1.0 if val_raw >= 0.0 else -1.0)

            # Line 11: projected 1-sparse step onto [0, 1]^n
            x_new[coord_i] = min(1.0, max(0.0, float(x_prev[coord_i]) - eta * g_i_val))

        xs.append(x_new)

        # Line 12: Process(x_{i - 2^{nu_2(i)}}, x_i, f)
        lsb_i = i & (-i)
        seg_start = i - lsb_i
        ds_new = _als_process_segment(sess, xs[seg_start], x_new, tie_rank, reserve=round_reserve)
        if ds_new is None:
            break
        seg_ds[(seg_start, i)] = ds_new
        i += 1

    # Line 13: Polyak average + Lemma 2.2 rounding
    T_done = len(xs)
    if avg_mode == 'tail' and T_done >= 4:
        start_avg = T_done // 2
        x_bar = np.mean(xs[start_avg:], axis=0)
    else:
        x_bar = np.mean(xs, axis=0)

    _als_lovasz_rounding(sess, x_bar, tie_rank, round_mode=round_mode)


# ---------------------------------------------------------------------------
# Pre-registered Candidate Registry (exact match to SELECTION.md section 2)
# ---------------------------------------------------------------------------

CANDIDATES: list[tuple[str, str, Callable[[OracleSession], None]]] = [
    ('anchor', 'anchor_r1_weak', run_anchor_r1_weak),

    # Candidate Paper A: CJK14 (18 configs)
    ('CJK14', 'CJK_01_std_rand_r0_th', lambda s: run_cjk14(s, 'std', 'rand', 'tight', 0, 'th')),
    ('CJK14', 'CJK_02_std_rand_r0_cf', lambda s: run_cjk14(s, 'std', 'rand', 'tight', 0, 'cf')),
    ('CJK14', 'CJK_03_std_rand_r40_cf', lambda s: run_cjk14(s, 'std', 'rand', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_04_std_rand_r80_cf', lambda s: run_cjk14(s, 'std', 'rand', 'tight', 80, 'cf')),
    ('CJK14', 'CJK_05_std_rand_r40_loose', lambda s: run_cjk14(s, 'std', 'rand', 'loose', 40, 'cf')),
    ('CJK14', 'CJK_06_std_sing_r40_cf', lambda s: run_cjk14(s, 'std', 'sing', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_07_std_mid_r40_cf', lambda s: run_cjk14(s, 'std', 'mid', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_08_std_rand2_r40_cf', lambda s: run_cjk14(s, 'std', 'rand2', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_09_fh_rand_r0_th', lambda s: run_cjk14(s, 'fh', 'rand', 'tight', 0, 'th')),
    ('CJK14', 'CJK_10_fh_rand_r0_cf', lambda s: run_cjk14(s, 'fh', 'rand', 'tight', 0, 'cf')),
    ('CJK14', 'CJK_11_fh_rand_r40_cf', lambda s: run_cjk14(s, 'fh', 'rand', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_12_fh_rand_r80_cf', lambda s: run_cjk14(s, 'fh', 'rand', 'tight', 80, 'cf')),
    ('CJK14', 'CJK_13_fh_rand_r40_loose', lambda s: run_cjk14(s, 'fh', 'rand', 'loose', 40, 'cf')),
    ('CJK14', 'CJK_14_fh_sing_r40_cf', lambda s: run_cjk14(s, 'fh', 'sing', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_15_fh_mid_r40_cf', lambda s: run_cjk14(s, 'fh', 'mid', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_16_fh_rand2_r40_cf', lambda s: run_cjk14(s, 'fh', 'rand2', 'tight', 40, 'cf')),
    ('CJK14', 'CJK_17_fh_rand_r0_gap', lambda s: run_cjk14(s, 'fh', 'rand', 'tight', 0, 'gap')),
    ('CJK14', 'CJK_18_fh_sing_r0_cf', lambda s: run_cjk14(s, 'fh', 'sing', 'tight', 0, 'cf')),

    # Candidate Paper B: ALS20 (18 configs)
    ('ALS20', 'ALS_01_x0_unif_full_c0.5', lambda s: run_als20(s, 0.0, 'rand', 'unif', 'full', 'full', 0.5)),
    ('ALS20', 'ALS_02_x0_unif_full_c1.5', lambda s: run_als20(s, 0.0, 'rand', 'unif', 'full', 'full', 1.5)),
    ('ALS20', 'ALS_03_x0_unif_full_c4.0', lambda s: run_als20(s, 0.0, 'rand', 'unif', 'full', 'full', 4.0)),
    ('ALS20', 'ALS_04_x0_unif_full_c10.0', lambda s: run_als20(s, 0.0, 'rand', 'unif', 'full', 'full', 10.0)),
    ('ALS20', 'ALS_05_xhalf_unif_full_c0.5', lambda s: run_als20(s, 0.5, 'rand', 'unif', 'full', 'full', 0.5)),
    ('ALS20', 'ALS_06_xhalf_unif_full_c1.5', lambda s: run_als20(s, 0.5, 'rand', 'unif', 'full', 'full', 1.5)),
    ('ALS20', 'ALS_07_xhalf_unif_full_c4.0', lambda s: run_als20(s, 0.5, 'rand', 'unif', 'full', 'full', 4.0)),
    ('ALS20', 'ALS_08_xhalf_unif_full_c10.0', lambda s: run_als20(s, 0.5, 'rand', 'unif', 'full', 'full', 10.0)),
    ('ALS20', 'ALS_09_xhalf_imp_full_c0.5', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'full', 'full', 0.5)),
    ('ALS20', 'ALS_10_xhalf_imp_full_c1.5', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'full', 'full', 1.5)),
    ('ALS20', 'ALS_11_xhalf_imp_full_c4.0', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'full', 'full', 4.0)),
    ('ALS20', 'ALS_12_xhalf_imp_full_c10.0', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'full', 'full', 10.0)),
    ('ALS20', 'ALS_13_xhalf_imp_tail_cmp_c1.5', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'tail', 'cmp', 1.5)),
    ('ALS20', 'ALS_14_xhalf_imp_tail_cmp_c4.0', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'tail', 'cmp', 4.0)),
    ('ALS20', 'ALS_15_xhalf_imp_tail_cmp_c10.0', lambda s: run_als20(s, 0.5, 'rand', 'imp', 'tail', 'cmp', 10.0)),
    ('ALS20', 'ALS_16_xhalf_sing_imp_full_c1.5', lambda s: run_als20(s, 0.5, 'sing', 'imp', 'full', 'full', 1.5)),
    ('ALS20', 'ALS_17_xhalf_sing_imp_full_c4.0', lambda s: run_als20(s, 0.5, 'sing', 'imp', 'full', 'full', 4.0)),
    ('ALS20', 'ALS_18_x0_imp_tail_full_c4.0', lambda s: run_als20(s, 0.0, 'rand', 'imp', 'tail', 'full', 4.0)),
]

CANDIDATE_MAP: dict[str, tuple[str, Callable[[OracleSession], None]]] = {
    cid: (paper, fn) for paper, cid, fn in CANDIDATES
}
