#!/usr/bin/env python3
"""Strong human reference (r2/strong, 50-point anchor) for sfm-query-complexity v3.

Pre-registered public-only sweep winner (T3_02_zoom_l2_s60_m45 in ../SELECTION.md):
  Two-Stage Contraction-Restriction (Zoom-In) Full-History QR-Stabilized Fujishige-Wolfe
  Minimum-Norm Point (MNP) + Coarse-to-Fine Level-Set Rounding Sweep + Incumbent Block Sweep
  + MNP-Guided Boundary-First Cached 1-opt Discrete Polish.

Published Literature Basis:
  - Edmonds (Combinatorial Structures and Their Applications, 1970): greedy base polyhedron LMO
    and min-max duality gap.
  - Wolfe (Math. Program. 1976): minimum-norm point active-set algorithm on polytopes.
  - Fujishige (J. Oper. Res. Soc. Japan 1980); Fujishige & Isotani (Math. Program. 2011):
    minimum-norm base characterization of SFM and contraction-restriction structure.
  - Groenevelt (Math. Oper. Res. 1991); Nagano (Math. Program. 2007): decomposition and
    contraction-restriction minors for submodular minimization.
  - Jegelka, Lin & Bilmes (NIPS 2011); Chakrabarty, Jain & Kothari (NIPS 2014);
    Bach (Found. Trends Mach. Learn. 2013, Ch. 10): practical SFM, level-set rounding, and
    safe duality-gap screening.
  - Lacoste-Julien & Jaggi (ICML 2015): fully-corrective Frank-Wolfe (full-history pool).

Parameters (selected strictly by pre-registered rule on the 60 public instances):
  - Stage 1 (full-space FCFW-l2 with safe screening): s1_frac = 0.60 of (budget - reserve)
  - Contraction-restriction zoom-in: active_frac = 0.45 (proportional sign-class split,
    keeping >= 15% of each sign class active)
  - Stage 2 (exact minor f_L^M FCFW-l2 warm-ordered by Stage-1 x|_M): remaining budget above reserve
  - Rounding & polish: reserve = 1.0*n, coarse-to-fine level-set sweep on M (<= 40 queries),
    full-space incumbent cumulative block sweep (<= 16 queries), full-space MNP-guided
    boundary-first cached 1-opt polish.

Completely self-contained (Python stdlib + NumPy only).
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np


def _pack_masks_b64(masks: np.ndarray) -> str:
    arr = np.asarray(masks, dtype=np.bool_)
    if arr.ndim == 1:
        arr = arr[None, :]
    packed = np.packbits(arr, axis=-1, bitorder='little')
    return base64.b64encode(np.ascontiguousarray(packed, dtype=np.uint8).tobytes()).decode('ascii')


def _mask_key(mask: np.ndarray) -> bytes:
    return np.packbits(mask, bitorder='little').tobytes()


class _ProtocolSession:
    """Strict budget-enforcing stdin/stdout JSON-lines oracle client with bitmask caching."""

    def __init__(self, n: int, budget: int) -> None:
        self.n = int(n)
        self.budget = int(budget)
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
        sys.stdout.write(json.dumps({
            'op': 'eval_bits',
            'count': b,
            'bits_b64': _pack_masks_b64(M),
        }) + '\n')
        sys.stdout.flush()
        rep_line = sys.stdin.readline()
        if not rep_line:
            raise EOFError('oracle closed connection')
        rep = json.loads(rep_line)
        if 'error' in rep:
            raise RuntimeError(f'oracle error: {rep["error"]}')
        vals = np.asarray(rep['values'], dtype=np.float64)
        self.used += b
        j = int(np.argmin(vals))
        vj = float(vals[j])
        if vj < self.best_val:
            self.best_val = vj
            self.best_mask = M[j].copy()
        return vals

    def cached_eval_one(self, mask: np.ndarray) -> float | None:
        k = _mask_key(mask)
        if k in self.cache:
            return self.cache[k]
        if self.remaining() <= 0:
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
            k = _mask_key(m)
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


def _wolfe_min_norm_affine(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank-safe QR + Gram eigendecomposition minimum-norm point in aff(S)."""
    d, m = S.shape
    if m == 1:
        return S[:, 0].copy(), np.array([1.0], dtype=np.float64)
    ones = np.ones(m, dtype=np.float64)
    if m <= d:
        _, R = np.linalg.qr(S, mode='reduced')
        diag = np.abs(np.diag(R))
        if diag.min() > 1e-12 * max(1.0, float(diag.max())):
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
    thresh = 1e-12 * max_ev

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


def _solve_wolfe_qp(B: np.ndarray, warm_w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wolfe active-set minimum-norm QP over full history conv(B)."""
    _n, K = B.shape
    if K == 1:
        return B[:, 0].copy(), np.array([1.0], dtype=np.float64)

    if warm_w is not None and len(warm_w) == K:
        keep = np.flatnonzero(warm_w > 1e-12)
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

    def _minor_cycles(corral_loc: list[int], wc_loc: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
        x_loc = B[:, corral_loc] @ wc_loc
        for _ in range(max(40, 4 * len(corral_loc))):
            S = B[:, corral_loc]
            _y, alpha = _wolfe_min_norm_affine(S)
            if np.all(alpha > 1e-13):
                wc_loc = alpha / float(np.sum(alpha))
                x_loc = S @ wc_loc
                break
            neg = alpha <= 1e-13
            denom = wc_loc[neg] - alpha[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                wc_loc = np.maximum(alpha, 0.0)
                s_w = float(np.sum(wc_loc))
                wc_loc = (wc_loc / s_w) if s_w > 1e-15 else np.full(len(corral_loc), 1.0 / len(corral_loc))
                x_loc = S @ wc_loc
                break
            theta = max(0.0, min(1.0, float(np.min(wc_loc[neg][valid] / denom[valid]))))
            wc_loc = wc_loc + theta * (alpha - wc_loc)
            keep_m = wc_loc > 1e-13
            if not np.any(keep_m):
                keep_m[int(np.argmax(wc_loc))] = True
            corral_loc = [corral_loc[i] for i in range(len(corral_loc)) if keep_m[i]]
            wc_loc = wc_loc[keep_m]
            wc_loc /= float(np.sum(wc_loc))
            x_loc = B[:, corral_loc] @ wc_loc
        return corral_loc, wc_loc, x_loc

    x = B[:, corral] @ wc
    if len(corral) > 1:
        corral, wc, x = _minor_cycles(corral, wc)

    for _ in range(max(120, 8 * K)):
        dots = B.T @ x
        j_best = int(np.argmin(dots))
        x_norm2 = float(x @ x)
        if x_norm2 - float(dots[j_best]) <= 1e-13 * max(1.0, x_norm2):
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
        corral_new, wc_new, x_new = _minor_cycles(corral, wc)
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
    sess: _ProtocolSession,
    order: np.ndarray,
    f_empty: float,
    f_all: float,
    reserve: int,
) -> np.ndarray | None:
    n = sess.n
    prefixes_to_eval: list[np.ndarray] = []
    prefix_positions: list[int] = []
    prefix_keys: list[bytes] = []
    prefix_vals = np.empty(n - 1, dtype=np.float64)

    mask = np.zeros(n, dtype=np.bool_)
    cache = sess.cache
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


def _edmonds_greedy_minor_cached(
    sess: _ProtocolSession,
    L_mask: np.ndarray,
    M_idx: np.ndarray,
    ord_m: np.ndarray,
    f_L: float,
    f_LM: float,
    reserve: int,
) -> np.ndarray | None:
    m = int(M_idx.size)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    if m == 1:
        return np.array([f_LM - f_L], dtype=np.float64)

    prefixes_to_eval: list[np.ndarray] = []
    prefix_positions: list[int] = []
    prefix_keys: list[bytes] = []
    prefix_vals = np.empty(m - 1, dtype=np.float64)

    mask = L_mask.copy()
    cache = sess.cache
    for pos in range(m - 1):
        mask[M_idx[ord_m[pos]]] = True
        k = _mask_key(mask)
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

    b = np.empty(m, dtype=np.float64)
    prev = f_L
    for pos in range(m - 1):
        cur = prefix_vals[pos]
        b[ord_m[pos]] = cur - prev
        prev = cur
    b[ord_m[m - 1]] = f_LM - prev
    return b


def _update_safe_screening(
    x: np.ndarray,
    best_val: float,
    fixed_in: np.ndarray,
    fixed_out: np.ndarray,
) -> bool:
    lb = float(np.sum(x[x < 0.0]))
    gap = best_val - lb
    tol = 1e-8 * max(1.0, abs(best_val), abs(lb))
    if gap <= tol:
        return True
    g_safe = gap + tol
    fixed_in |= (x < -g_safe) & (~fixed_out)
    fixed_out |= (x > g_safe) & (~fixed_in)
    return bool(np.all(fixed_in | fixed_out))


def _run_fcfw_minor_l2(
    sess: _ProtocolSession,
    L_mask: np.ndarray,
    M_idx: np.ndarray,
    init_score: np.ndarray,
    reserve: int,
) -> np.ndarray:
    m = int(M_idx.size)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    LM_mask = L_mask.copy()
    LM_mask[M_idx] = True
    f_L = sess.cached_eval_one(L_mask)
    if f_L is None:
        return init_score.copy()
    f_LM = sess.cached_eval_one(LM_mask)
    if f_LM is None:
        return init_score.copy()
    if m == 1:
        return np.array([f_LM - f_L], dtype=np.float64)

    ord0 = np.argsort(init_score, kind='mergesort')
    b0 = _edmonds_greedy_minor_cached(sess, L_mask, M_idx, ord0, f_L, f_LM, reserve=reserve)
    if b0 is None:
        return init_score.copy()

    bases = [b0]
    B = b0[:, None].copy()
    x, w = _solve_wolfe_qp(B)

    max_iters = max(40, 4 * (sess.budget // max(1, m)))
    for _ in range(max_iters):
        if sess.remaining() <= reserve:
            break
        ord_m = np.argsort(x, kind='mergesort')
        q = _edmonds_greedy_minor_cached(sess, L_mask, M_idx, ord_m, f_L, f_LM, reserve=reserve)
        if q is None:
            break
        if sess.remaining() > reserve:
            tm = L_mask.copy()
            tm[M_idx[x < 0.0]] = True
            sess.cached_eval_one(tm)
        xx = float(x @ x)
        if xx - float(x @ q) <= 1e-12 * max(1.0, xx):
            break
        if float(np.min(np.max(np.abs(B - q[:, None]), axis=0))) <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
            break
        bases.append(q)
        B = np.column_stack(bases)
        x, w = _solve_wolfe_qp(B, warm_w=np.append(w, 0.0))

    if sess.remaining() > 0:
        tm = L_mask.copy()
        tm[M_idx[x < 0.0]] = True
        sess.cached_eval_one(tm)
    return x


def _partition_zoom_in(
    score: np.ndarray,
    target_active: int,
    fixed_in: np.ndarray,
    fixed_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    free = ~(fixed_in | fixed_out)
    neg_idx = np.flatnonzero(free & (score < 0.0))
    pos_idx = np.flatnonzero(free & (score >= 0.0))
    neg_idx = neg_idx[np.argsort(score[neg_idx], kind='mergesort')]
    pos_idx = pos_idx[np.argsort(-score[pos_idx], kind='mergesort')]

    n_neg = int(neg_idx.size)
    n_pos = int(pos_idx.size)
    n_free = n_neg + n_pos
    m_target = max(4, min(n_free, int(target_active)))
    if n_free <= m_target:
        return fixed_in.copy(), np.sort(np.concatenate([neg_idx, pos_idx]))

    m_neg = int(round(m_target * n_neg / n_free))
    m_pos = m_target - m_neg
    min_neg = min(n_neg, int(math.ceil(0.15 * n_neg)))
    min_pos = min(n_pos, int(math.ceil(0.15 * n_pos)))
    if min_neg + min_pos <= m_target:
        m_neg = max(min_neg, min(m_target - min_pos, m_neg))
        m_pos = m_target - m_neg
    else:
        m_neg = max(0, min(n_neg, m_neg))
        m_pos = max(0, min(n_pos, m_target - m_neg))
        if m_neg + m_pos < m_target:
            rem = m_target - (m_neg + m_pos)
            add_neg = min(rem, n_neg - m_neg)
            m_neg += add_neg
            m_pos += min(rem - add_neg, n_pos - m_pos)

    L_bool = fixed_in.copy()
    if n_neg - m_neg > 0:
        L_bool[neg_idx[:n_neg - m_neg]] = True
    M_idx = np.sort(np.concatenate([neg_idx[n_neg - m_neg:], pos_idx[n_pos - m_pos:]]))
    return L_bool, M_idx


def _level_set_sweep(
    sess: _ProtocolSession,
    score: np.ndarray,
    L_mask: np.ndarray,
    M_idx: np.ndarray,
    max_queries: int = 40,
) -> None:
    if sess.remaining() <= 0 or max_queries <= 0:
        return
    m = int(score.size)
    if m <= 1:
        return
    order = np.argsort(score, kind='mergesort')
    k0 = int(np.sum(score < 0.0))

    def _build_mask(k: int) -> np.ndarray:
        mk = L_mask.copy()
        mk[M_idx[order[:k]]] = True
        return mk

    coarse_set: set[int] = set()
    for delta in (-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16):
        kk = k0 + delta
        if 1 <= kk <= m - 1:
            coarse_set.add(kk)
    if m >= 3:
        for qk in np.round(np.linspace(0.10 * m, 0.90 * m, 16)).astype(int):
            coarse_set.add(int(max(1, min(m - 1, int(qk)))))
    coarse_ks = sorted(coarse_set)
    if not coarse_ks:
        return

    used_before = sess.used
    c_vals, c_done = sess.cached_eval_batch(
        np.asarray([_build_mask(k) for k in coarse_ks], dtype=np.bool_),
        max_new=max_queries,
    )
    if not np.any(c_done):
        return
    valid_pos = np.flatnonzero(c_done)
    best_i = int(valid_pos[int(np.argmin(c_vals[valid_pos]))])
    k_best = coarse_ks[best_i]

    rem_sweep = max_queries - (sess.used - used_before)
    if rem_sweep <= 0 or sess.remaining() <= 0:
        return

    fine_set: set[int] = set()
    for d in (-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6):
        kk = k_best + d
        if 1 <= kk <= m - 1 and kk not in coarse_set:
            fine_set.add(kk)
    if best_i > 0:
        mid_l = (coarse_ks[best_i - 1] + k_best) // 2
        if 1 <= mid_l <= m - 1 and mid_l not in coarse_set:
            fine_set.add(mid_l)
    if best_i + 1 < len(coarse_ks):
        mid_r = (k_best + coarse_ks[best_i + 1]) // 2
        if 1 <= mid_r <= m - 1 and mid_r not in coarse_set:
            fine_set.add(mid_r)

    if fine_set:
        fine_ks = sorted(fine_set, key=lambda kk: abs(kk - k_best))
        sess.cached_eval_batch(
            np.asarray([_build_mask(k) for k in fine_ks], dtype=np.bool_),
            max_new=rem_sweep,
        )


def _block_sweep(
    sess: _ProtocolSession,
    score: np.ndarray,
    fixed_in: np.ndarray,
    fixed_out: np.ndarray,
) -> None:
    if sess.remaining() <= 0:
        return
    cur = sess.best_mask.copy()
    out_idx = np.flatnonzero((~cur) & (~fixed_out))
    if out_idx.size > 0:
        out_idx = out_idx[np.argsort(score[out_idx], kind='mergesort')]
    in_idx = np.flatnonzero(cur & (~fixed_in))
    if in_idx.size > 0:
        in_idx = in_idx[np.argsort(-score[in_idx], kind='mergesort')]

    cands: list[np.ndarray] = []
    for k in (2, 3, 4, 6, 8, 12, 16, 24):
        if k <= out_idx.size:
            mk = cur.copy()
            mk[out_idx[:k]] = True
            cands.append(mk)
        if k <= in_idx.size:
            mk = cur.copy()
            mk[in_idx[:k]] = False
            cands.append(mk)
    if cands:
        sess.cached_eval_batch(np.asarray(cands, dtype=np.bool_), max_new=16)


def _guided_1opt(
    sess: _ProtocolSession,
    score: np.ndarray,
    fixed_in: np.ndarray,
    fixed_out: np.ndarray,
) -> None:
    cur = sess.best_mask.copy()
    cur_val = sess.best_val
    while sess.remaining() > 0:
        improved = False
        flip_score = np.where(cur, -score, score)
        for idx in np.argsort(flip_score, kind='mergesort'):
            i = int(idx)
            if sess.remaining() <= 0:
                break
            if cur[i] and fixed_in[i]:
                continue
            if (not cur[i]) and fixed_out[i]:
                continue
            cand = cur.copy()
            cand[i] = not cand[i]
            v = sess.cached_eval_one(cand)
            if v is None:
                break
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
                improved = True
        if not improved:
            break


def solve(sess: _ProtocolSession) -> None:
    """Frozen winning configuration T3_02_zoom_l2_s60_m45."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)

    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    if sess.budget < 2:
        if sess.budget == 1:
            sess.eval_batch_raw(z[None, :])
        return
    v01 = sess.eval_batch_raw(np.vstack([z, o]))
    f_empty = float(v01[0])
    f_all = float(v01[1])
    sess.cache[_mask_key(z)] = f_empty
    sess.cache[_mask_key(o)] = f_all

    # Stage 1: full-space FCFW-l2 with safe screening for 60% of (budget - 1.0*n)
    reserve = n
    avail = max(0, sess.budget - reserve)
    s1_cap = int(round(0.60 * avail))
    s1_reserve = max(reserve, sess.budget - s1_cap)

    fixed_in = np.zeros(n, dtype=np.bool_)
    fixed_out = np.zeros(n, dtype=np.bool_)
    exact_opt = False

    b0 = _edmonds_greedy_cached(sess, rng.permutation(n), f_empty, f_all, reserve=s1_reserve)
    if b0 is None:
        return

    bases = [b0]
    B = b0[:, None].copy()
    x, w = _solve_wolfe_qp(B)
    exact_opt = _update_safe_screening(x, sess.best_val, fixed_in, fixed_out)

    max_s1_iters = max(40, 4 * (sess.budget // max(1, n)))
    for _ in range(max_s1_iters):
        if exact_opt or sess.remaining() <= s1_reserve:
            break
        order = np.argsort(x, kind='mergesort')
        q = _edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=s1_reserve)
        if q is None:
            break
        if sess.remaining() > s1_reserve:
            sess.cached_eval_one(x < 0.0)
        xx = float(x @ x)
        if xx - float(x @ q) <= 1e-12 * max(1.0, xx):
            break
        if float(np.min(np.max(np.abs(B - q[:, None]), axis=0))) <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
            break

        bases.append(q)
        B = np.column_stack(bases)
        x, w = _solve_wolfe_qp(B, warm_w=np.append(w, 0.0))
        exact_opt = _update_safe_screening(x, sess.best_val, fixed_in, fixed_out)

        n_fixed = int(np.sum(fixed_in | fixed_out))
        n_free = n - n_fixed
        if (not exact_opt) and n_fixed >= max(16, int(0.20 * n)) and n_free >= 2:
            free_idx = np.flatnonzero(~(fixed_in | fixed_out))
            if sess.remaining() - s1_reserve >= n_free + 1:
                x_free = _run_fcfw_minor_l2(sess, fixed_in.copy(), free_idx, x[free_idx], reserve=s1_reserve)
                x = x.copy()
                x[free_idx] = x_free
                break

    if sess.remaining() > 0:
        sess.cached_eval_one(x < 0.0)
    if exact_opt:
        return

    # Stage 2: Contraction-restriction zoom-in on active band of size 0.45*n
    score_full = x.copy()
    L_mask, M_idx = _partition_zoom_in(score_full, int(round(0.45 * n)), fixed_in, fixed_out)
    x_m = _run_fcfw_minor_l2(sess, L_mask, M_idx, score_full[M_idx], reserve=reserve)

    # Rounding & full-space polish: level-set sweep on M, block sweep, guided 1-opt
    _level_set_sweep(sess, x_m, L_mask=L_mask, M_idx=M_idx, max_queries=40)
    score_full[M_idx] = x_m
    _block_sweep(sess, score_full, fixed_in, fixed_out)
    _guided_1opt(sess, score_full, fixed_in, fixed_out)


def main() -> None:
    line = sys.stdin.readline()
    if not line:
        return
    init = json.loads(line)
    if init.get('op') != 'init':
        raise ValueError(f'expected init, got {init.get("op")!r}')
    n = int(init['n'])
    budget = int(init['budget'])

    sess = _ProtocolSession(n=n, budget=budget)
    solve(sess)

    subset = [int(i) for i in np.flatnonzero(sess.best_mask)]
    sys.stdout.write(json.dumps({'op': 'result', 'subset': subset}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
