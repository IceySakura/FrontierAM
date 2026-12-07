#!/usr/bin/env python3
"""Strong human reference (r4/strong, 50-point anchor) for sfm-query-complexity v4.

Reference paper (anchors both program 50 and theory 50):
  D. Chakrabarty, P. Jain & P. Kothari, "Provable Submodular Minimization using Wolfe's
  Algorithm", NeurIPS (NIPS) 2014 (arXiv:1411.0095), analysing the Fujishige-Wolfe
  minimum-norm-point algorithm (Wolfe, Math. Program. 11, 1976; Fujishige, Math. Oper.
  Res. 5, 1980; Fujishige & Isotani, Pacific J. Optim. 7, 2011).

Frozen configuration (pre-registered public-only sweep winner CJK_18_fh_sing_r0_cf in
../SELECTION.md):
  - Full-history QR-stabilized Fujishige-Wolfe minimum-norm-point algorithm on B(f)
    (rank-safe QR + Gram eigendecomposition fallback; major_tol=1e-12, alpha_tol=1e-13,
    rank_tol=1e-12).
  - Singleton-sorted initial extreme vertex of B(f) (cached batched evaluation of all n
    singletons, followed by Edmonds greedy LMO).
  - Exact LSB-first bitmask caching across all oracle calls and batched eval_bits queries.
  - Fujishige level-set rounding (ls_reserve=0, coarse-to-fine level-set sweep along
    argsort(x) including {x < 0} and CJK14 Theorem 5 gap candidates on remaining queries
    after the final complete Edmonds chain).
  - Strictly NO 1-opt polish, NO two-stage contraction/zoom, NO incumbent block sweep.

Completely self-contained (Python stdlib + NumPy only).
"""
from __future__ import annotations

import base64
import json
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

    def cached_eval_one(self, mask: np.ndarray, reserve: int = 0) -> float | None:
        k = _mask_key(mask)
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


def _solve_wolfe_qp_full(
    B: np.ndarray,
    warm_w: np.ndarray | None,
    major_tol: float = 1e-12,
    alpha_tol: float = 1e-13,
    rank_tol: float = 1e-12,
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
    sess: _ProtocolSession,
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


def _fujishige_level_set_rounding(sess: _ProtocolSession, x: np.ndarray) -> None:
    """Fujishige (1980) / CJK14 Theorem 5 coarse-to-fine level-set rounding along argsort(x)."""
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

    if 1 <= k0 <= n - 1:
        sess.cached_eval_one(_prefix_mask(k0))
    if sess.remaining() <= 0:
        return

    gap_ks: list[int] = []
    if 1 <= k0 <= n - 1:
        diffs = np.diff(xs)
        pos_region = diffs[k0 - 1:]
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


def solve(sess: _ProtocolSession) -> None:
    """Frozen winning configuration CJK_18_fh_sing_r0_cf."""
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

    major_tol, alpha_tol, rank_tol = 1e-12, 1e-13, 1e-12
    reserve = 0

    eye = np.eye(n, dtype=np.bool_)
    vals, done = sess.cached_eval_batch(eye, max_new=max(0, sess.remaining() - reserve))
    ord0 = np.argsort(vals, kind='mergesort') if np.all(done) else rng.permutation(n)

    b0 = _edmonds_greedy_cached(sess, ord0, f_empty, f_all, reserve=reserve)
    if b0 is None:
        return

    bases = [b0]
    B = b0[:, None].copy()
    x, w_full = _solve_wolfe_qp_full(B, None, major_tol=major_tol, alpha_tol=alpha_tol, rank_tol=rank_tol)

    max_iters = max(40, 4 * (sess.budget // max(1, n)))
    for _ in range(max_iters):
        if sess.remaining() <= reserve:
            break
        order = np.argsort(x, kind='mergesort')
        q = _edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=reserve)
        if q is None:
            break

        if sess.remaining() > reserve:
            sess.cached_eval_one(x < 0.0, reserve=reserve)

        xx = float(x @ x)
        xq = float(x @ q)
        if xx - xq <= major_tol * max(1.0, xx):
            break

        if float(np.min(np.max(np.abs(B - q[:, None]), axis=0))) <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
            break

        bases.append(q)
        B = np.column_stack(bases)
        x, w_full = _solve_wolfe_qp_full(
            B, np.append(w_full, 0.0), major_tol=major_tol, alpha_tol=alpha_tol, rank_tol=rank_tol
        )

    _fujishige_level_set_rounding(sess, x)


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
