#!/usr/bin/env python3
"""Pre-registered published human SFM candidate algorithms for sfm-query-complexity v3 (r2).

Implements the exact 30 configurations across Tiers 1-5 plus the r1/weak anchor specified in
tasks/sfm-query-complexity/references/r2/SELECTION.md.

Completely self-contained (stdlib + NumPy only). Works identically with either an in-process
SFMOracle wrapper (for sweeping) or a stdin/stdout JSON-lines protocol session (for freezing).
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
# Bitmask utilities & Oracle Session abstraction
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
        """Send masks directly to oracle (no cache lookup, counts every row against budget)."""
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

    def cached_eval_one(self, mask: np.ndarray) -> float | None:
        k = mask_key(mask)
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
        """Evaluate masks using cache + within-batch deduplication.

        Returns (vals, evaluated_mask) where evaluated_mask[i] is True iff masks[i] was
        evaluated (from cache or oracle). Never exceeds min(remaining(), max_new).
        """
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
            batch_arr = np.asarray(to_eval_masks, dtype=np.bool_)
            res = self.eval_batch_raw(batch_arr)
            for k, v in zip(to_eval_keys, res):
                fv = float(v)
                self.cache[k] = fv
                for idx in pending_map[k]:
                    vals[idx] = fv
                    done[idx] = True

        return vals, done


def make_protocol_session(n: int, budget: int) -> OracleSession:
    def _raw(M: np.ndarray) -> np.ndarray:
        b = int(M.shape[0])
        sys.stdout.write(json.dumps({
            'op': 'eval_bits',
            'count': b,
            'bits_b64': pack_masks_b64(M),
        }) + '\n')
        sys.stdout.flush()
        rep_line = sys.stdin.readline()
        if not rep_line:
            raise EOFError('oracle closed connection')
        rep = json.loads(rep_line)
        if 'error' in rep:
            raise RuntimeError(f'oracle error: {rep["error"]}')
        return np.asarray(rep['values'], dtype=np.float64)
    return OracleSession(n=n, budget=budget, raw_eval_fn=_raw)


# ---------------------------------------------------------------------------
# Exact QR/SVD Wolfe Affine Solver, Weighted Simplex QP, and IRLS Master
# ---------------------------------------------------------------------------

def _wolfe_min_norm_affine_r1(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact copy of r1/strong's affine solver for bit-exact T1_01 reproduction."""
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


def _wolfe_min_norm_affine(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank-safe QR + eigendecomposition minimum-norm point in aff(S) for arbitrary (d, m)."""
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

    # Rank-deficient or m > d fallback via tiny m x m Gram eigendecomposition
    G = S.T @ S
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    max_ev = max(1.0, float(eigvals[-1])) if eigvals.size > 0 else 1.0
    thresh = 1e-12 * max_ev

    # Check if 0 lies in aff(S) (a null vector v of S with 1^T v != 0)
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


def solve_weighted_wolfe_qp(
    B: np.ndarray,
    inv_sqrt_d: np.ndarray | None = None,
    warm_w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Wolfe active-set QP: min_{w in Delta_K} 0.5 * ||diag(inv_sqrt_d) B w||_2^2.

    Returns (x = B @ w, w in Delta_K).
    """
    n, K = B.shape
    if K == 1:
        w = np.array([1.0], dtype=np.float64)
        return B[:, 0].copy(), w

    Bt = B if inv_sqrt_d is None else (inv_sqrt_d[:, None] * B)

    # Warm-start corral from warm_w if valid, else best single vertex
    if warm_w is not None and len(warm_w) == K:
        keep = np.flatnonzero(warm_w > 1e-12)
        if keep.size > 0:
            corral = [int(i) for i in keep]
            wc = warm_w[keep].astype(np.float64, copy=True)
            wc /= float(np.sum(wc))
        else:
            norms2 = np.einsum('ij,ij->j', Bt, Bt)
            j0 = int(np.argmin(norms2))
            corral = [j0]
            wc = np.array([1.0], dtype=np.float64)
    else:
        norms2 = np.einsum('ij,ij->j', Bt, Bt)
        j0 = int(np.argmin(norms2))
        corral = [j0]
        wc = np.array([1.0], dtype=np.float64)

    xt = Bt[:, corral] @ wc

    # If warm-started with > 1 vertices, first settle onto optimal corral face
    def _minor_cycles(corral_loc: list[int], wc_loc: np.ndarray) -> tuple[list[int], np.ndarray, np.ndarray]:
        xt_loc = Bt[:, corral_loc] @ wc_loc
        for _ in range(max(40, 4 * len(corral_loc))):
            S = Bt[:, corral_loc]
            y, alpha = _wolfe_min_norm_affine(S)
            if np.all(alpha > 1e-13):
                wc_loc = alpha / float(np.sum(alpha))
                xt_loc = S @ wc_loc
                break
            neg = alpha <= 1e-13
            denom = wc_loc[neg] - alpha[neg]
            valid = denom > 1e-15
            if not np.any(valid):
                wc_loc = np.maximum(alpha, 0.0)
                s_w = float(np.sum(wc_loc))
                if s_w <= 1e-15:
                    wc_loc = np.full(len(corral_loc), 1.0 / len(corral_loc), dtype=np.float64)
                else:
                    wc_loc /= s_w
                xt_loc = S @ wc_loc
                break
            theta = max(0.0, min(1.0, float(np.min(wc_loc[neg][valid] / denom[valid]))))
            wc_loc = wc_loc + theta * (alpha - wc_loc)
            keep_m = wc_loc > 1e-13
            if not np.any(keep_m):
                keep_m[int(np.argmax(wc_loc))] = True
            corral_loc = [corral_loc[i] for i in range(len(corral_loc)) if keep_m[i]]
            wc_loc = wc_loc[keep_m]
            wc_loc /= float(np.sum(wc_loc))
            xt_loc = Bt[:, corral_loc] @ wc_loc
        return corral_loc, wc_loc, xt_loc

    if len(corral) > 1:
        corral, wc, xt = _minor_cycles(corral, wc)

    max_outer = max(120, 8 * K)
    for _ in range(max_outer):
        dots = Bt.T @ xt
        j_best = int(np.argmin(dots))
        xt_norm2 = float(xt @ xt)
        gap = xt_norm2 - float(dots[j_best])
        if gap <= 1e-13 * max(1.0, xt_norm2):
            break
        if j_best in corral:
            # Already in corral; perform exact pairwise/FW fallback step to guarantee progress
            q = Bt[:, j_best]
            dvec = q - xt
            d2 = float(dvec @ dvec)
            if d2 <= 1e-24:
                break
            step = max(0.0, min(1.0, float(-xt @ dvec) / d2))
            if step <= 1e-14:
                break
            wc = (1.0 - step) * wc
            pos_j = corral.index(j_best)
            wc[pos_j] += step
            wc /= float(np.sum(wc))
            xt = Bt[:, corral] @ wc
            continue

        corral.append(j_best)
        wc = np.append(wc, 0.0)
        prev_norm2 = xt_norm2
        corral_new, wc_new, xt_new = _minor_cycles(corral, wc)
        if float(xt_new @ xt_new) > prev_norm2 + 1e-10 * max(1.0, prev_norm2):
            # Numerical safeguard: revert to exact FW line search toward j_best
            corral.pop()
            wc = wc[:-1]
            q = Bt[:, j_best]
            dvec = q - xt
            d2 = float(dvec @ dvec)
            if d2 > 1e-24:
                step = max(0.0, min(1.0, float(-xt @ dvec) / d2))
                if step > 1e-14:
                    corral.append(j_best)
                    wc = np.append((1.0 - step) * wc, step)
                    wc /= float(np.sum(wc))
                    xt = Bt[:, corral] @ wc
            break
        corral, wc, xt = corral_new, wc_new, xt_new

    w_full = np.zeros(K, dtype=np.float64)
    w_full[corral] = wc
    w_full /= float(np.sum(w_full))
    x = B @ w_full
    return x, w_full


def _separable_grad_and_omega(
    x: np.ndarray,
    obj_kind: str,
    param: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (grad Psi(x), quadratic majorizer weight omega_i = Psi'_i(x_i) / x_i)."""
    if obj_kind == 'logcosh':
        # Psi(x) = sum_i mu_i * log cosh(x_i / (2 * mu_i))
        # grad_i = 0.5 * tanh(x_i / (2 * mu_i))
        # omega_i = tanh(|x_i| / (2 * mu_i)) / (2 * |x_i|)
        mu = param  # scalar float or (n,) array > 0
        ax = np.abs(x)
        two_mu = 2.0 * mu
        u = ax / two_mu
        grad = 0.5 * np.tanh(x / two_mu)
        small = u < 1e-4
        u_safe = np.where(small, 1.0, u)
        omega_big = np.tanh(u_safe) / np.where(small, 1.0, 2.0 * ax)
        u2 = u * u
        omega_small = (1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2) / (4.0 * mu)
        omega = np.where(small, omega_small, omega_big)
        return grad, omega

    if obj_kind == 'phuber':
        # Psi(x) = sum_i sqrt(x_i^2 + mu^2)
        mu = float(param)
        denom = np.sqrt(x * x + mu * mu)
        grad = x / denom
        omega = 1.0 / denom
        return grad, omega

    if obj_kind == 'lp14':
        # Psi(x) = (1/p) * sum_i (x_i^2 + eps^2)^(p/2), p = 1.4
        eps = float(param)
        r2 = x * x + eps * eps
        omega = np.power(r2, 0.7 - 1.0)  # r2^(-0.3)
        grad = x * omega
        return grad, omega

    raise ValueError(f'unknown separable objective {obj_kind!r}')


def solve_irls_separable(
    B: np.ndarray,
    obj_kind: str,
    param: Any,
    warm_w: np.ndarray | None = None,
    max_irls: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic MM / IRLS solver for strictly convex separable Psi(x) over conv(B)."""
    n, K = B.shape
    if K == 1:
        w = np.array([1.0], dtype=np.float64)
        return B[:, 0].copy(), w

    if warm_w is not None and len(warm_w) == K:
        w = np.maximum(warm_w.astype(np.float64, copy=True), 0.0)
        sw = float(np.sum(w))
        w = (w / sw) if sw > 1e-15 else np.full(K, 1.0 / K, dtype=np.float64)
    else:
        w = np.full(K, 1.0 / K, dtype=np.float64)

    x = B @ w
    for _ in range(max_irls):
        grad, omega = _separable_grad_and_omega(x, obj_kind, param)
        # Check Frank-Wolfe gap over conv(B)
        dots = grad @ B
        gx = float(grad @ x)
        fw_gap = gx - float(np.min(dots))
        scale = max(1.0, abs(gx), float(np.linalg.norm(grad) * np.linalg.norm(x)))
        if fw_gap <= 1e-9 * scale:
            break

        max_om = float(np.max(omega))
        if max_om <= 0.0 or not math.isfinite(max_om):
            break
        omega_clamped = np.maximum(omega, 1e-12 * max_om)
        # Normalize weights so median is O(1) for QR conditioning
        med_om = float(np.median(omega_clamped))
        inv_sqrt_d = np.sqrt(omega_clamped / (med_om if med_om > 1e-30 else max_om))
        x_new, w_new = solve_weighted_wolfe_qp(B, inv_sqrt_d=inv_sqrt_d, warm_w=w)
        dx = float(np.linalg.norm(x_new - x))
        x, w = x_new, w_new
        if dx <= 1e-12 * max(1.0, float(np.linalg.norm(x))):
            break

    return x, w


# ---------------------------------------------------------------------------
# Edmonds Greedy Oracles (Full Space & Contraction-Restriction Minor)
# ---------------------------------------------------------------------------

def edmonds_greedy_cached(
    sess: OracleSession,
    order: np.ndarray,
    f_empty: float,
    f_all: float,
    reserve: int = 0,
) -> np.ndarray | None:
    """Cached batched Edmonds greedy chain strictly preserving `reserve` queries."""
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


def edmonds_greedy_minor_cached(
    sess: OracleSession,
    L_mask: np.ndarray,
    M_idx: np.ndarray,
    ord_m: np.ndarray,
    f_L: float,
    f_LM: float,
    reserve: int = 0,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Cached batched Edmonds greedy chain on minor f_L^M(T) = f(L u T) - f(L).

    Returns (b_M or None, best_prefix_full_mask, best_prefix_f_val).
    """
    m = int(M_idx.size)
    if m == 0:
        return np.zeros(0, dtype=np.float64), L_mask.copy(), f_L
    if m == 1:
        b = np.array([f_LM - f_L], dtype=np.float64)
        if f_LM < f_L:
            bm = L_mask.copy()
            bm[M_idx[0]] = True
            return b, bm, f_LM
        return b, L_mask.copy(), f_L

    prefixes_to_eval: list[np.ndarray] = []
    prefix_positions: list[int] = []
    prefix_keys: list[bytes] = []
    prefix_vals = np.empty(m - 1, dtype=np.float64)

    mask = L_mask.copy()
    cache = sess.cache
    for pos in range(m - 1):
        mask[M_idx[ord_m[pos]]] = True
        k = mask_key(mask)
        if k in cache:
            prefix_vals[pos] = cache[k]
        else:
            prefixes_to_eval.append(mask.copy())
            prefix_positions.append(pos)
            prefix_keys.append(k)

    need = len(prefixes_to_eval)
    if need > sess.remaining() - reserve:
        return None, None, float('inf')

    if need > 0:
        vals = sess.eval_batch_raw(np.asarray(prefixes_to_eval, dtype=np.bool_))
        for pos, k, v in zip(prefix_positions, prefix_keys, vals):
            fv = float(v)
            cache[k] = fv
            prefix_vals[pos] = fv

    b = np.empty(m, dtype=np.float64)
    prev = f_L
    best_p_val = f_L
    best_p_pos = -1
    for pos in range(m - 1):
        cur = prefix_vals[pos]
        b[ord_m[pos]] = cur - prev
        if cur < best_p_val:
            best_p_val = cur
            best_p_pos = pos
        prev = cur
    b[ord_m[m - 1]] = f_LM - prev
    if f_LM < best_p_val:
        best_p_val = f_LM
        best_p_pos = m - 1

    best_p_mask = L_mask.copy()
    if best_p_pos >= 0:
        best_p_mask[M_idx[ord_m[:best_p_pos + 1]]] = True
    return b, best_p_mask, best_p_val


# ---------------------------------------------------------------------------
# Exact Edmonds Duality-Gap Safe Screening
# ---------------------------------------------------------------------------

def update_safe_screening(
    x: np.ndarray,
    best_val: float,
    fixed_in: np.ndarray,
    fixed_out: np.ndarray,
) -> tuple[bool, float]:
    """Exact Edmonds duality-gap safe screening.

    Returns (exact_opt_certified, gap).
    """
    lb = float(np.sum(x[x < 0.0]))
    gap = best_val - lb
    tol = 1e-8 * max(1.0, abs(best_val), abs(lb))
    if gap <= tol:
        return True, max(0.0, gap)
    g_safe = gap + tol
    new_in = (x < -g_safe) & (~fixed_out)
    new_out = (x > g_safe) & (~fixed_in)
    fixed_in |= new_in
    fixed_out |= new_out
    if np.all(fixed_in | fixed_out):
        return True, gap
    return False, gap


# ---------------------------------------------------------------------------
# Shared Rounding & Polish Blocks
# ---------------------------------------------------------------------------

def level_set_sweep(
    sess: OracleSession,
    score: np.ndarray,
    max_queries: int = 40,
    L_mask: np.ndarray | None = None,
    M_idx: np.ndarray | None = None,
) -> None:
    """Coarse-to-fine level-set rounding sweep (<= 40 uncached queries)."""
    if sess.remaining() <= 0 or max_queries <= 0:
        return
    m = int(score.size)
    if m <= 1:
        return

    order = np.argsort(score, kind='mergesort')
    k0 = int(np.sum(score < 0.0))

    def _build_mask(k: int) -> np.ndarray:
        if L_mask is None or M_idx is None:
            mk = np.zeros(sess.n, dtype=np.bool_)
            mk[order[:k]] = True
            return mk
        mk = L_mask.copy()
        mk[M_idx[order[:k]]] = True
        return mk

    coarse_set: set[int] = set()
    for delta in (-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16):
        kk = k0 + delta
        if 1 <= kk <= m - 1:
            coarse_set.add(kk)
    if m >= 3:
        qs = np.round(np.linspace(0.10 * m, 0.90 * m, 16)).astype(int)
        for qk in qs:
            kk = int(max(1, min(m - 1, int(qk))))
            coarse_set.add(kk)
    coarse_ks = sorted(coarse_set)
    if not coarse_ks:
        return

    used_before = sess.used
    coarse_masks = np.asarray([_build_mask(k) for k in coarse_ks], dtype=np.bool_)
    c_vals, c_done = sess.cached_eval_batch(coarse_masks, max_new=max_queries)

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
        fine_masks = np.asarray([_build_mask(k) for k in fine_ks], dtype=np.bool_)
        sess.cached_eval_batch(fine_masks, max_new=rem_sweep)


def block_sweep(
    sess: OracleSession,
    score: np.ndarray,
    fixed_in: np.ndarray | None = None,
    fixed_out: np.ndarray | None = None,
) -> None:
    """Incumbent-anchored cumulative block sweep (<= 16 queries, single batch)."""
    if sess.remaining() <= 0:
        return
    cur = sess.best_mask.copy()
    n = sess.n

    out_mask = ~cur
    if fixed_out is not None:
        out_mask &= (~fixed_out)
    out_idx = np.flatnonzero(out_mask)
    if out_idx.size > 0:
        out_idx = out_idx[np.argsort(score[out_idx], kind='mergesort')]

    in_mask = cur.copy()
    if fixed_in is not None:
        in_mask &= (~fixed_in)
    in_idx = np.flatnonzero(in_mask)
    if in_idx.size > 0:
        in_idx = in_idx[np.argsort(-score[in_idx], kind='mergesort')]

    ks = (2, 3, 4, 6, 8, 12, 16, 24)
    cands: list[np.ndarray] = []
    for k in ks:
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


def guided_1opt(
    sess: OracleSession,
    score: np.ndarray,
    fixed_in: np.ndarray | None = None,
    fixed_out: np.ndarray | None = None,
) -> None:
    """MNP-guided boundary-first sequential 1-opt polish."""
    cur = sess.best_mask.copy()
    cur_val = sess.best_val
    n = sess.n
    while sess.remaining() > 0:
        improved = False
        flip_score = np.where(cur, -score, score)
        order = np.argsort(flip_score, kind='mergesort')
        for idx in order:
            i = int(idx)
            if sess.remaining() <= 0:
                break
            if cur[i] and fixed_in is not None and fixed_in[i]:
                continue
            if (not cur[i]) and fixed_out is not None and fixed_out[i]:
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


def random_1opt(sess: OracleSession, rng: np.random.Generator) -> None:
    """Cached random-order sequential 1-opt polish."""
    cur = sess.best_mask.copy()
    cur_val = sess.best_val
    n = sess.n
    while sess.remaining() > 0:
        improved = False
        for idx in rng.permutation(n):
            i = int(idx)
            if sess.remaining() <= 0:
                break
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


def mmin_round(
    sess: OracleSession,
    cur_mask: np.ndarray,
    cur_val: float,
    score: np.ndarray | None = None,
    fixed_in: np.ndarray | None = None,
    fixed_out: np.ndarray | None = None,
) -> tuple[np.ndarray, float, bool, bool, dict[int, float], dict[int, float]]:
    """One alternating MMin-I (grow) + MMin-II (shrink) majorization round (IJB13).

    Returns (new_mask, new_val, changed, fully_checked_local_min, add_margs, rem_margs).
    """
    cur = cur_mask.copy()
    val = float(cur_val)
    add_margs: dict[int, float] = {}
    rem_margs: dict[int, float] = {}
    grew = False
    shrank = False
    complete_grow = False
    complete_shrink = False

    # --- MMin-I (Grow) ---
    if sess.remaining() > 0:
        out_m = ~cur
        if fixed_out is not None:
            out_m &= (~fixed_out)
        out_idx = np.flatnonzero(out_m)
        if score is not None and out_idx.size > 1:
            out_idx = out_idx[np.argsort(score[out_idx], kind='mergesort')]

        if out_idx.size == 0:
            complete_grow = True
        else:
            masks = np.repeat(cur[None, :], out_idx.size, axis=0)
            masks[np.arange(out_idx.size), out_idx] = True
            # Count how many are uncached to reserve 1 query for combined union if needed
            uncached_cnt = sum(1 for mk in masks if mask_key(mk) not in sess.cache)
            rem_now = sess.remaining()
            reserve_union = 1 if (uncached_cnt >= rem_now and rem_now >= 2) else 0
            vals, done = sess.cached_eval_batch(masks, max_new=rem_now - reserve_union)
            complete_grow = bool(np.all(done))

            improving: list[tuple[int, float]] = []
            for pos, j_arr in enumerate(out_idx):
                if done[pos]:
                    j = int(j_arr)
                    vj = float(vals[pos])
                    add_margs[j] = vj - val
                    if vj < val - 1e-12:
                        improving.append((j, vj))

            if len(improving) == 1:
                j0, v0 = improving[0]
                cur[j0] = True
                val = v0
                grew = True
            elif len(improving) >= 2:
                cand = cur.copy()
                for j, _ in improving:
                    cand[j] = True
                vc = sess.cached_eval_one(cand)
                best_j, best_vj = min(improving, key=lambda kv: kv[1])
                if vc is not None and vc <= best_vj + 1e-12 and vc < val - 1e-12:
                    cur, val = cand, vc
                    grew = True
                elif best_vj < val - 1e-12:
                    cur[best_j] = True
                    val = best_vj
                    grew = True
            elif reserve_union == 1 and not complete_grow and sess.remaining() > 0:
                # No union needed; evaluate the last held-back mask
                vals2, done2 = sess.cached_eval_batch(masks, max_new=sess.remaining())
                complete_grow = bool(np.all(done2))
                for pos, j_arr in enumerate(out_idx):
                    if done2[pos] and int(j_arr) not in add_margs:
                        j = int(j_arr)
                        vj = float(vals2[pos])
                        add_margs[j] = vj - val
                        if vj < val - 1e-12:
                            cur[j] = True
                            val = vj
                            grew = True

    # --- MMin-II (Shrink) ---
    if sess.remaining() > 0:
        in_m = cur.copy()
        if fixed_in is not None:
            in_m &= (~fixed_in)
        in_idx = np.flatnonzero(in_m)
        if score is not None and in_idx.size > 1:
            in_idx = in_idx[np.argsort(-score[in_idx], kind='mergesort')]

        if in_idx.size == 0:
            complete_shrink = True
        else:
            masks = np.repeat(cur[None, :], in_idx.size, axis=0)
            masks[np.arange(in_idx.size), in_idx] = False
            uncached_cnt = sum(1 for mk in masks if mask_key(mk) not in sess.cache)
            rem_now = sess.remaining()
            reserve_inter = 1 if (uncached_cnt >= rem_now and rem_now >= 2) else 0
            vals, done = sess.cached_eval_batch(masks, max_new=rem_now - reserve_inter)
            complete_shrink = bool(np.all(done))

            improving_r: list[tuple[int, float]] = []
            for pos, j_arr in enumerate(in_idx):
                if done[pos]:
                    j = int(j_arr)
                    vj = float(vals[pos])
                    rem_margs[j] = val - vj
                    if vj < val - 1e-12:
                        improving_r.append((j, vj))

            if len(improving_r) == 1:
                j0, v0 = improving_r[0]
                cur[j0] = False
                val = v0
                shrank = True
            elif len(improving_r) >= 2:
                cand = cur.copy()
                for j, _ in improving_r:
                    cand[j] = False
                vc = sess.cached_eval_one(cand)
                best_j, best_vj = min(improving_r, key=lambda kv: kv[1])
                if vc is not None and vc <= best_vj + 1e-12 and vc < val - 1e-12:
                    cur, val = cand, vc
                    shrank = True
                elif best_vj < val - 1e-12:
                    cur[best_j] = False
                    val = best_vj
                    shrank = True
            elif reserve_inter == 1 and not complete_shrink and sess.remaining() > 0:
                vals2, done2 = sess.cached_eval_batch(masks, max_new=sess.remaining())
                complete_shrink = bool(np.all(done2))
                for pos, j_arr in enumerate(in_idx):
                    if done2[pos] and int(j_arr) not in rem_margs:
                        j = int(j_arr)
                        vj = float(vals2[pos])
                        rem_margs[j] = val - vj
                        if vj < val - 1e-12:
                            cur[j] = False
                            val = vj
                            shrank = True

    changed = grew or shrank
    fully_local_min = (not changed) and complete_grow and complete_shrink
    return cur, val, changed, fully_local_min, add_margs, rem_margs


# ---------------------------------------------------------------------------
# Generic Full-History FCFW Runner (Full Space & Submodular Minor)
# ---------------------------------------------------------------------------

def _compute_spread_weights(B: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Compute scale-invariant spread s_i = max(span_i, 0.1 * med(span)), normalized by median."""
    span = np.max(B, axis=1) - np.min(B, axis=1)
    med_span = float(np.median(span))
    if med_span <= 1e-12:
        med_span = max(float(np.mean(span)), 1e-6)
    s = np.maximum(span, 0.1 * med_span)
    if power == 0.0:
        return s  # raw unnormalized s_i (e.g. for logcosh_coord mu_i = 0.5 * s_i)
    med_s = float(np.median(s))
    s_norm = s / (med_s if med_s > 1e-12 else 1.0)
    if power == 1.0:
        return s_norm
    if power == 0.5:
        return np.sqrt(s_norm)
    if power == 2.0:
        return s_norm * s_norm
    return np.power(s_norm, power)


def _solve_fcfw_master(
    B: np.ndarray,
    method: str,
    sigma_0: float,
    warm_w: np.ndarray | None = None,
    fixed_d: np.ndarray | None = None,
    warm_spread: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve the FCFW master problem over conv(B).

    Returns (x, w, score_for_lmo_and_rounding, grad_for_fw_gap).
    """
    n, K = B.shape
    if method == 'l2':
        x, w = solve_weighted_wolfe_qp(B, inv_sqrt_d=None, warm_w=warm_w)
        return x, w, x, x

    if method in ('wmnp_lin', 'wmnp_sqrt', 'wmnp_var', 'wmnp_fixed'):
        if method == 'wmnp_fixed' and fixed_d is not None:
            d = fixed_d
        elif K >= 2:
            pwr = {'wmnp_lin': 1.0, 'wmnp_sqrt': 0.5, 'wmnp_var': 2.0}[method]
            d = _compute_spread_weights(B, power=pwr)
        elif warm_spread is not None:
            d = warm_spread
        else:
            d = np.ones(n, dtype=np.float64)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        x, w = solve_weighted_wolfe_qp(B, inv_sqrt_d=inv_sqrt_d, warm_w=warm_w)
        score = x / np.maximum(d, 1e-12)
        return x, w, score, score

    if method in ('logcosh_g05', 'logcosh_g15'):
        gamma = 0.5 if method == 'logcosh_g05' else 1.5
        mu = max(1e-9, gamma * sigma_0)
        x, w = solve_irls_separable(B, 'logcosh', mu, warm_w=warm_w)
        grad, _ = _separable_grad_and_omega(x, 'logcosh', mu)
        return x, w, x, grad

    if method == 'logcosh_coord':
        if K >= 2:
            s_raw = _compute_spread_weights(B, power=0.0)
            mu = np.maximum(1e-9, 0.5 * s_raw)
        elif warm_spread is not None:
            mu = np.maximum(1e-9, 0.5 * warm_spread)
        else:
            mu = np.full(n, max(1e-9, 0.5 * sigma_0), dtype=np.float64)
        x, w = solve_irls_separable(B, 'logcosh', mu, warm_w=warm_w)
        grad, _ = _separable_grad_and_omega(x, 'logcosh', mu)
        score = x / mu
        return x, w, score, grad

    if method == 'phuber_anneal':
        t = max(1, K - 1)
        mu_t = max(1e-9, 2.0 * sigma_0 * (0.7 ** (t - 1)))
        x, w = solve_irls_separable(B, 'phuber', mu_t, warm_w=warm_w)
        grad, _ = _separable_grad_and_omega(x, 'phuber', mu_t)
        return x, w, x, grad

    if method == 'lp14':
        eps = max(1e-9, 1e-2 * sigma_0)
        x, w = solve_irls_separable(B, 'lp14', eps, warm_w=warm_w)
        grad, _ = _separable_grad_and_omega(x, 'lp14', eps)
        return x, w, x, grad

    raise ValueError(f'unknown FCFW method {method!r}')


def run_fcfw_full(
    sess: OracleSession,
    f_empty: float,
    f_all: float,
    method: str,
    init_orders: list[np.ndarray],
    reserve: int,
    budget_cap: int | None = None,
    fixed_d: np.ndarray | None = None,
    use_safe_screening: bool = True,
    initial_bases: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run full-history FCFW on full ground set V.

    `budget_cap` is the maximum cumulative `sess.used` allowed in this stage (defaults to `sess.budget - reserve`).
    """
    n = sess.n
    eff_reserve = reserve if budget_cap is None else max(reserve, sess.budget - budget_cap)
    fixed_in = np.zeros(n, dtype=np.bool_)
    fixed_out = np.zeros(n, dtype=np.bool_)

    bases: list[np.ndarray] = list(initial_bases) if initial_bases else []
    for ord0 in init_orders:
        b = edmonds_greedy_cached(sess, ord0, f_empty, f_all, reserve=eff_reserve)
        if b is None:
            break
        bases.append(b)

    if not bases:
        z = np.zeros(n, dtype=np.float64)
        return {
            'x': z, 'score': z, 'B': None, 'fixed_in': fixed_in, 'fixed_out': fixed_out,
            'sigma_0': 1.0, 'spread': np.ones(n, dtype=np.float64), 'exact_opt': False,
        }

    b0 = bases[0]
    sigma_0 = float(np.median(np.abs(b0)))
    if sigma_0 <= 1e-12:
        sigma_0 = max(float(np.mean(np.abs(b0))), 1e-6)

    B = np.column_stack(bases)
    x, w, score, grad = _solve_fcfw_master(B, method, sigma_0, warm_w=None, fixed_d=fixed_d)

    exact_opt = False
    if use_safe_screening:
        exact_opt, _ = update_safe_screening(x, sess.best_val, fixed_in, fixed_out)

    fw_tol = 1e-8 if method in ('logcosh_g05', 'logcosh_g15', 'logcosh_coord', 'lp14') else 1e-12
    max_iters = max(40, 4 * (sess.budget // max(1, n)))
    it_cnt = 0
    while not exact_opt and sess.remaining() > eff_reserve and it_cnt < max_iters:
        it_cnt += 1
        order = np.argsort(score, kind='mergesort')
        q = edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=eff_reserve)
        if q is None:
            break

        # Evaluate negative threshold {score < 0} (usually already cached as prefix of order!)
        if sess.remaining() > eff_reserve:
            sess.cached_eval_one(score < 0.0)

        # Check FW optimality gap (skip early stop on phuber_anneal while mu is annealing)
        gx = float(grad @ x)
        gq = float(grad @ q)
        fw_scale = max(1.0, abs(gx), float(np.linalg.norm(grad) * np.linalg.norm(x)))
        if method != 'phuber_anneal' and (gx - gq <= fw_tol * fw_scale):
            break

        # Stop if LMO returned a base already in conv(B) (exact optimum on B(f) within master tol)
        q_dist = float(np.min(np.max(np.abs(B - q[:, None]), axis=0)))
        if q_dist <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
            if method != 'phuber_anneal':
                break
            x, w, score, grad = _solve_fcfw_master(B, method, sigma_0, warm_w=w, fixed_d=fixed_d)
            continue

        bases.append(q)
        B = np.column_stack(bases)
        warm_w = np.append(w, 0.0)
        x, w, score, grad = _solve_fcfw_master(B, method, sigma_0, warm_w=warm_w, fixed_d=fixed_d)

        if use_safe_screening:
            exact_opt, _ = update_safe_screening(x, sess.best_val, fixed_in, fixed_out)
            # If >= 20% of ground set is certified exact and we can afford minor chains,
            # finish this stage directly on the exact certified minor f_{fixed_in}^{free}!
            n_fixed = int(np.sum(fixed_in | fixed_out))
            n_free = n - n_fixed
            if (not exact_opt) and n_fixed >= max(16, int(0.20 * n)) and n_free >= 2:
                free_idx = np.flatnonzero(~(fixed_in | fixed_out))
                if sess.remaining() - eff_reserve >= n_free + 1:
                    sp_pwr = 0.0 if method == 'logcosh_coord' else 1.0
                    minor_res = run_fcfw_minor(
                        sess=sess,
                        L_mask=fixed_in.copy(),
                        M_idx=free_idx,
                        method=method,
                        init_score=score[free_idx],
                        reserve=eff_reserve,
                        fixed_d=(fixed_d[free_idx] if fixed_d is not None else None),
                        warm_spread=(_compute_spread_weights(B, power=sp_pwr)[free_idx] if B.shape[1] >= 2 else None),
                    )
                    if minor_res['score'] is not None:
                        score = score.copy()
                        score[free_idx] = minor_res['score']
                        x = x.copy()
                        x[free_idx] = minor_res['x']
                    break

    if sess.remaining() > 0:
        sess.cached_eval_one(score < 0.0)

    spread = _compute_spread_weights(B, power=1.0) if B.shape[1] >= 2 else np.ones(n, dtype=np.float64)
    return {
        'x': x,
        'score': score,
        'B': B,
        'fixed_in': fixed_in,
        'fixed_out': fixed_out,
        'sigma_0': sigma_0,
        'spread': spread,
        'exact_opt': exact_opt,
    }


def run_fcfw_minor(
    sess: OracleSession,
    L_mask: np.ndarray,
    M_idx: np.ndarray,
    method: str,
    init_score: np.ndarray,
    reserve: int,
    budget_cap: int | None = None,
    fixed_d: np.ndarray | None = None,
    warm_spread: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run full-history FCFW on exact submodular minor f_L^M(T) = f(L u T) - f(L)."""
    m = int(M_idx.size)
    eff_reserve = reserve if budget_cap is None else max(reserve, sess.budget - budget_cap)
    if m == 0:
        return {'x': np.zeros(0), 'score': np.zeros(0), 'B': None, 'spread': np.zeros(0)}

    # Evaluate/cache endpoints f(L) and f(L u M)
    LM_mask = L_mask.copy()
    LM_mask[M_idx] = True
    f_L = sess.cached_eval_one(L_mask)
    if f_L is None:
        return {'x': init_score.copy(), 'score': init_score.copy(), 'B': None, 'spread': np.ones(m)}
    f_LM = sess.cached_eval_one(LM_mask)
    if f_LM is None:
        return {'x': init_score.copy(), 'score': init_score.copy(), 'B': None, 'spread': np.ones(m)}

    if m == 1:
        x1 = np.array([f_LM - f_L], dtype=np.float64)
        return {'x': x1, 'score': x1, 'B': x1[:, None], 'spread': np.ones(1)}

    ord0 = np.argsort(init_score, kind='mergesort')
    b0, _, _ = edmonds_greedy_minor_cached(sess, L_mask, M_idx, ord0, f_L, f_LM, reserve=eff_reserve)
    if b0 is None:
        return {'x': init_score.copy(), 'score': init_score.copy(), 'B': None, 'spread': np.ones(m)}

    sigma_0 = float(np.median(np.abs(b0)))
    if sigma_0 <= 1e-12:
        sigma_0 = max(float(np.mean(np.abs(b0))), 1e-6)

    bases = [b0]
    B = b0[:, None].copy()
    x, w, score, grad = _solve_fcfw_master(
        B, method, sigma_0, warm_w=None, fixed_d=fixed_d, warm_spread=warm_spread
    )

    fw_tol = 1e-8 if method in ('logcosh_g05', 'logcosh_g15', 'logcosh_coord', 'lp14') else 1e-12
    max_iters = max(40, 4 * (sess.budget // max(1, m)))
    it_cnt = 0
    while sess.remaining() > eff_reserve and it_cnt < max_iters:
        it_cnt += 1
        ord_m = np.argsort(score, kind='mergesort')
        q, _, _ = edmonds_greedy_minor_cached(sess, L_mask, M_idx, ord_m, f_L, f_LM, reserve=eff_reserve)
        if q is None:
            break

        if sess.remaining() > eff_reserve:
            tm = L_mask.copy()
            tm[M_idx[score < 0.0]] = True
            sess.cached_eval_one(tm)

        gx = float(grad @ x)
        gq = float(grad @ q)
        fw_scale = max(1.0, abs(gx), float(np.linalg.norm(grad) * np.linalg.norm(x)))
        if method != 'phuber_anneal' and (gx - gq <= fw_tol * fw_scale):
            break

        q_dist = float(np.min(np.max(np.abs(B - q[:, None]), axis=0)))
        if q_dist <= 1e-10 * max(1.0, float(np.max(np.abs(q)))):
            if method != 'phuber_anneal':
                break
            x, w, score, grad = _solve_fcfw_master(
                B, method, sigma_0, warm_w=w, fixed_d=fixed_d, warm_spread=warm_spread
            )
            continue

        bases.append(q)
        B = np.column_stack(bases)
        warm_w = np.append(w, 0.0)
        x, w, score, grad = _solve_fcfw_master(
            B, method, sigma_0, warm_w=warm_w, fixed_d=fixed_d, warm_spread=warm_spread
        )

    if sess.remaining() > 0:
        tm = L_mask.copy()
        tm[M_idx[score < 0.0]] = True
        sess.cached_eval_one(tm)

    spread = _compute_spread_weights(B, power=1.0) if B.shape[1] >= 2 else (
        warm_spread if warm_spread is not None else np.ones(m, dtype=np.float64)
    )
    return {'x': x, 'score': score, 'B': B, 'spread': spread}


def partition_zoom_in(
    score: np.ndarray,
    target_active: int,
    fixed_in: np.ndarray | None = None,
    fixed_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition {0..m-1} into (L_bool, M_idx, R_bool) keeping >= 15% of each sign class active."""
    m = int(score.size)
    fin = np.zeros(m, dtype=np.bool_) if fixed_in is None else fixed_in.copy()
    fout = np.zeros(m, dtype=np.bool_) if fixed_out is None else fixed_out.copy()
    free = ~(fin | fout)

    neg_idx = np.flatnonzero(free & (score < 0.0))
    pos_idx = np.flatnonzero(free & (score >= 0.0))
    # Sort neg ascending (most negative first -> contract prefix)
    neg_idx = neg_idx[np.argsort(score[neg_idx], kind='mergesort')]
    # Sort pos descending (most positive first -> delete prefix)
    pos_idx = pos_idx[np.argsort(-score[pos_idx], kind='mergesort')]

    n_neg = int(neg_idx.size)
    n_pos = int(pos_idx.size)
    n_free = n_neg + n_pos

    m_target = max(4, min(n_free, int(target_active)))
    if n_free <= m_target:
        M_idx = np.sort(np.concatenate([neg_idx, pos_idx]))
        return fin, M_idx, fout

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

    L_bool = fin.copy()
    R_bool = fout.copy()
    if n_neg - m_neg > 0:
        L_bool[neg_idx[:n_neg - m_neg]] = True
    if n_pos - m_pos > 0:
        R_bool[pos_idx[:n_pos - m_pos]] = True
    M_idx = np.sort(np.concatenate([neg_idx[n_neg - m_neg:], pos_idx[n_pos - m_pos:]]))
    return L_bool, M_idx, R_bool


# ---------------------------------------------------------------------------
# Helpers for init endpoints
# ---------------------------------------------------------------------------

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
# Anchor: exact r1/weak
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
# Tier 1: Baseline & MNP Rounding / Polish / Full-History Foundations
# ---------------------------------------------------------------------------

def run_T1_01_r1_strong(sess: OracleSession) -> None:
    """Bit-exact reproduction of r1/strong/solve.py."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep

    def _edmonds_r1(order: np.ndarray) -> np.ndarray | None:
        prefixes_to_eval = []
        prefix_positions = []
        prefix_keys = []
        prefix_vals = np.empty(n - 1, dtype=np.float64)
        mask = np.zeros(n, dtype=np.bool_)
        for pos in range(n - 1):
            mask[order[pos]] = True
            k = mask_key(mask)
            if k in sess.cache:
                prefix_vals[pos] = sess.cache[k]
            else:
                prefixes_to_eval.append(mask.copy())
                prefix_positions.append(pos)
                prefix_keys.append(k)
        need = len(prefixes_to_eval)
        if need > sess.remaining():
            if sess.remaining() > 0 and need > 0:
                take = sess.remaining()
                vals = sess.eval_batch_raw(np.asarray(prefixes_to_eval[:take], dtype=np.bool_))
                for k, v in zip(prefix_keys[:take], vals):
                    sess.cache[k] = float(v)
            return None
        if need > 0:
            vals = sess.eval_batch_raw(np.asarray(prefixes_to_eval, dtype=np.bool_))
            for pos, k, v in zip(prefix_positions, prefix_keys, vals):
                fv = float(v)
                sess.cache[k] = fv
                prefix_vals[pos] = fv
        b = np.empty(n, dtype=np.float64)
        prev = f_empty
        for pos in range(n - 1):
            cur = prefix_vals[pos]
            b[order[pos]] = cur - prev
            prev = cur
        b[order[n - 1]] = f_all - prev
        return b

    polish_reserve = n
    b0 = _edmonds_r1(rng.permutation(n))
    if b0 is not None:
        S = b0[:, None].copy()
        w = np.array([1.0], dtype=np.float64)
        x = b0.copy()
        while sess.remaining() >= polish_reserve + max(1, n // 2):
            order = np.argsort(x, kind='mergesort')
            q = _edmonds_r1(order)
            if q is None:
                break
            if sess.remaining() > polish_reserve:
                sess.cached_eval_one(x < 0.0)
            xx, xq = float(x @ x), float(x @ q)
            if xx - xq <= 1e-13 * max(1.0, xx):
                break
            S = np.column_stack([S, q])
            w = np.append(w, 0.0)
            for _minor in range(max(25, 2 * S.shape[1])):
                y, alpha = _wolfe_min_norm_affine_r1(S)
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
        if sess.remaining() > 0:
            sess.cached_eval_one(x < 0.0)

    random_1opt(sess, rng)


def _run_standard_mnp_with_polish(sess: OracleSession, use_block_sweep: bool) -> None:
    """Standard QR-MNP (active corral with drops) + level-set sweep (+ block sweep) + guided_1opt."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = n

    b0 = edmonds_greedy_cached(sess, rng.permutation(n), f_empty, f_all, reserve=reserve)
    x = np.zeros(n, dtype=np.float64)
    if b0 is not None:
        S = b0[:, None].copy()
        w = np.array([1.0], dtype=np.float64)
        x = b0.copy()
        while sess.remaining() > reserve:
            order = np.argsort(x, kind='mergesort')
            q = edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=reserve)
            if q is None:
                break
            if sess.remaining() > reserve:
                sess.cached_eval_one(x < 0.0)
            xx, xq = float(x @ x), float(x @ q)
            if xx - xq <= 1e-13 * max(1.0, xx):
                break
            S = np.column_stack([S, q])
            w = np.append(w, 0.0)
            for _minor in range(max(25, 2 * S.shape[1])):
                y, alpha = _wolfe_min_norm_affine(S)
                if np.all(alpha > 1e-13):
                    x = y
                    w = alpha / float(np.sum(alpha))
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
        if sess.remaining() > 0:
            sess.cached_eval_one(x < 0.0)

    level_set_sweep(sess, x, max_queries=40)
    if use_block_sweep:
        block_sweep(sess, x)
    guided_1opt(sess, x)


def _run_fcfw_standard(sess: OracleSession, method: str, reserve_frac: float) -> None:
    """Shared driver for T1_04..06 and all of Tier 2."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = int(round(reserve_frac * n))

    res = run_fcfw_full(
        sess=sess,
        f_empty=f_empty,
        f_all=f_all,
        method=method,
        init_orders=[rng.permutation(n)],
        reserve=reserve,
        use_safe_screening=True,
    )
    if not res['exact_opt']:
        level_set_sweep(sess, res['score'], max_queries=40)
        block_sweep(sess, res['score'], res['fixed_in'], res['fixed_out'])
        guided_1opt(sess, res['score'], res['fixed_in'], res['fixed_out'])


# ---------------------------------------------------------------------------
# Tier 3: Two-Stage Zoom-In & Divide-and-Conquer Decomposition
# ---------------------------------------------------------------------------

def _run_zoom_two_stage(
    sess: OracleSession,
    method: str,
    s1_frac: float,
    active_frac: float,
    reserve_frac: float,
    use_mmin_polish: bool = False,
) -> None:
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = int(round(reserve_frac * n))
    avail = max(0, sess.budget - reserve)
    s1_cap = int(round(s1_frac * avail))

    res1 = run_fcfw_full(
        sess=sess,
        f_empty=f_empty,
        f_all=f_all,
        method=method,
        init_orders=[rng.permutation(n)],
        reserve=reserve,
        budget_cap=s1_cap,
        use_safe_screening=True,
    )
    if res1['exact_opt']:
        return

    score_full = res1['score'].copy()
    fixed_in = res1['fixed_in']
    fixed_out = res1['fixed_out']

    m_target = int(round(active_frac * n))
    L_mask, M_idx, _R_mask = partition_zoom_in(score_full, m_target, fixed_in, fixed_out)

    warm_sp = res1['spread'][M_idx] if method.startswith('wmnp') else None
    res2 = run_fcfw_minor(
        sess=sess,
        L_mask=L_mask,
        M_idx=M_idx,
        method=method,
        init_score=score_full[M_idx],
        reserve=reserve,
        warm_spread=warm_sp,
    )

    level_set_sweep(sess, res2['score'], max_queries=40, L_mask=L_mask, M_idx=M_idx)
    score_full[M_idx] = res2['score']
    block_sweep(sess, score_full, fixed_in, fixed_out)

    if use_mmin_polish:
        cur = sess.best_mask.copy()
        cur_val = sess.best_val
        while sess.remaining() > 0:
            cur, cur_val, changed, local_min, _, _ = mmin_round(
                sess, cur, cur_val, score=score_full, fixed_in=fixed_in, fixed_out=fixed_out
            )
            if local_min or not changed:
                break
        if sess.remaining() > 0:
            guided_1opt(sess, score_full, fixed_in, fixed_out)
    else:
        guided_1opt(sess, score_full, fixed_in, fixed_out)


def run_T3_06_decomp_dnc(sess: OracleSession) -> None:
    """Two-Block Divide-and-Conquer Decomposition MNP (Groenevelt 1991; Bach 2013 Prop. 10.5)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = int(round(1.0 * n))
    s1_cap = int(round(0.55 * max(0, sess.budget - reserve)))

    res1 = run_fcfw_full(
        sess=sess,
        f_empty=f_empty,
        f_all=f_all,
        method='l2',
        init_orders=[rng.permutation(n)],
        reserve=reserve,
        budget_cap=s1_cap,
        use_safe_screening=True,
    )
    if res1['exact_opt']:
        return

    score_full = res1['score'].copy()
    fixed_in = res1['fixed_in']
    fixed_out = res1['fixed_out']

    A = sess.best_mask.copy()
    if int(A.sum()) == 0 or int(A.sum()) == n:
        A = score_full < 0.0
    if int(A.sum()) == 0 or int(A.sum()) == n:
        # Fallback: continue full-space FCFW if split is trivial
        res_fb = run_fcfw_full(
            sess=sess, f_empty=f_empty, f_all=f_all, method='l2',
            init_orders=[], reserve=reserve, use_safe_screening=True,
            initial_bases=([res1['B'][:, j] for j in range(res1['B'].shape[1])] if res1['B'] is not None else None),
        )
        level_set_sweep(sess, res_fb['score'], max_queries=40)
        block_sweep(sess, res_fb['score'], res_fb['fixed_in'], res_fb['fixed_out'])
        guided_1opt(sess, res_fb['score'], res_fb['fixed_in'], res_fb['fixed_out'])
        return

    f_A = sess.cached_eval_one(A)
    if f_A is None:
        return

    A_idx = np.flatnonzero(A)
    Ac_idx = np.flatnonzero(~A)
    L_empty = np.zeros(n, dtype=np.bool_)

    # Independent FCFW-l2 states on restriction f|_A and contraction f_A
    bases_A: list[np.ndarray] = []
    w_A: np.ndarray | None = None
    x_A = score_full[A_idx].copy()
    done_A = False

    bases_Ac: list[np.ndarray] = []
    w_Ac: np.ndarray | None = None
    x_Ac = score_full[Ac_idx].copy()
    done_Ac = False

    best_T1 = A.copy()
    best_f1 = f_A
    best_T2 = A.copy()
    best_f2 = f_A
    last_comb_keys: tuple[bytes, bytes] | None = None

    while sess.remaining() > reserve and (not done_A or not done_Ac):
        progressed = False

        # Step on restriction f|_A (subsets T1 <= A)
        if not done_A:
            ord_a = np.argsort(x_A, kind='mergesort')
            q_a, bm1, bv1 = edmonds_greedy_minor_cached(
                sess, L_empty, A_idx, ord_a, f_empty, f_A, reserve=reserve
            )
            if q_a is None:
                done_A = True
            else:
                progressed = True
                if bm1 is not None and bv1 < best_f1:
                    best_f1 = bv1
                    best_T1 = bm1
                if bases_A:
                    xa_norm2 = float(x_A @ x_A)
                    if xa_norm2 - float(x_A @ q_a) <= 1e-12 * max(1.0, xa_norm2):
                        done_A = True
                bases_A.append(q_a)
                BA = np.column_stack(bases_A)
                x_A, w_A = solve_weighted_wolfe_qp(BA, warm_w=(np.append(w_A, 0.0) if w_A is not None else None))
                if sess.remaining() > reserve:
                    t1_m = np.zeros(n, dtype=np.bool_)
                    t1_m[A_idx[x_A < 0.0]] = True
                    v1 = sess.cached_eval_one(t1_m)
                    if v1 is not None and v1 < best_f1:
                        best_f1 = v1
                        best_T1 = t1_m

        # Step on contraction f_A (supersets T2 >= A)
        if not done_Ac:
            ord_c = np.argsort(x_Ac, kind='mergesort')
            q_c, bm2, bv2 = edmonds_greedy_minor_cached(
                sess, A, Ac_idx, ord_c, f_A, f_all, reserve=reserve
            )
            if q_c is None:
                done_Ac = True
            else:
                progressed = True
                if bm2 is not None and bv2 < best_f2:
                    best_f2 = bv2
                    best_T2 = bm2
                if bases_Ac:
                    xc_norm2 = float(x_Ac @ x_Ac)
                    if xc_norm2 - float(x_Ac @ q_c) <= 1e-12 * max(1.0, xc_norm2):
                        done_Ac = True
                bases_Ac.append(q_c)
                BAc = np.column_stack(bases_Ac)
                x_Ac, w_Ac = solve_weighted_wolfe_qp(BAc, warm_w=(np.append(w_Ac, 0.0) if w_Ac is not None else None))
                if sess.remaining() > reserve:
                    t2_m = A.copy()
                    t2_m[Ac_idx[x_Ac < 0.0]] = True
                    v2 = sess.cached_eval_one(t2_m)
                    if v2 is not None and v2 < best_f2:
                        best_f2 = v2
                        best_T2 = t2_m

        # Submodular recombination T1 u (T2 \ A)
        if best_f1 < f_A - 1e-12 and best_f2 < f_A - 1e-12 and sess.remaining() > 0:
            pair_k = (mask_key(best_T1), mask_key(best_T2))
            if pair_k != last_comb_keys:
                last_comb_keys = pair_k
                comb = best_T1 | (best_T2 & (~A))
                sess.cached_eval_one(comb)

        if not progressed:
            break

    if bases_A:
        score_full[A_idx] = x_A
    if bases_Ac:
        score_full[Ac_idx] = x_Ac
    if sess.remaining() > 0:
        sess.cached_eval_one(score_full < 0.0)
    level_set_sweep(sess, score_full, max_queries=40)
    block_sweep(sess, score_full, fixed_in, fixed_out)
    guided_1opt(sess, score_full, fixed_in, fixed_out)


# ---------------------------------------------------------------------------
# Tier 4: PFW, AFW, Lovasz PSG, Lovasz Dual Averaging, MMin-I/II & Hybrids
# ---------------------------------------------------------------------------

def _run_fw_variant(sess: OracleSession, variant: str) -> None:
    """Pairwise FW (PFW) or Away-Step FW (AFW) on 0.5*||x||_2^2 over B(f) (LJJ15)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = n
    fixed_in = np.zeros(n, dtype=np.bool_)
    fixed_out = np.zeros(n, dtype=np.bool_)

    b0 = edmonds_greedy_cached(sess, rng.permutation(n), f_empty, f_all, reserve=reserve)
    if b0 is None:
        return

    S = b0[:, None].copy()
    w = np.array([1.0], dtype=np.float64)
    x = b0.copy()
    exact_opt, _ = update_safe_screening(x, sess.best_val, fixed_in, fixed_out)

    while not exact_opt and sess.remaining() > reserve:
        order = np.argsort(x, kind='mergesort')
        s = edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=reserve)
        if s is None:
            break
        if sess.remaining() > reserve:
            sess.cached_eval_one(x < 0.0)

        xx = float(x @ x)
        g_fw = xx - float(x @ s)
        if g_fw <= 1e-12 * max(1.0, xx):
            break

        dots = S.T @ x
        j_away = int(np.argmax(dots))
        a = S[:, j_away]
        g_away = float(dots[j_away]) - xx

        if variant == 'pairwise':
            dvec = s - a
            d2 = float(dvec @ dvec)
            gamma_max = float(w[j_away])
            gamma = 0.0 if d2 <= 1e-24 else max(0.0, min(gamma_max, float(-x @ dvec) / d2))
            if gamma <= 1e-14:
                # Fallback to standard FW step if away vertex is stuck
                dvec = s - x
                d2 = float(dvec @ dvec)
                gamma = 0.0 if d2 <= 1e-24 else max(0.0, min(1.0, float(-x @ dvec) / d2))
                w = (1.0 - gamma) * w
                S = np.column_stack([S, s])
                w = np.append(w, gamma)
            else:
                w[j_away] -= gamma
                # Merge s into S
                diffs = np.max(np.abs(S - s[:, None]), axis=0)
                j_match = int(np.argmin(diffs))
                if float(diffs[j_match]) <= 1e-12:
                    w[j_match] += gamma
                else:
                    S = np.column_stack([S, s])
                    w = np.append(w, gamma)
        elif variant == 'away':
            if g_fw >= g_away or len(w) <= 1 or w[j_away] >= 1.0 - 1e-13:
                dvec = s - x
                d2 = float(dvec @ dvec)
                gamma = 0.0 if d2 <= 1e-24 else max(0.0, min(1.0, float(-x @ dvec) / d2))
                w = (1.0 - gamma) * w
                diffs = np.max(np.abs(S - s[:, None]), axis=0)
                j_match = int(np.argmin(diffs))
                if float(diffs[j_match]) <= 1e-12:
                    w[j_match] += gamma
                else:
                    S = np.column_stack([S, s])
                    w = np.append(w, gamma)
            else:
                dvec = x - a
                d2 = float(dvec @ dvec)
                gamma_max = float(w[j_away]) / max(1e-15, 1.0 - float(w[j_away]))
                gamma = 0.0 if d2 <= 1e-24 else max(0.0, min(gamma_max, float(-x @ dvec) / d2))
                w = (1.0 + gamma) * w
                w[j_away] -= gamma
        else:
            raise ValueError(variant)

        keep = w > 1e-13
        if not np.any(keep):
            keep[int(np.argmax(w))] = True
        S = S[:, keep]
        w = w[keep]
        w /= float(np.sum(w))
        x = S @ w
        exact_opt, _ = update_safe_screening(x, sess.best_val, fixed_in, fixed_out)

    if sess.remaining() > 0:
        sess.cached_eval_one(x < 0.0)
    if not exact_opt:
        level_set_sweep(sess, x, max_queries=40)
        block_sweep(sess, x, fixed_in, fixed_out)
        guided_1opt(sess, x, fixed_in, fixed_out)


def run_T4_03_lovasz_psg(sess: OracleSession) -> None:
    """Lovasz Projected Subgradient on [0,1]^n with Polyak averaging (CLSW17)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = n

    y = np.full(n, 0.5, dtype=np.float64)
    z = y.copy()
    y_sum = np.zeros(n, dtype=np.float64)
    cnt = 0
    t = 0

    while sess.remaining() > reserve:
        order = rng.permutation(n) if t == 0 else np.lexsort((-z, -y))
        g = edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=reserve)
        if g is None:
            break
        rms = float(np.sqrt(np.mean(g * g)))
        if rms <= 1e-15:
            break
        eta = 0.8 / math.sqrt(t + 1.0)
        z = y - eta * (g / rms)
        y = np.clip(z, 0.0, 1.0)
        y_sum += y
        cnt += 1
        t += 1

    y_bar = (y_sum / cnt) if cnt > 0 else y
    score = 0.5 - y_bar  # score < 0 iff y_bar > 0.5
    if sess.remaining() > 0:
        sess.cached_eval_one(score < 0.0)
    level_set_sweep(sess, score, max_queries=40)
    block_sweep(sess, score)
    guided_1opt(sess, score)


def run_T4_04_lovasz_da(sess: OracleSession) -> None:
    """Lovasz Entropic Dual Averaging on [0,1]^n (Nesterov 2009)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = n

    acc = np.zeros(n, dtype=np.float64)
    t = 0
    while sess.remaining() > reserve:
        order = rng.permutation(n) if t == 0 else np.argsort(acc, kind='mergesort')
        b = edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=reserve)
        if b is None:
            break
        rms = float(np.sqrt(np.mean(b * b)))
        if rms > 1e-15:
            acc += b / rms
        t += 1

    scale_t = math.sqrt(max(1, t))
    score = (1.5 / scale_t) * acc  # y_T = sigmoid(-score), so score < 0 iff y_T > 0.5
    if sess.remaining() > 0:
        sess.cached_eval_one(score < 0.0)
    level_set_sweep(sess, score, max_queries=40)
    block_sweep(sess, score)
    guided_1opt(sess, score)


def run_T4_05_mmin_alt(sess: OracleSession) -> None:
    """Standalone Alternating MMin-I/II (Iyer-Jegelka-Bilmes ICML 2013)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep

    first = True
    while sess.remaining() > 0:
        if first or sess.remaining() >= n:
            order = rng.permutation(n)
            b = edmonds_greedy_cached(sess, order, f_empty, f_all, reserve=0)
            if b is None:
                break
            # Find best prefix of this chain
            mask = np.zeros(n, dtype=np.bool_)
            cur = np.zeros(n, dtype=np.bool_)
            cur_val = f_empty
            for pos in range(n - 1):
                mask[order[pos]] = True
                fv = sess.cache.get(mask_key(mask))
                if fv is not None and fv < cur_val:
                    cur_val = fv
                    cur = mask.copy()
            if f_all < cur_val:
                cur_val = f_all
                cur = np.ones(n, dtype=np.bool_)
            if first:
                cur = sess.best_mask.copy()
                cur_val = sess.best_val
                first = False
        else:
            break

        while sess.remaining() > 0:
            cur, cur_val, changed, local_min, _, _ = mmin_round(sess, cur, cur_val)
            if local_min or not changed:
                break

    if sess.remaining() > 0:
        random_1opt(sess, rng)


def run_T4_06_mmin_warm_mnp(sess: OracleSession) -> None:
    """MMin-Warm-Started FCFW-l2 Hybrid (IJB13 + JLB11)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = n

    # Step 1: 1 random Edmonds chain -> b0 & best prefix X0
    b0 = edmonds_greedy_cached(sess, rng.permutation(n), f_empty, f_all, reserve=reserve)
    if b0 is None:
        return

    # Step 2: 1 round MMin-I/II on X0 -> X1 + marginals -> warm base b1 consistent with X1
    init_bases = [b0]
    X1, _v1, _chg, _lmin, add_margs, rem_margs = mmin_round(
        sess, sess.best_mask.copy(), sess.best_val
    )
    in_idx = np.flatnonzero(X1)
    out_idx = np.flatnonzero(~X1)
    in_keys = np.array([rem_margs.get(int(j), float(b0[j])) for j in in_idx], dtype=np.float64)
    out_keys = np.array(
        [rem_margs.get(int(j), add_margs.get(int(j), float(b0[j]))) for j in out_idx],
        dtype=np.float64,
    )
    in_sorted = in_idx[np.argsort(in_keys, kind='mergesort')] if in_idx.size > 0 else in_idx
    out_sorted = out_idx[np.argsort(out_keys, kind='mergesort')] if out_idx.size > 0 else out_idx
    order_warm = np.concatenate([in_sorted, out_sorted])

    b1 = edmonds_greedy_cached(sess, order_warm, f_empty, f_all, reserve=reserve)
    if b1 is not None:
        init_bases.append(b1)

    # Step 3: Full-history FCFW-l2 + sweeps + guided_1opt
    res = run_fcfw_full(
        sess=sess,
        f_empty=f_empty,
        f_all=f_all,
        method='l2',
        init_orders=[],
        reserve=reserve,
        use_safe_screening=True,
        initial_bases=init_bases,
    )
    if not res['exact_opt']:
        level_set_sweep(sess, res['score'], max_queries=40)
        block_sweep(sess, res['score'], res['fixed_in'], res['fixed_out'])
        guided_1opt(sess, res['score'], res['fixed_in'], res['fixed_out'])


def run_T4_07_mnp_mmin_polish(sess: OracleSession) -> None:
    """FCFW-l2 + MMin-I/II Simultaneous Polish Hybrid (Wolfe 1976 + IJB13)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = int(round(1.2 * n))

    res = run_fcfw_full(
        sess=sess,
        f_empty=f_empty,
        f_all=f_all,
        method='l2',
        init_orders=[rng.permutation(n)],
        reserve=reserve,
        use_safe_screening=True,
    )
    if res['exact_opt']:
        return

    score = res['score']
    fixed_in = res['fixed_in']
    fixed_out = res['fixed_out']
    level_set_sweep(sess, score, max_queries=40)
    block_sweep(sess, score, fixed_in, fixed_out)

    cur = sess.best_mask.copy()
    cur_val = sess.best_val
    while sess.remaining() > 0:
        cur, cur_val, changed, local_min, _, _ = mmin_round(
            sess, cur, cur_val, score=score, fixed_in=fixed_in, fixed_out=fixed_out
        )
        if local_min or not changed:
            break
    if sess.remaining() > 0:
        guided_1opt(sess, score, fixed_in, fixed_out)


# ---------------------------------------------------------------------------
# Tier 5: Progressive Multi-Stage Hybrids & Marginal-Biased Initialization
# ---------------------------------------------------------------------------

def run_T5_01_prog_zoom_logcosh(sess: OracleSession) -> None:
    """Progressive 3-Stage Zoom-In Entropic/LogCosh FCFW (gamma=0.5)."""
    n = sess.n
    rng = np.random.default_rng(101 + n * 17)
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = int(round(0.8 * n))
    avail = max(0, sess.budget - reserve)
    s1_cap = int(round(0.45 * avail))
    s2_cap = int(round(0.75 * avail))

    # Stage 1: full V (45% of avail)
    res1 = run_fcfw_full(
        sess=sess, f_empty=f_empty, f_all=f_all, method='logcosh_g05',
        init_orders=[rng.permutation(n)], reserve=reserve, budget_cap=s1_cap,
        use_safe_screening=True,
    )
    if res1['exact_opt']:
        return

    score_full = res1['score'].copy()
    fixed_in = res1['fixed_in']
    fixed_out = res1['fixed_out']

    # Stage 2: active band m1 ~ 0.55n (next 30% -> cumulative 75% of avail)
    L1, M1, _R1 = partition_zoom_in(score_full, int(round(0.55 * n)), fixed_in, fixed_out)
    res2 = run_fcfw_minor(
        sess=sess, L_mask=L1, M_idx=M1, method='logcosh_g05',
        init_score=score_full[M1], reserve=reserve, budget_cap=s2_cap,
    )
    score_full[M1] = res2['score']

    # Stage 3: fine active band m2 ~ 0.30n (final 25% of avail)
    m2_target = min(int(M1.size), max(4, int(round(0.30 * n))))
    dL2_local, M2_local, _dR2_local = partition_zoom_in(res2['score'], m2_target)
    L2 = L1.copy()
    L2[M1[dL2_local]] = True
    M2 = M1[M2_local]
    res3 = run_fcfw_minor(
        sess=sess, L_mask=L2, M_idx=M2, method='logcosh_g05',
        init_score=res2['score'][M2_local], reserve=reserve,
    )

    level_set_sweep(sess, res3['score'], max_queries=40, L_mask=L2, M_idx=M2)
    score_full[M2] = res3['score']
    block_sweep(sess, score_full, fixed_in, fixed_out)
    guided_1opt(sess, score_full, fixed_in, fixed_out)


def run_T5_03_mnp_marg_init(sess: OracleSession) -> None:
    """Singleton/Co-Singleton Marginal-Initialized Weighted MNP (FI11; JLB11)."""
    n = sess.n
    ep = _init_endpoints(sess)
    if ep is None:
        return
    f_empty, f_all = ep
    reserve = int(round(0.8 * n))

    # Batch evaluate all n singletons and all n co-singletons (2n queries, all cached)
    eye = np.eye(n, dtype=np.bool_)
    all_m = np.vstack([eye, ~eye])
    vals, done = sess.cached_eval_batch(all_m)
    if not np.all(done):
        return
    v_single = vals[:n]
    v_cosingle = vals[n:]

    u_add = v_single - f_empty
    u_rem = f_all - v_cosingle
    d_raw = np.maximum(u_add - u_rem, 1e-9)
    med_d = float(np.median(d_raw))
    d_norm = d_raw / (med_d if med_d > 1e-12 else 1.0)
    mid = u_add + u_rem
    init_order = np.argsort(mid, kind='mergesort')

    res = run_fcfw_full(
        sess=sess,
        f_empty=f_empty,
        f_all=f_all,
        method='wmnp_fixed',
        init_orders=[init_order],
        reserve=reserve,
        fixed_d=d_norm,
        use_safe_screening=True,
    )
    if not res['exact_opt']:
        level_set_sweep(sess, res['score'], max_queries=40)
        block_sweep(sess, res['score'], res['fixed_in'], res['fixed_out'])
        guided_1opt(sess, res['score'], res['fixed_in'], res['fixed_out'])


# ---------------------------------------------------------------------------
# Candidate Registry (ordered strictly by Tier 0 anchor, Tier 1..5)
# ---------------------------------------------------------------------------

CANDIDATES: list[tuple[str, str, Callable[[OracleSession], None]]] = [
    # Anchor (not eligible for selection)
    ('anchor', 'anchor_r1_weak', run_anchor_r1_weak),

    # Tier 1 (6 configs)
    ('T1', 'T1_01_r1_strong', run_T1_01_r1_strong),
    ('T1', 'T1_02_mnp_sweep_g1opt_r10', lambda s: _run_standard_mnp_with_polish(s, use_block_sweep=False)),
    ('T1', 'T1_03_mnp_sweep_blk_g1opt_r10', lambda s: _run_standard_mnp_with_polish(s, use_block_sweep=True)),
    ('T1', 'T1_04_mnp_fcfw_l2_r10', lambda s: _run_fcfw_standard(s, 'l2', 1.0)),
    ('T1', 'T1_05_mnp_fcfw_l2_r18', lambda s: _run_fcfw_standard(s, 'l2', 1.8)),
    ('T1', 'T1_06_mnp_fcfw_l2_r00', lambda s: _run_fcfw_standard(s, 'l2', 0.0)),

    # Tier 2 (8 configs)
    ('T2', 'T2_01_wmnp_lin', lambda s: _run_fcfw_standard(s, 'wmnp_lin', 1.0)),
    ('T2', 'T2_02_wmnp_sqrt', lambda s: _run_fcfw_standard(s, 'wmnp_sqrt', 1.0)),
    ('T2', 'T2_03_wmnp_var', lambda s: _run_fcfw_standard(s, 'wmnp_var', 1.0)),
    ('T2', 'T2_04_logcosh_g05', lambda s: _run_fcfw_standard(s, 'logcosh_g05', 1.0)),
    ('T2', 'T2_05_logcosh_g15', lambda s: _run_fcfw_standard(s, 'logcosh_g15', 1.0)),
    ('T2', 'T2_06_logcosh_coord', lambda s: _run_fcfw_standard(s, 'logcosh_coord', 1.0)),
    ('T2', 'T2_07_phuber_anneal', lambda s: _run_fcfw_standard(s, 'phuber_anneal', 1.0)),
    ('T2', 'T2_08_lp14_fcfw', lambda s: _run_fcfw_standard(s, 'lp14', 1.0)),

    # Tier 3 (6 configs)
    ('T3', 'T3_01_zoom_l2_s50_m50', lambda s: _run_zoom_two_stage(s, 'l2', 0.50, 0.50, 1.0)),
    ('T3', 'T3_02_zoom_l2_s60_m45', lambda s: _run_zoom_two_stage(s, 'l2', 0.60, 0.45, 1.0)),
    ('T3', 'T3_03_zoom_l2_s50_m50_r065', lambda s: _run_zoom_two_stage(s, 'l2', 0.50, 0.50, 0.65)),
    ('T3', 'T3_04_zoom_logcosh', lambda s: _run_zoom_two_stage(s, 'logcosh_g05', 0.50, 0.50, 1.0)),
    ('T3', 'T3_05_zoom_wmnp', lambda s: _run_zoom_two_stage(s, 'wmnp_lin', 0.50, 0.50, 1.0)),
    ('T3', 'T3_06_decomp_dnc', run_T3_06_decomp_dnc),

    # Tier 4 (7 configs)
    ('T4', 'T4_01_pfw_l2', lambda s: _run_fw_variant(s, 'pairwise')),
    ('T4', 'T4_02_afw_l2', lambda s: _run_fw_variant(s, 'away')),
    ('T4', 'T4_03_lovasz_psg', run_T4_03_lovasz_psg),
    ('T4', 'T4_04_lovasz_da', run_T4_04_lovasz_da),
    ('T4', 'T4_05_mmin_alt', run_T4_05_mmin_alt),
    ('T4', 'T4_06_mmin_warm_mnp', run_T4_06_mmin_warm_mnp),
    ('T4', 'T4_07_mnp_mmin_polish', run_T4_07_mnp_mmin_polish),

    # Tier 5 (3 configs)
    ('T5', 'T5_01_prog_zoom_logcosh', run_T5_01_prog_zoom_logcosh),
    ('T5', 'T5_02_prog_zoom_wmnp_mmin', lambda s: _run_zoom_two_stage(s, 'wmnp_lin', 0.45, 0.50, 1.0, use_mmin_polish=True)),
    ('T5', 'T5_03_mnp_marg_init', run_T5_03_mnp_marg_init),
]

CANDIDATE_MAP: dict[str, tuple[str, Callable[[OracleSession], None]]] = {
    cid: (tier, fn) for tier, cid, fn in CANDIDATES
}
