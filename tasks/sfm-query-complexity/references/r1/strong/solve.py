#!/usr/bin/env python3
"""Strong human reference (r1/strong, 50-point anchor) for sfm-query-complexity v1.

Published Literature Basis (pre-registered public-only sweep winner in SELECTION.md):
  - Fujishige-Wolfe Minimum-Norm Point (MNP) algorithm on the submodular base polyhedron B(f):
    Wolfe (Math. Program. 1976); Fujishige (J. Oper. Res. Soc. Japan 1980);
    Fujishige & Isotani (Math. Program. 2011); Jegelka, Lin & Bilmes (NIPS 2011);
    Chakrabarty, Jain & Kothari (NIPS 2014); Bach (Found. Trends Mach. Learn. 2013, Ch. 10).
  - Exact QR-stabilized affine minimum-norm minor cycles (with SVD rank-deficient fallback).
  - Exact bit-packed prefix caching across Edmonds greedy chains (zero queries on repeated prefixes)
    plus single-roundtrip batched `eval_bits` submission of uncached prefixes.
  - Per-iteration threshold check {i : x_i < 0} and cached multi-pass 1-opt discrete polish
    with 1.0*n polish query reserve (unanimous #1 across both tight 6n and moderate 12n public regimes).

Completely self-contained (stdlib + NumPy only).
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


def main() -> None:
    line = sys.stdin.readline()
    if not line:
        return
    init = json.loads(line)
    if init.get('op') != 'init':
        raise ValueError(f'expected init, got {init.get("op")!r}')
    n = int(init['n'])
    budget = int(init['budget'])
    used = 0
    best_val = float('inf')
    best_mask = np.zeros(n, dtype=np.bool_)
    cache: dict[bytes, float] = {}

    def remaining() -> int:
        return budget - used

    def eval_batch(masks: np.ndarray) -> np.ndarray:
        nonlocal used, best_val, best_mask
        M = np.asarray(masks, dtype=np.bool_)
        if M.ndim == 1:
            M = M[None, :]
        b = M.shape[0]
        if b == 0:
            return np.zeros(0, dtype=np.float64)
        if used + b > budget:
            raise RuntimeError(f'budget exceeded: {used} + {b} > {budget}')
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
        used += b
        j = int(np.argmin(vals))
        if float(vals[j]) < best_val:
            best_val = float(vals[j])
            best_mask = M[j].copy()
        return vals

    def cached_eval_one(mask: np.ndarray) -> float | None:
        k = _mask_key(mask)
        if k in cache:
            return cache[k]
        if remaining() <= 0:
            return None
        v = float(eval_batch(mask[None, :])[0])
        cache[k] = v
        return v

    def edmonds_greedy_cached(order: np.ndarray, f_empty: float, f_all: float) -> np.ndarray | None:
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
        if need > remaining():
            if remaining() > 0 and need > 0:
                take = remaining()
                vals = eval_batch(np.asarray(prefixes_to_eval[:take], dtype=np.bool_))
                for k, v in zip(prefix_keys[:take], vals):
                    cache[k] = float(v)
            return None

        if need > 0:
            vals = eval_batch(np.asarray(prefixes_to_eval, dtype=np.bool_))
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

    rng = np.random.default_rng(101 + n * 17)
    z = np.zeros(n, dtype=np.bool_)
    o = np.ones(n, dtype=np.bool_)
    if budget < 2:
        if budget == 1:
            eval_batch(z[None, :])
        sys.stdout.write(json.dumps({'op': 'result', 'subset': [int(i) for i in np.flatnonzero(best_mask)]}) + '\n')
        sys.stdout.flush()
        return

    v01 = eval_batch(np.vstack([z, o]))
    f_empty = float(v01[0])
    f_all = float(v01[1])
    cache[_mask_key(z)] = f_empty
    cache[_mask_key(o)] = f_all

    # Winning pre-registered config: Fujishige-Wolfe MNP (init='rand', polish_frac=1.0)
    polish_reserve = n
    b0 = edmonds_greedy_cached(rng.permutation(n), f_empty, f_all)
    if b0 is not None:
        S = b0[:, None].copy()
        w = np.array([1.0], dtype=np.float64)
        x = b0.copy()
        while remaining() >= polish_reserve + max(1, n // 2):
            order = np.argsort(x, kind='mergesort')
            q = edmonds_greedy_cached(order, f_empty, f_all)
            if q is None:
                break
            if remaining() > polish_reserve:
                cached_eval_one(x < 0.0)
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
        if remaining() > 0:
            cached_eval_one(x < 0.0)

    # Cached multi-pass greedy 1-opt discrete polish on remaining budget
    cur = best_mask.copy()
    cur_val = best_val
    while remaining() > 0:
        improved = False
        for i in rng.permutation(n):
            if remaining() <= 0:
                break
            cand = cur.copy()
            cand[i] = not cand[i]
            v = cached_eval_one(cand)
            if v is None:
                break
            if v < cur_val - 1e-12:
                cur, cur_val = cand, v
                improved = True
        if not improved:
            break

    subset = [int(i) for i in np.flatnonzero(best_mask)]
    sys.stdout.write(json.dumps({'op': 'result', 'subset': subset}) + '\n')
    sys.stdout.flush()


if __name__ == '__main__':
    main()
